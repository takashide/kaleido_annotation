import io
import json
import os
import sqlite3
import threading
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from flask import (Flask, abort, jsonify, redirect, render_template, request,
                   send_file, send_from_directory, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from PIL import Image, ImageEnhance, ImageOps
from PIL.ExifTags import TAGS as _PIL_EXIF_TAGS
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
DB_PATH = INSTANCE_DIR / "annotator.sqlite3"
UPLOAD_DIR = INSTANCE_DIR / "uploads"
IMAGE_DIR = UPLOAD_DIR / "images"
VIDEO_DIR = UPLOAD_DIR / "videos"
FRAME_DIR = UPLOAD_DIR / "frames"
THUMB_DIR = UPLOAD_DIR / "thumbs"
EXPORT_DIR = INSTANCE_DIR / "exports"

for _p in [INSTANCE_DIR, IMAGE_DIR, VIDEO_DIR, FRAME_DIR, THUMB_DIR, EXPORT_DIR]:
    _p.mkdir(parents=True, exist_ok=True)

THUMB_MAX = 240  # max side (px) for media-list thumbnails

ALLOWED_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "2048")) * 1024 * 1024
app.secret_key = os.getenv("SECRET_KEY", "dev-" + uuid.uuid4().hex)

REQUIRE_LOGIN = os.getenv("REQUIRE_LOGIN", "0") == "1"

login_manager = LoginManager(app)
login_manager.login_view = "login_view"


# ── helpers ───────────────────────────────────────────────────────────────────

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def rel_from_path(path: Path) -> str:
    return str(path.relative_to(BASE_DIR)).replace(os.sep, "/")


def path_from_rel(rel_path: str) -> Path:
    return (BASE_DIR / rel_path).resolve()


def unique_name(original_name: str) -> str:
    safe = secure_filename(original_name) or "upload"
    ext = Path(safe).suffix.lower()
    stem = Path(safe).stem[:80]
    return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:10]}_{stem}{ext}"


def get_image_size(path: Path):
    with Image.open(path) as im:
        return im.size


_EXIF_ORIENT_TAG = next(
    (k for k, v in _PIL_EXIF_TAGS.items() if v == "Orientation"), 274)


def normalize_image_orientation(path: Path) -> tuple[int, int]:
    """Bake EXIF orientation into pixel data and return (width, height).

    Browsers and CVAT both apply the EXIF Orientation tag at display time,
    so a file whose raw dimensions don't match its displayed dimensions
    (orientation 5–8 → 90° rotations) causes bboxes drawn against the
    displayed image to land at wrong positions when read back via PIL.size.
    Calling this on every image entry point keeps file-on-disk dimensions
    always equal to displayed dimensions.

    Returns the post-normalization (width, height). Falls back to the raw
    size if the file cannot be re-encoded.
    """
    try:
        with Image.open(path) as im:
            exif = im.getexif()
            orient = int(exif.get(_EXIF_ORIENT_TAG, 1)) if exif else 1
            if not orient or orient == 1:
                return im.size
            fmt = (im.format or "JPEG").upper()
            fixed = ImageOps.exif_transpose(im)
            fixed.load()  # materialize before the source handle closes
            new_size = fixed.size
        # Saving without exif drops the Orientation tag for good.
        save_kwargs = {"quality": 95} if fmt == "JPEG" else {}
        fixed.save(path, fmt, **save_kwargs)
        return new_size
    except Exception:
        return get_image_size(path)


def thumb_path_for(stored_name: str) -> Path:
    return THUMB_DIR / (Path(stored_name).stem + ".jpg")


def make_thumb(src_path: Path, stored_name: str) -> Path | None:
    """Generate a JPEG thumbnail (max side THUMB_MAX) at THUMB_DIR/<stem>.jpg."""
    try:
        dst = thumb_path_for(stored_name)
        with Image.open(src_path) as im:
            im = im.convert("RGB")
            im.thumbnail((THUMB_MAX, THUMB_MAX))
            im.save(dst, "JPEG", quality=78)
        return dst
    except Exception:
        return None


def remove_thumb(stored_name: str) -> None:
    try:
        t = thumb_path_for(stored_name)
        if t.exists():
            t.unlink()
    except OSError:
        pass


# ── DB init & migration ───────────────────────────────────────────────────────

def init_db():
    with db() as conn:
        # Step 1: tables with no FK dependencies
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS projects (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL UNIQUE,
            description TEXT DEFAULT '',
            created_at  TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS users (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            username      TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            is_admin      INTEGER NOT NULL DEFAULT 0,
            created_at    TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS onnx_models (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            path        TEXT NOT NULL,
            input_size  INTEGER NOT NULL DEFAULT 640,
            model_type  TEXT NOT NULL DEFAULT 'auto',
            class_names TEXT NOT NULL DEFAULT '',
            conf_th     REAL NOT NULL DEFAULT 0.25,
            iou_th      REAL NOT NULL DEFAULT 0.45,
            normalize   TEXT NOT NULL DEFAULT 'div255',
            use_gpu     INTEGER NOT NULL DEFAULT 1,
            created_at  TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS jobs (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id INTEGER,
            type       TEXT NOT NULL,
            status     TEXT NOT NULL DEFAULT 'pending',
            payload    TEXT NOT NULL DEFAULT '{}',
            result     TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """)

        # Step 2: seed default project BEFORE any FK-dependent migrations
        if conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0] == 0:
            conn.execute("INSERT INTO projects(name, description, created_at) VALUES (?,?,?)",
                         ("default", "デフォルトプロジェクト", now_iso()))

        # Step 3: seed default admin user
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            conn.execute(
                "INSERT INTO users(username,password_hash,is_admin,created_at) VALUES (?,?,1,?)",
                ("admin", generate_password_hash("admin"), now_iso()))

        # Step 4: FK off for all structural migrations
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("PRAGMA legacy_alter_table = ON")  # prevent SQLite ≥3.26 from rewriting FK refs on rename

        existing_tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}

        # Step 5: categories migration (needs default project to exist)
        cat_cols = {r[1] for r in conn.execute("PRAGMA table_info(categories)")}
        if not cat_cols:
            conn.execute("""
            CREATE TABLE categories (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL DEFAULT 1,
                name       TEXT NOT NULL,
                color      TEXT NOT NULL DEFAULT '#ff5a00',
                created_at TEXT NOT NULL,
                UNIQUE(project_id, name)
            )""")
        elif "project_id" not in cat_cols:
            # legacy_alter_table=ON means the rename won't rewrite FK refs in child tables
            conn.executescript("""
            ALTER TABLE categories RENAME TO _categories_old;
            CREATE TABLE categories (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL DEFAULT 1,
                name       TEXT NOT NULL,
                color      TEXT NOT NULL DEFAULT '#ff5a00',
                created_at TEXT NOT NULL,
                UNIQUE(project_id, name)
            );
            INSERT INTO categories(id, project_id, name, color, created_at)
                SELECT id, 1, name, color, created_at FROM _categories_old;
            DROP TABLE _categories_old;
            """)

        # Step 5b: fix annotations table if its FK was corrupted by a previous rename
        #   (SQLite ≥3.26 without legacy_alter_table rewrites child FKs on RENAME)
        ann_schema = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name='annotations'").fetchone()
        if ann_schema and "_categories_old" in (ann_schema[0] or ""):
            conn.executescript("""
            ALTER TABLE annotations RENAME TO _annotations_old;
            CREATE TABLE annotations (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                media_id    INTEGER NOT NULL,
                category_id INTEGER NOT NULL,
                x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
                score       REAL,
                source      TEXT NOT NULL DEFAULT 'manual',
                created_at  TEXT NOT NULL,
                FOREIGN KEY(media_id)    REFERENCES media(id)      ON DELETE CASCADE,
                FOREIGN KEY(category_id) REFERENCES categories(id) ON DELETE RESTRICT
            );
            INSERT INTO annotations SELECT * FROM _annotations_old;
            DROP TABLE _annotations_old;
            """)

        # clean up any other leftover rename tables
        for t in ("_categories_old", "_annotations_old"):
            if t in existing_tables:
                conn.execute(f"DROP TABLE IF EXISTS {t}")

        conn.execute("PRAGMA legacy_alter_table = OFF")
        conn.execute("PRAGMA foreign_keys = ON")

        # Step 6: videos table (FK to projects)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id    INTEGER NOT NULL DEFAULT 1,
            original_name TEXT NOT NULL,
            stored_name   TEXT NOT NULL,
            rel_path      TEXT NOT NULL,
            fps           REAL,
            frame_count   INTEGER,
            created_at    TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
        )""")
        video_cols = {r[1] for r in conn.execute("PRAGMA table_info(videos)")}
        if "project_id" not in video_cols:
            conn.execute("ALTER TABLE videos ADD COLUMN project_id INTEGER NOT NULL DEFAULT 1")

        # Step 7: media table (FK to projects + videos)
        conn.execute("""
        CREATE TABLE IF NOT EXISTS media (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            project_id      INTEGER NOT NULL DEFAULT 1,
            original_name   TEXT NOT NULL,
            stored_name     TEXT NOT NULL,
            rel_path        TEXT NOT NULL,
            media_type      TEXT NOT NULL CHECK(media_type IN ('image','video_frame')),
            width           INTEGER NOT NULL,
            height          INTEGER NOT NULL,
            split           TEXT CHECK(split IN ('train','val','test') OR split IS NULL),
            source_video_id INTEGER,
            frame_index     INTEGER,
            timestamp_sec   REAL,
            created_at      TEXT NOT NULL,
            FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE,
            FOREIGN KEY(source_video_id) REFERENCES videos(id) ON DELETE CASCADE
        )""")
        media_cols = {r[1] for r in conn.execute("PRAGMA table_info(media)")}
        for col, coldef in [("project_id", "INTEGER NOT NULL DEFAULT 1"), ("split", "TEXT")]:
            if col not in media_cols:
                conn.execute(f"ALTER TABLE media ADD COLUMN {col} {coldef}")

        # Step 8: annotations + snapshots (FK to media/categories)
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS annotations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            media_id    INTEGER NOT NULL,
            category_id INTEGER NOT NULL,
            x REAL NOT NULL, y REAL NOT NULL, w REAL NOT NULL, h REAL NOT NULL,
            score       REAL,
            source      TEXT NOT NULL DEFAULT 'manual',
            created_at  TEXT NOT NULL,
            FOREIGN KEY(media_id)    REFERENCES media(id)      ON DELETE CASCADE,
            FOREIGN KEY(category_id) REFERENCES categories(id) ON DELETE RESTRICT
        );
        CREATE TABLE IF NOT EXISTS annotation_snapshots (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            media_id   INTEGER NOT NULL,
            user_id    INTEGER,
            snapshot   TEXT NOT NULL,
            note       TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY(media_id) REFERENCES media(id) ON DELETE CASCADE
        );
        """)

        # Step 9: seed default categories
        default_pid = conn.execute("SELECT id FROM projects LIMIT 1").fetchone()["id"]
        if conn.execute("SELECT COUNT(*) FROM categories WHERE project_id=?",
                        (default_pid,)).fetchone()[0] == 0:
            for name, color in [("person","#ff5a00"),("car","#1e88e5"),("damage","#d81b60")]:
                conn.execute(
                    "INSERT OR IGNORE INTO categories(project_id,name,color,created_at)"
                    " VALUES(?,?,?,?)",
                    (default_pid, name, color, now_iso()))


# ── auth ──────────────────────────────────────────────────────────────────────

class User(UserMixin):
    def __init__(self, row):
        self.id = row["id"]
        self.username = row["username"]
        self.is_admin = bool(row["is_admin"])


@login_manager.user_loader
def load_user(user_id):
    with db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    return User(row) if row else None


def auth(f):
    """Decorator: require login only when REQUIRE_LOGIN is set."""
    return login_required(f) if REQUIRE_LOGIN else f


@app.context_processor
def _inject():
    return {"REQUIRE_LOGIN": REQUIRE_LOGIN}


@app.route("/login", methods=["GET", "POST"])
def login_view():
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        with db() as conn:
            row = conn.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if row and check_password_hash(row["password_hash"], password):
            login_user(User(row), remember=True)
            return redirect(request.args.get("next") or url_for("projects"))
        return render_template("login.html", error="ユーザー名またはパスワードが違います")
    return render_template("login.html")


@app.route("/logout")
def logout_view():
    logout_user()
    return redirect(url_for("login_view"))


# ── projects ──────────────────────────────────────────────────────────────────

@app.route("/")
def root():
    return redirect(url_for("projects"))


@app.route("/projects")
@auth
def projects():
    with db() as conn:
        rows = conn.execute("""
            SELECT p.*,
                   COUNT(DISTINCT m.id)  AS media_count,
                   COUNT(DISTINCT a.id)  AS ann_count
            FROM projects p
            LEFT JOIN media m ON m.project_id = p.id
            LEFT JOIN annotations a ON a.media_id = m.id
            GROUP BY p.id ORDER BY p.created_at DESC
        """).fetchall()
    return render_template("projects.html", projects=rows)


@app.route("/projects", methods=["POST"])
@auth
def create_project():
    name = (request.form.get("name") or "").strip()
    desc = (request.form.get("description") or "").strip()
    if not name:
        return redirect(url_for("projects"))
    with db() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO projects(name,description,created_at) VALUES(?,?,?)",
                (name, desc, now_iso()))
            pid = cur.lastrowid
        except sqlite3.IntegrityError:
            return redirect(url_for("projects"))
    return redirect(url_for("project_index", pid=pid))


@app.route("/projects/<int:pid>/delete", methods=["POST"])
@auth
def delete_project(pid):
    with db() as conn:
        conn.execute("DELETE FROM projects WHERE id=?", (pid,))
    return redirect(url_for("projects"))


# ── project index ─────────────────────────────────────────────────────────────

def _get_project(pid):
    with db() as conn:
        p = conn.execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
    if not p:
        abort(404)
    return p


@app.route("/p/<int:pid>")
@auth
def project_index(pid):
    project = _get_project(pid)
    with db() as conn:
        media = conn.execute("""
            SELECT m.*, COUNT(a.id) AS ann_count
            FROM media m LEFT JOIN annotations a ON a.media_id=m.id
            WHERE m.project_id=?
            GROUP BY m.id ORDER BY m.created_at DESC LIMIT 500
        """, (pid,)).fetchall()
        categories = conn.execute(
            "SELECT * FROM categories WHERE project_id=? ORDER BY id", (pid,)).fetchall()
        videos = conn.execute("""
            SELECT v.*, COUNT(m.id) AS frame_rows FROM videos v
            LEFT JOIN media m ON m.source_video_id=v.id
            WHERE v.project_id=? GROUP BY v.id ORDER BY v.created_at DESC LIMIT 100
        """, (pid,)).fetchall()
        models = conn.execute("SELECT * FROM onnx_models ORDER BY id").fetchall()
        jobs = conn.execute(
            "SELECT * FROM jobs WHERE project_id=? ORDER BY created_at DESC LIMIT 30",
            (pid,)).fetchall()
        split_rows = conn.execute(
            "SELECT split, COUNT(*) AS cnt FROM media WHERE project_id=? GROUP BY split",
            (pid,)).fetchall()
    split_stats = {"train": 0, "val": 0, "test": 0, "none": 0}
    for r in split_rows:
        key = r["split"] if r["split"] else "none"
        split_stats[key] = r["cnt"]
    return render_template("index.html", project=project, media=media,
                           categories=categories, videos=videos, models=models,
                           jobs=jobs, split_stats=split_stats)


# ── static file serving ───────────────────────────────────────────────────────

@app.route("/uploads/<path:rel>")
def uploads(rel):
    base = UPLOAD_DIR.resolve()
    full = (UPLOAD_DIR / rel).resolve()
    if not str(full).startswith(str(base)) or not full.exists():
        abort(404)
    return send_from_directory(base, str(full.relative_to(base)))


@app.route("/thumb/<stored>")
def thumb(stored):
    # sanity: no path separators
    if "/" in stored or "\\" in stored:
        abort(404)
    tp = thumb_path_for(stored)
    if tp.exists():
        return send_from_directory(THUMB_DIR, tp.name)
    # fallback: find the source media row and generate on the fly
    with db() as conn:
        row = conn.execute(
            "SELECT rel_path FROM media WHERE stored_name=?", (stored,)).fetchone()
    if not row:
        abort(404)
    src = path_from_rel(row["rel_path"])
    if not src.exists():
        abort(404)
    if make_thumb(src, stored) and tp.exists():
        return send_from_directory(THUMB_DIR, tp.name)
    # last-resort: serve original
    return send_from_directory(src.parent, src.name)


# ── media upload ──────────────────────────────────────────────────────────────

def _insert_media(conn, *, project_id, original_name, stored_name, rel_path,
                  media_type, width, height, source_video_id=None,
                  frame_index=None, timestamp_sec=None):
    cur = conn.execute("""
        INSERT INTO media(project_id,original_name,stored_name,rel_path,media_type,
                          width,height,source_video_id,frame_index,timestamp_sec,created_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?)
    """, (project_id, original_name, stored_name, rel_path, media_type,
          width, height, source_video_id, frame_index, timestamp_sec, now_iso()))
    return cur.lastrowid


@app.route("/p/<int:pid>/upload/images", methods=["POST"])
@auth
def upload_images(pid):
    _get_project(pid)
    files = request.files.getlist("images")
    inserted = 0
    with db() as conn:
        for f in files:
            if not f or not f.filename:
                continue
            if Path(f.filename).suffix.lower() not in ALLOWED_IMAGE_EXT:
                continue
            stored = unique_name(f.filename)
            dst = IMAGE_DIR / stored
            f.save(dst)
            w, h = normalize_image_orientation(dst)
            make_thumb(dst, stored)
            _insert_media(conn, project_id=pid, original_name=f.filename,
                          stored_name=stored, rel_path=rel_from_path(dst),
                          media_type="image", width=w, height=h)
            inserted += 1
    return redirect(url_for("project_index", pid=pid, uploaded=inserted))


@app.route("/p/<int:pid>/upload/video", methods=["POST"])
@auth
def upload_video(pid):
    _get_project(pid)
    f = request.files.get("video")
    if not f or not f.filename:
        return redirect(url_for("project_index", pid=pid))
    if Path(f.filename).suffix.lower() not in ALLOWED_VIDEO_EXT:
        return jsonify({"error": "unsupported video type"}), 400
    try:
        interval_sec = max(float(request.form.get("interval_sec", "1.0")), 0.1)
    except ValueError:
        interval_sec = 1.0

    stored = unique_name(f.filename)
    dst = VIDEO_DIR / stored
    f.save(dst)

    with db() as conn:
        cur = conn.execute(
            "INSERT INTO videos(project_id,original_name,stored_name,rel_path,created_at)"
            " VALUES(?,?,?,?,?)",
            (pid, f.filename, stored, rel_from_path(dst), now_iso()))
        video_id = cur.lastrowid
        payload = json.dumps({"video_id": video_id, "interval_sec": interval_sec,
                               "project_id": pid})
        conn.execute(
            "INSERT INTO jobs(project_id,type,status,payload,created_at,updated_at)"
            " VALUES(?,'video_extract','pending',?,?,?)",
            (pid, payload, now_iso(), now_iso()))
    return redirect(url_for("project_index", pid=pid, queued="video"))


# ── categories ────────────────────────────────────────────────────────────────

@app.route("/p/<int:pid>/category", methods=["POST"])
@auth
def add_category(pid):
    _get_project(pid)
    name = (request.form.get("name") or "").strip()
    color = (request.form.get("color") or "#ff5a00").strip()
    if not name:
        return redirect(url_for("project_index", pid=pid))
    with db() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO categories(project_id,name,color,created_at) VALUES(?,?,?,?)",
            (pid, name, color, now_iso()))
    return redirect(url_for("project_index", pid=pid))


@app.route("/p/<int:pid>/category/<int:cat_id>/delete", methods=["POST"])
@auth
def delete_category(pid, cat_id):
    with db() as conn:
        conn.execute("DELETE FROM categories WHERE id=? AND project_id=?", (cat_id, pid))
    return redirect(url_for("project_index", pid=pid))


# ── annotate ──────────────────────────────────────────────────────────────────

@app.route("/p/<int:pid>/annotate/<int:media_id>")
@auth
def annotate(pid, media_id):
    project = _get_project(pid)
    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
        models = conn.execute("SELECT * FROM onnx_models ORDER BY id").fetchall()
    if not media:
        abort(404)
    return render_template("annotate.html", project=project, media=media, models=models)


@app.route("/p/<int:pid>/api/media_list")
@auth
def api_media_list(pid):
    with db() as conn:
        rows = conn.execute("""
            SELECT m.id, m.original_name, m.split, m.width, m.height,
                   COUNT(a.id) AS ann_count
            FROM media m
            LEFT JOIN annotations a ON a.media_id = m.id
            WHERE m.project_id = ?
            GROUP BY m.id ORDER BY m.created_at ASC
        """, (pid,)).fetchall()
    return jsonify({"media": [dict(r) for r in rows]})


@app.route("/p/<int:pid>/api/media/<int:media_id>")
@auth
def api_media(pid, media_id):
    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
        if not media:
            abort(404)
        annotations = conn.execute("""
            SELECT a.*, c.name AS category_name, c.color AS color
            FROM annotations a JOIN categories c ON c.id=a.category_id
            WHERE a.media_id=? ORDER BY a.id
        """, (media_id,)).fetchall()
        categories = conn.execute(
            "SELECT * FROM categories WHERE project_id=? ORDER BY id", (pid,)).fetchall()
    data = dict(media)
    data["url"] = url_for("uploads", rel=data["rel_path"].replace("instance/uploads/", ""))
    return jsonify({
        "media": data,
        "annotations": [dict(r) for r in annotations],
        "categories": [dict(r) for r in categories],
    })


@app.route("/p/<int:pid>/api/annotations/<int:media_id>", methods=["POST"])
@auth
def save_annotations(pid, media_id):
    payload = request.get_json(force=True)
    anns = payload.get("annotations", [])
    note = payload.get("note", "")
    user_id = (current_user.id
               if REQUIRE_LOGIN and current_user.is_authenticated else None)

    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
        if not media:
            abort(404)

        existing = conn.execute(
            "SELECT * FROM annotations WHERE media_id=?", (media_id,)).fetchall()
        if existing:
            snapshot = json.dumps([dict(r) for r in existing])
            conn.execute("""
                INSERT INTO annotation_snapshots(media_id,user_id,snapshot,note,created_at)
                VALUES(?,?,?,?,?)
            """, (media_id, user_id, snapshot, note, now_iso()))
            # keep last 20 snapshots
            old = conn.execute("""
                SELECT id FROM annotation_snapshots WHERE media_id=?
                ORDER BY created_at DESC LIMIT -1 OFFSET 20
            """, (media_id,)).fetchall()
            if old:
                conn.execute(
                    f"DELETE FROM annotation_snapshots WHERE id IN ({','.join('?'*len(old))})",
                    [r["id"] for r in old])

        conn.execute("DELETE FROM annotations WHERE media_id=?", (media_id,))
        for a in anns:
            x, y, w, h = float(a.get("x",0)), float(a.get("y",0)), float(a.get("w",0)), float(a.get("h",0))
            if w <= 1 or h <= 1:
                continue
            x = max(0, min(x, media["width"] - 1))
            y = max(0, min(y, media["height"] - 1))
            w = max(1, min(w, media["width"] - x))
            h = max(1, min(h, media["height"] - y))
            try:
                conn.execute("""
                    INSERT INTO annotations(media_id,category_id,x,y,w,h,score,source,created_at)
                    VALUES(?,?,?,?,?,?,?,?,?)
                """, (media_id, int(a["category_id"]), x, y, w, h,
                      a.get("score"), a.get("source", "manual"), now_iso()))
            except sqlite3.IntegrityError:
                pass
    return jsonify({"ok": True})


@app.route("/p/<int:pid>/api/history/<int:media_id>")
@auth
def annotation_history(pid, media_id):
    with db() as conn:
        if not conn.execute(
                "SELECT id FROM media WHERE id=? AND project_id=?",
                (media_id, pid)).fetchone():
            abort(404)
        snaps = conn.execute("""
            SELECT id, user_id, note, created_at, snapshot
            FROM annotation_snapshots WHERE media_id=?
            ORDER BY created_at DESC LIMIT 20
        """, (media_id,)).fetchall()
    result = []
    for s in snaps:
        try:
            count = len(json.loads(s["snapshot"]))
        except Exception:
            count = 0
        result.append({"id": s["id"], "user_id": s["user_id"],
                        "note": s["note"], "created_at": s["created_at"],
                        "count": count})
    return jsonify({"snapshots": result})


@app.route("/p/<int:pid>/api/history/<int:media_id>/restore/<int:snap_id>", methods=["POST"])
@auth
def restore_snapshot(pid, media_id, snap_id):
    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
        snap = conn.execute(
            "SELECT * FROM annotation_snapshots WHERE id=? AND media_id=?",
            (snap_id, media_id)).fetchone()
        if not media or not snap:
            abort(404)
        anns = json.loads(snap["snapshot"])
        conn.execute("DELETE FROM annotations WHERE media_id=?", (media_id,))
        for a in anns:
            try:
                conn.execute("""
                    INSERT INTO annotations(media_id,category_id,x,y,w,h,score,source,created_at)
                    VALUES(?,?,?,?,?,?,?,?,?)
                """, (media_id, a["category_id"], a["x"], a["y"], a["w"], a["h"],
                      a.get("score"), a.get("source", "manual"), now_iso()))
            except sqlite3.IntegrityError:
                pass
    return jsonify({"ok": True})


@app.route("/p/<int:pid>/api/media/<int:media_id>", methods=["DELETE"])
@auth
def delete_media(pid, media_id):
    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
        if not media:
            abort(404)
        fpath = path_from_rel(media["rel_path"])
        stored = media["stored_name"]
        conn.execute("DELETE FROM media WHERE id=?", (media_id,))
    try:
        if fpath.exists():
            fpath.unlink()
    except OSError:
        pass
    remove_thumb(stored)
    return jsonify({"ok": True})


@app.route("/p/<int:pid>/api/videos/<int:video_id>", methods=["DELETE"])
@auth
def delete_video(pid, video_id):
    with db() as conn:
        video = conn.execute(
            "SELECT * FROM videos WHERE id=? AND project_id=?", (video_id, pid)).fetchone()
        if not video:
            abort(404)
        frames = conn.execute(
            "SELECT rel_path, stored_name FROM media WHERE source_video_id=?",
            (video_id,)).fetchall()
        rels = [video["rel_path"]] + [r["rel_path"] for r in frames]
        stored_names = [r["stored_name"] for r in frames]
        conn.execute("DELETE FROM videos WHERE id=?", (video_id,))
    for rel in rels:
        try:
            p = path_from_rel(rel)
            if p.exists():
                p.unlink()
        except OSError:
            pass
    for s in stored_names:
        remove_thumb(s)
    return jsonify({"ok": True})


# ── train/val split ───────────────────────────────────────────────────────────

@app.route("/p/<int:pid>/api/split", methods=["POST"])
@auth
def set_split(pid):
    data = request.get_json(force=True)
    action = data.get("action", "set")
    with db() as conn:
        if action == "random":
            import random
            val_ratio = float(data.get("val_ratio", 0.2))
            ids = [r["id"] for r in conn.execute(
                "SELECT id FROM media WHERE project_id=? ORDER BY id", (pid,)).fetchall()]
            random.shuffle(ids)
            n_val = max(1, int(len(ids) * val_ratio))
            for i, mid in enumerate(ids):
                conn.execute("UPDATE media SET split=? WHERE id=?",
                             ("val" if i < n_val else "train", mid))
        elif action == "set":
            split = data.get("split")
            if split not in ("train", "val", "test", None):
                return jsonify({"error": "invalid split"}), 400
            for mid in data.get("media_ids", []):
                conn.execute("UPDATE media SET split=? WHERE id=? AND project_id=?",
                             (split, mid, pid))
        elif action == "clear":
            conn.execute("UPDATE media SET split=NULL WHERE project_id=?", (pid,))
    return jsonify({"ok": True})


# ── auto-annotate (single image) ──────────────────────────────────────────────

def _resolve_model_cfg(pid, req_data):
    """Return (model_cfg, class_names, conf_th, iou_th) or raise."""
    model_id = req_data.get("model_id")
    if model_id:
        with db() as conn:
            row = conn.execute("SELECT * FROM onnx_models WHERE id=?", (model_id,)).fetchone()
        if not row:
            raise ValueError("model not found")
        cfg = dict(row)
        class_names = [x.strip() for x in cfg["class_names"].split(",") if x.strip()]
        if not class_names:
            with db() as conn:
                class_names = [r["name"] for r in conn.execute(
                    "SELECT name FROM categories WHERE project_id=? ORDER BY id", (pid,))]
        return cfg, class_names, float(req_data.get("conf_th", cfg["conf_th"])), float(req_data.get("iou_th", cfg["iou_th"]))

    # legacy env-var fallback
    model_path = os.getenv("ONNX_MODEL_PATH", "").strip()
    if not model_path or not Path(model_path).exists():
        raise ValueError("ONNX_MODEL_PATH not set or model_id not provided")
    cfg = {"path": model_path, "input_size": 640, "model_type": "auto",
           "normalize": "div255", "use_gpu": 0}
    env_names = os.getenv("ONNX_CLASS_NAMES", "").strip()
    if env_names:
        class_names = [x.strip() for x in env_names.split(",") if x.strip()]
    else:
        with db() as conn:
            class_names = [r["name"] for r in conn.execute(
                "SELECT name FROM categories WHERE project_id=? ORDER BY id", (pid,))]
    return cfg, class_names, float(req_data.get("conf_th", 0.25)), float(req_data.get("iou_th", 0.45))


def _store_detections(conn, pid, media_id, detections):
    palette = ["#ff5a00", "#1e88e5", "#43a047", "#8e24aa", "#fdd835", "#00acc1", "#e53935"]
    name_to_id = {r["name"]: r["id"] for r in conn.execute(
        "SELECT * FROM categories WHERE project_id=?", (pid,)).fetchall()}
    for d in detections:
        if d["class_name"] not in name_to_id:
            cur = conn.execute(
                "INSERT INTO categories(project_id,name,color,created_at) VALUES(?,?,?,?)",
                (pid, d["class_name"], palette[len(name_to_id) % len(palette)], now_iso()))
            name_to_id[d["class_name"]] = cur.lastrowid
    conn.execute("DELETE FROM annotations WHERE media_id=? AND source='auto'", (media_id,))
    for d in detections:
        x, y, w, h = d["bbox"]
        conn.execute("""
            INSERT INTO annotations(media_id,category_id,x,y,w,h,score,source,created_at)
            VALUES(?,?,?,?,?,?,?,'auto',?)
        """, (media_id, name_to_id[d["class_name"]], x, y, w, h, d["score"], now_iso()))


@app.route("/p/<int:pid>/api/auto_annotate/<int:media_id>", methods=["POST"])
@auth
def auto_annotate(pid, media_id):
    with db() as conn:
        media = conn.execute(
            "SELECT * FROM media WHERE id=? AND project_id=?", (media_id, pid)).fetchone()
    if not media:
        abort(404)
    req_data = request.get_json(force=True) if request.is_json else {}
    try:
        cfg, class_names, conf_th, iou_th = _resolve_model_cfg(pid, req_data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 503

    try:
        from auto_annotate import run_yolo_onnx
        detections = run_yolo_onnx(cfg, str(path_from_rel(media["rel_path"])),
                                   class_names, conf_th, iou_th)
    except Exception as e:
        return jsonify({"error": "auto annotation failed", "detail": str(e)}), 500

    with db() as conn:
        _store_detections(conn, pid, media_id, detections)
    return jsonify({"ok": True, "detections": detections})


@app.route("/p/<int:pid>/api/batch_annotate", methods=["POST"])
@auth
def batch_annotate(pid):
    _get_project(pid)
    req_data = request.get_json(force=True)
    model_id = req_data.get("model_id")
    if not model_id:
        return jsonify({"error": "model_id required"}), 400
    with db() as conn:
        if not conn.execute("SELECT id FROM onnx_models WHERE id=?", (model_id,)).fetchone():
            return jsonify({"error": "model not found"}), 404
        media_ids = req_data.get("media_ids") or [
            r["id"] for r in conn.execute(
                "SELECT id FROM media WHERE project_id=?", (pid,)).fetchall()]
        payload = json.dumps({"project_id": pid, "model_id": model_id,
                               "media_ids": media_ids,
                               "conf_th": req_data.get("conf_th", 0.25),
                               "iou_th": req_data.get("iou_th", 0.45)})
        cur = conn.execute(
            "INSERT INTO jobs(project_id,type,status,payload,created_at,updated_at)"
            " VALUES(?,'batch_annotate','pending',?,?,?)",
            (pid, payload, now_iso(), now_iso()))
    return jsonify({"ok": True, "job_id": cur.lastrowid})


# ── ONNX model registry ───────────────────────────────────────────────────────

@app.route("/models")
@auth
def list_models():
    with db() as conn:
        models = conn.execute("SELECT * FROM onnx_models ORDER BY id").fetchall()
    return render_template("models.html", models=models)


@app.route("/models", methods=["POST"])
@auth
def add_model():
    name = (request.form.get("name") or "").strip()
    path = (request.form.get("path") or "").strip()
    if not name or not path:
        return redirect(url_for("list_models"))
    with db() as conn:
        conn.execute("""
            INSERT INTO onnx_models(name,path,input_size,model_type,class_names,
                                    conf_th,iou_th,normalize,use_gpu,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)
        """, (name, path,
              int(request.form.get("input_size", 640)),
              request.form.get("model_type", "auto"),
              request.form.get("class_names", ""),
              float(request.form.get("conf_th", 0.25)),
              float(request.form.get("iou_th", 0.45)),
              request.form.get("normalize", "div255"),
              1 if request.form.get("use_gpu") else 0,
              now_iso()))
    return redirect(url_for("list_models"))


@app.route("/models/<int:model_id>/edit", methods=["POST"])
@auth
def edit_model(model_id):
    with db() as conn:
        conn.execute("""
            UPDATE onnx_models SET name=?,path=?,input_size=?,model_type=?,
                class_names=?,conf_th=?,iou_th=?,normalize=?,use_gpu=?
            WHERE id=?
        """, ((request.form.get("name") or "").strip(),
              (request.form.get("path") or "").strip(),
              int(request.form.get("input_size", 640)),
              request.form.get("model_type", "auto"),
              request.form.get("class_names", ""),
              float(request.form.get("conf_th", 0.25)),
              float(request.form.get("iou_th", 0.45)),
              request.form.get("normalize", "div255"),
              1 if request.form.get("use_gpu") else 0,
              model_id))
    return redirect(url_for("list_models"))


@app.route("/models/<int:model_id>/delete", methods=["POST"])
@auth
def delete_model(model_id):
    with db() as conn:
        conn.execute("DELETE FROM onnx_models WHERE id=?", (model_id,))
    return redirect(url_for("list_models"))


# ── jobs API ──────────────────────────────────────────────────────────────────

@app.route("/api/jobs/<int:job_id>")
def api_job_status(job_id):
    with db() as conn:
        job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if not job:
        abort(404)
    return jsonify(dict(job))


@app.route("/p/<int:pid>/api/jobs")
@auth
def api_project_jobs(pid):
    with db() as conn:
        jobs = conn.execute(
            "SELECT * FROM jobs WHERE project_id=? ORDER BY created_at DESC LIMIT 50",
            (pid,)).fetchall()
    return jsonify({"jobs": [dict(j) for j in jobs]})


# ── export ────────────────────────────────────────────────────────────────────

# Offline augmentation: applied at export time so the consumer pipeline is
# framework-agnostic. Variants are deterministic (suffix per op) so reruns
# produce stable file names.
_AUG_OPS = {
    "hflip":  {"suffix": "hflip",  "kind": "geom"},
    "vflip":  {"suffix": "vflip",  "kind": "geom"},
    "bright": {"suffix": "bright", "kind": "color", "factor": 1.3},
    "dark":   {"suffix": "dark",   "kind": "color", "factor": 0.7},
}


def _aug_variants_from_request(args) -> list[str]:
    out = []
    if args.get("aug_hflip") == "1":
        out.append("hflip")
    if args.get("aug_vflip") == "1":
        out.append("vflip")
    if args.get("aug_bright") == "1":
        out.extend(["bright", "dark"])
    return out


def _transform_bbox(op: str, x, y, w, h, W, H):
    if op == "hflip":
        return (W - x - w, y, w, h)
    if op == "vflip":
        return (x, H - y - h, w, h)
    return (x, y, w, h)


def _transform_image(op: str, im: Image.Image) -> Image.Image:
    spec = _AUG_OPS[op]
    if op == "hflip":
        return im.transpose(Image.FLIP_LEFT_RIGHT)
    if op == "vflip":
        return im.transpose(Image.FLIP_TOP_BOTTOM)
    if spec["kind"] == "color":
        return ImageEnhance.Brightness(im).enhance(spec["factor"])
    return im


def _aug_filename(orig_name: str, suffix: str) -> str:
    p = Path(orig_name)
    return f"{p.stem}__{suffix}{p.suffix}"


def _build_coco(pid, only_annotated=False, split=None, aug_ops=None):
    """Build COCO JSON in CVAT-compatible format with sequential 1-based IDs.

    When aug_ops is a non-empty list of op keys (see _AUG_OPS), the returned
    COCO will additionally contain entries for augmented copies of every
    annotated image. The third return value lists those copies as
    (src_rel_path, dst_filename, op) tuples so that the ZIP exporter can
    physically generate them.
    """
    with db() as conn:
        q = "SELECT m.* FROM media m WHERE m.project_id=?"
        params = [pid]
        if only_annotated:
            q += " AND EXISTS(SELECT 1 FROM annotations a WHERE a.media_id=m.id)"
        if split:
            q += " AND m.split=?"
            params.append(split)
        q += " ORDER BY m.id"
        image_rows = conn.execute(q, params).fetchall()
        image_ids = [r["id"] for r in image_rows]
        if image_ids:
            ann_rows = conn.execute(
                f"SELECT * FROM annotations WHERE media_id IN ({','.join('?'*len(image_ids))})"
                " ORDER BY media_id, id",
                image_ids).fetchall()
        else:
            ann_rows = []
        cat_rows = conn.execute(
            "SELECT * FROM categories WHERE project_id=? ORDER BY id", (pid,)).fetchall()

    # sequential ID remapping (1-based, CVAT style)
    cat_id_map = {r["id"]: i + 1 for i, r in enumerate(cat_rows)}
    img_id_map = {r["id"]: i + 1 for i, r in enumerate(image_rows)}

    coco = {
        "info": {
            "contributor": "", "date_created": "", "description": "",
            "url": "", "version": "1.0", "year": str(datetime.now().year),
        },
        "licenses": [],
        "categories": [
            {"id": cat_id_map[r["id"]], "name": r["name"], "supercategory": ""}
            for r in cat_rows
        ],
        "images": [
            {
                "id": img_id_map[r["id"]],
                "width": r["width"],
                "height": r["height"],
                "file_name": Path(r["rel_path"]).name,
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": 0,
            }
            for r in image_rows
        ],
        "annotations": [],
    }

    id_set = set(image_ids)
    ann_seq = 1
    for a in ann_rows:
        if a["media_id"] not in id_set:
            continue
        if a["category_id"] not in cat_id_map:
            continue
        item = {
            "id": ann_seq,
            "image_id": img_id_map[a["media_id"]],
            "category_id": cat_id_map[a["category_id"]],
            "segmentation": [],
            "area": round(a["w"] * a["h"], 4),
            "bbox": [round(a["x"], 2), round(a["y"], 2),
                     round(a["w"], 2), round(a["h"], 2)],
            "iscrowd": 0,
            "attributes": {"occluded": False, "rotation": 0.0},
        }
        coco["annotations"].append(item)
        ann_seq += 1

    aug_specs: list[tuple[str, str, str]] = []
    if aug_ops:
        # snapshot originals before mutation
        original_images = list(coco["images"])
        anns_by_img: dict[int, list[dict]] = {}
        for a in coco["annotations"]:
            anns_by_img.setdefault(a["image_id"], []).append(a)
        rel_path_by_img_id = {img_id_map[r["id"]]: r["rel_path"] for r in image_rows}

        next_img_id = max((im["id"] for im in original_images), default=0) + 1
        next_ann_id = ann_seq

        for op in aug_ops:
            spec = _AUG_OPS.get(op)
            if not spec:
                continue
            for orig_img in original_images:
                rel = rel_path_by_img_id.get(orig_img["id"])
                if not rel:
                    continue
                new_filename = _aug_filename(orig_img["file_name"], spec["suffix"])
                coco["images"].append({
                    "id": next_img_id,
                    "width": orig_img["width"],
                    "height": orig_img["height"],
                    "file_name": new_filename,
                    "license": 0,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": 0,
                })
                for a in anns_by_img.get(orig_img["id"], []):
                    x, y, w, h = a["bbox"]
                    nx, ny, nw, nh = _transform_bbox(
                        op, x, y, w, h, orig_img["width"], orig_img["height"])
                    coco["annotations"].append({
                        "id": next_ann_id,
                        "image_id": next_img_id,
                        "category_id": a["category_id"],
                        "segmentation": [],
                        "area": round(nw * nh, 4),
                        "bbox": [round(nx, 2), round(ny, 2),
                                 round(nw, 2), round(nh, 2)],
                        "iscrowd": 0,
                        "attributes": {"occluded": False, "rotation": 0.0},
                    })
                    next_ann_id += 1
                aug_specs.append((rel, new_filename, op))
                next_img_id += 1

    return coco, image_rows, aug_specs


@app.route("/p/<int:pid>/export/coco")
@auth
def export_coco(pid):
    _get_project(pid)
    issues = _detect_orientation_issues(pid)
    if issues:
        return _orientation_block_response(pid, issues)
    only_annotated = request.args.get("only_annotated") == "1"
    split = request.args.get("split") or None
    # JSON-only export does not generate image files, so augmentation is N/A.
    coco, _, _ = _build_coco(pid, only_annotated=only_annotated, split=split)
    out = EXPORT_DIR / f"instances_p{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return send_file(out, as_attachment=True, download_name=out.name,
                     mimetype="application/json")


@app.route("/p/<int:pid>/export/zip")
@auth
def export_zip(pid):
    _get_project(pid)
    issues = _detect_orientation_issues(pid)
    if issues:
        return _orientation_block_response(pid, issues)
    split = request.args.get("split") or None
    only_annotated = request.args.get("only_annotated", "1") == "1"

    # Augmentation is opt-in per request and intentionally suppressed for the
    # validation split — augmenting val data inflates AP/AR misleadingly.
    aug_ops = [] if split == "val" else _aug_variants_from_request(request.args)

    # When no `split` filter is given, we export every annotated image labelled
    # as train. The consumer does their own train/val split on the learning side.
    coco, rows, aug_specs = _build_coco(
        pid, only_annotated=only_annotated, split=split, aug_ops=aug_ops)

    if split:
        json_name = f"instances_{split}.json"
        zip_tag   = split
    else:
        json_name = "instances_train.json"  # treat all images as training data
        zip_tag   = "train_all"
    if aug_ops:
        zip_tag = f"{zip_tag}_aug"

    out = EXPORT_DIR / f"coco_p{pid}_{zip_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"annotations/{json_name}",
                    json.dumps(coco, ensure_ascii=False, indent=2))
        for r in rows:
            src = path_from_rel(r["rel_path"])
            if src.exists():
                zf.write(src, arcname=f"images/{Path(r['rel_path']).name}")
        for src_rel, dst_name, op in aug_specs:
            src = path_from_rel(src_rel)
            if not src.exists():
                continue
            try:
                with Image.open(src) as im:
                    im = im.convert("RGB")
                    out_im = _transform_image(op, im)
                    buf = io.BytesIO()
                    # Match destination extension to its encoder; PNG for .png,
                    # JPEG for everything else. Keeps file_name in JSON valid.
                    fmt = "PNG" if dst_name.lower().endswith(".png") else "JPEG"
                    save_kwargs = {"quality": 92} if fmt == "JPEG" else {}
                    out_im.save(buf, fmt, **save_kwargs)
                    zf.writestr(f"images/{dst_name}", buf.getvalue())
            except Exception:
                continue

    return send_file(out, as_attachment=True, download_name=out.name,
                     mimetype="application/zip")


# ── CVAT Task Backup export ───────────────────────────────────────────────────

# CVAT task backup layout: task.json + annotations.json + data/<filename> ...
# - task.json carries label definitions and frame range
# - annotations.json holds shapes referencing frame indices (0-based) into the
#   lexicographically sorted data/ directory
# - shape.points uses [xmin, ymin, xmax, ymax] (xyxy), NOT COCO's [x, y, w, h]


def _build_cvat_backup(pid: int):
    """Return (task_json, annotations_json, image_rows) for project pid.

    image_rows is sorted by original_name (lexicographical) to match CVAT's
    default frame ordering (`sorting_method: "lexicographical"`).
    """
    proj = _get_project(pid)
    with db() as conn:
        cat_rows = conn.execute(
            "SELECT id, name, color FROM categories WHERE project_id=? ORDER BY id",
            (pid,)).fetchall()
        media_rows = conn.execute(
            "SELECT * FROM media WHERE project_id=? ORDER BY original_name, id",
            (pid,)).fetchall()
        media_ids = [r["id"] for r in media_rows]
        if media_ids:
            ann_rows = conn.execute(
                "SELECT a.*, c.name AS cat_name FROM annotations a "
                "JOIN categories c ON c.id=a.category_id "
                f"WHERE a.media_id IN ({','.join('?'*len(media_ids))}) "
                "ORDER BY a.media_id, a.id",
                media_ids).fetchall()
        else:
            ann_rows = []

    frame_by_media: dict[int, int] = {r["id"]: i for i, r in enumerate(media_rows)}
    n_frames = len(media_rows)

    labels = [
        {
            "name": r["name"],
            "color": r["color"] or "#ff5a00",
            "attributes": [],
            "type": "any",
            "sublabels": [],
        }
        for r in cat_rows
    ]

    task_json = {
        "name": proj["name"],
        "bug_tracker": "",
        "status": "annotation",
        "labels": labels,
        "subset": "",
        "version": "1.0",
        "data": {
            "chunk_size": 6,
            "image_quality": 70,
            "start_frame": 0,
            "stop_frame": max(n_frames - 1, 0),
            "storage_method": "cache",
            "storage": "local",
            "sorting_method": "lexicographical",
            "chunk_type": "imageset",
            "deleted_frames": [],
        },
        "jobs": [{
            "start_frame": 0,
            "stop_frame": max(n_frames - 1, 0),
            "status": "annotation",
        }] if n_frames else [],
    }

    shapes = []
    for a in ann_rows:
        frame_idx = frame_by_media.get(a["media_id"])
        if frame_idx is None:
            continue
        x = float(a["x"]); y = float(a["y"])
        w = float(a["w"]); h = float(a["h"])
        shapes.append({
            "type": "rectangle",
            "occluded": False,
            "outside": False,
            "z_order": 0,
            "rotation": 0.0,
            "points": [x, y, x + w, y + h],
            "frame": frame_idx,
            "group": 0,
            "source": a["source"] or "manual",
            "attributes": [],
            "elements": [],
            "label": a["cat_name"],
        })

    annotations_json = [{
        "version": 0,
        "tags": [],
        "shapes": shapes,
        "tracks": [],
    }]

    return task_json, annotations_json, media_rows


@app.route("/p/<int:pid>/export/cvat-backup")
@auth
def export_cvat_backup(pid):
    issues = _detect_orientation_issues(pid)
    if issues:
        return _orientation_block_response(pid, issues)
    task_json, ann_json, media_rows = _build_cvat_backup(pid)

    out = EXPORT_DIR / (
        f"cvat_backup_p{pid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("task.json", json.dumps(task_json, ensure_ascii=False, indent=2))
        zf.writestr("annotations.json",
                    json.dumps(ann_json, ensure_ascii=False, indent=2))
        for r in media_rows:
            src = path_from_rel(r["rel_path"])
            if src.exists():
                zf.write(src, arcname=f"data/{r['original_name']}")

    return send_file(out, as_attachment=True, download_name=out.name,
                     mimetype="application/zip")


# ── CVAT Task Backup import (restore) ─────────────────────────────────────────


def _do_import_cvat_backup(pid: int, file_obj) -> tuple[int, int]:
    """Restore a CVAT task backup ZIP into project pid.

    Returns (n_images, n_annotations). Frame indices in annotations.json are
    resolved against data/ entries sorted lexicographically by file name —
    mirroring how CVAT itself ordered frames at backup time.
    """
    try:
        zf = zipfile.ZipFile(file_obj)
    except zipfile.BadZipFile as e:
        raise ValueError("invalid zip file") from e

    names = zf.namelist()
    task_entry = next((n for n in names if Path(n).name == "task.json"), None)
    ann_entry = next((n for n in names if Path(n).name == "annotations.json"), None)
    if not task_entry or not ann_entry:
        raise ValueError("CVATバックアップではありません (task.json / annotations.json が無い)")

    try:
        task = json.loads(zf.read(task_entry))
        ann_payload = json.loads(zf.read(ann_entry))
    except Exception as e:
        raise ValueError(f"task.json/annotations.json のパースに失敗: {e}") from e

    # Lexicographical frame ordering of images in data/
    data_entries = sorted(
        n for n in names
        if n.lstrip("/").startswith("data/")
        and Path(n).suffix.lower() in ALLOWED_IMAGE_EXT
    )
    frame_to_zip: dict[int, str] = {i: n for i, n in enumerate(data_entries)}

    # Resolve labels: reuse existing categories by name, else create.
    labels = task.get("labels") or []
    label_color_by_name: dict[str, str] = {}
    for lab in labels:
        nm = (lab.get("name") or "").strip()
        if nm:
            label_color_by_name[nm] = lab.get("color") or "#ff5a00"

    n_img = n_ann = 0
    with db() as conn:
        existing_cats = {
            r["name"]: r["id"] for r in conn.execute(
                "SELECT name, id FROM categories WHERE project_id=?", (pid,)).fetchall()
        }
        for nm, color in label_color_by_name.items():
            if nm not in existing_cats:
                cur = conn.execute(
                    "INSERT INTO categories(project_id,name,color,created_at)"
                    " VALUES(?,?,?,?)",
                    (pid, nm, color, now_iso()))
                existing_cats[nm] = cur.lastrowid

        # Insert media in frame order, capturing the new media_id per frame.
        media_id_by_frame: dict[int, int] = {}
        media_size_by_frame: dict[int, tuple[int, int]] = {}
        for frame, zip_path in frame_to_zip.items():
            fname = Path(zip_path).name
            stored = unique_name(fname)
            dst = IMAGE_DIR / stored
            dst.write_bytes(zf.read(zip_path))
            # CVAT-stored bbox coords are in EXIF-applied space, so we must
            # bake EXIF rotation into pixels before recording dimensions.
            try:
                w, h = normalize_image_orientation(dst)
            except Exception:
                w, h = 0, 0
            make_thumb(dst, stored)
            mid = _insert_media(
                conn, project_id=pid, original_name=fname, stored_name=stored,
                rel_path=rel_from_path(dst), media_type="image",
                width=w, height=h)
            media_id_by_frame[frame] = mid
            media_size_by_frame[frame] = (w, h)
            n_img += 1

        # CVAT backup wraps shapes inside per-job entries; merge across jobs.
        shapes: list[dict] = []
        if isinstance(ann_payload, list):
            for job in ann_payload:
                shapes.extend(job.get("shapes") or [])
        elif isinstance(ann_payload, dict):
            shapes.extend(ann_payload.get("shapes") or [])

        for s in shapes:
            if s.get("type") != "rectangle":
                continue  # this tool only stores axis-aligned bboxes
            if s.get("outside"):
                continue
            frame = s.get("frame")
            mid = media_id_by_frame.get(frame)
            if mid is None:
                continue
            label = (s.get("label") or "").strip()
            cat_id = existing_cats.get(label)
            if cat_id is None:
                continue
            pts = s.get("points") or []
            if len(pts) < 4:
                continue
            x1, y1, x2, y2 = (float(v) for v in pts[:4])
            x = min(x1, x2); y = min(y1, y2)
            w = abs(x2 - x1); h = abs(y2 - y1)
            if w <= 0 or h <= 0:
                continue
            source = s.get("source") or "manual"
            if source not in ("manual", "automatic", "auto"):
                source = "manual"
            conn.execute(
                "INSERT INTO annotations"
                "(media_id,category_id,x,y,w,h,score,source,created_at)"
                " VALUES(?,?,?,?,?,?,NULL,?,?)",
                (mid, cat_id, x, y, w, h, source, now_iso()))
            n_ann += 1

    return n_img, n_ann


@app.route("/p/<int:pid>/import/cvat-backup", methods=["POST"])
@auth
def import_cvat_backup(pid):
    """Restore a CVAT task backup ZIP into an existing project."""
    _get_project(pid)
    f = request.files.get("zipfile")
    if not f or not f.filename:
        return redirect(url_for("project_index", pid=pid))
    try:
        n_img, n_ann = _do_import_cvat_backup(pid, f)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return redirect(url_for("project_index", pid=pid,
                            imported_i=n_img, imported_a=n_ann))


@app.route("/import/cvat-backup", methods=["POST"])
@auth
def import_cvat_backup_new():
    """Create a new project from a CVAT task backup ZIP."""
    name = (request.form.get("name") or "").strip()
    f = request.files.get("zipfile")
    if not f or not f.filename:
        return redirect(url_for("projects"))

    # Pre-read task.json to default the project name to the CVAT task name
    # when the user did not provide one explicitly.
    if not name:
        try:
            zf_peek = zipfile.ZipFile(f)
            task_entry = next(
                (n for n in zf_peek.namelist() if Path(n).name == "task.json"), None)
            if task_entry:
                name = (json.loads(zf_peek.read(task_entry)).get("name") or "").strip()
            f.stream.seek(0)
        except Exception:
            f.stream.seek(0)
    if not name:
        name = f"cvat_restore_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with db() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO projects(name,description,created_at) VALUES(?,?,?)",
                (name, "CVATバックアップ復元", now_iso()))
            pid = cur.lastrowid
        except sqlite3.IntegrityError:
            return jsonify({"error": f"プロジェクト名「{name}」は既に存在します"}), 409

    try:
        n_img, n_ann = _do_import_cvat_backup(pid, f)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return redirect(url_for("project_index", pid=pid,
                            imported_i=n_img, imported_a=n_ann))


def _detect_orientation_issues(pid: int) -> list[dict]:
    """Return media in pid whose file still carries EXIF Orientation != 1.

    A pre-flight signal for export routes: any non-trivial EXIF orientation
    means the file's raw dimensions don't match what consumers (browsers,
    CVAT, training frameworks) display, which in turn means stored bbox
    coords (taken against the EXIF-applied space) are incompatible with
    file-on-disk dims and any pixel-level operation (augmentation).
    """
    issues: list[dict] = []
    with db() as conn:
        rows = conn.execute(
            "SELECT id, original_name, rel_path FROM media WHERE project_id=?",
            (pid,)).fetchall()
    for r in rows:
        src = path_from_rel(r["rel_path"])
        if not src.exists():
            continue
        try:
            with Image.open(src) as im:
                exif = im.getexif()
                orient = int(exif.get(_EXIF_ORIENT_TAG, 1)) if exif else 1
        except Exception:
            continue
        if orient != 1:
            issues.append({
                "id": r["id"],
                "name": r["original_name"],
                "orient": orient,
            })
    return issues


def _orientation_block_response(pid: int, issues: list[dict]):
    """Render a block-page when an export request hits unfixed EXIF rotations."""
    from flask import render_template_string
    return render_template_string("""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<title>EXIF修正が必要です</title>
<style>
  body{font-family:sans-serif;max-width:760px;margin:40px auto;padding:0 20px;line-height:1.6}
  .warn{background:#fff3cd;border-left:4px solid #fb8c00;padding:14px 20px;border-radius:4px}
  .warn h2{margin:0 0 8px;font-size:18px}
  .btn-row{margin-top:24px}
  button,a.btn{display:inline-block;padding:9px 18px;margin-right:8px;cursor:pointer;
    border:0;border-radius:4px;font-size:14px;text-decoration:none;font-weight:600}
  .primary{background:#fb8c00;color:#fff}
  .secondary{background:#e0e0e0;color:#333}
  ul{background:#f6f6f6;padding:12px 32px;border-radius:4px;font-family:monospace;font-size:13px}
  .meta{color:#888;font-size:12px;margin-top:32px}
</style></head><body>
  <div class="warn">
    <h2>⚠ エクスポート前に EXIF回転の修正が必要です</h2>
    <p>このプロジェクトには <strong>EXIF回転タグが残ったままの画像が {{ issues|length }} 枚</strong> あります。
    このまま COCO / CVATバックアップ / 水増し画像 を出力すると、bbox 座標と画像 dim の整合性が崩れ、学習データとして機能しません。</p>
    <p style="margin-bottom:0">「左下シフト」「画像範囲外bbox」の根本原因です。</p>
  </div>
  <h3 style="margin-top:28px">対象画像（最大8件表示）</h3>
  <ul>
  {% for it in issues[:8] %}
    <li>{{ it.name }} <span style="color:#888">EXIF orient={{ it.orient }}</span></li>
  {% endfor %}
  {% if issues|length > 8 %}
    <li>... 他 {{ issues|length - 8 }} 件</li>
  {% endif %}
  </ul>
  <div class="btn-row">
    <form method="post" action="{{ url_for('fix_orientation', pid=pid) }}" style="display:inline"
          onsubmit="this.querySelector('button').textContent='修正中…';this.querySelector('button').disabled=true;">
      <button type="submit" class="primary">EXIF回転を修正する</button>
    </form>
    <a class="btn secondary" href="{{ url_for('project_index', pid=pid) }}">プロジェクトに戻る</a>
  </div>
  <p class="meta">修正は1回だけ実行すればOKです。冪等で安全。以後の取り込みは自動正規化されるため、再発しません。</p>
</body></html>""", pid=pid, issues=issues), 409


@app.route("/p/<int:pid>/fix-orientation", methods=["POST"])
@auth
def fix_orientation(pid):
    """One-shot migration: bake EXIF rotation into existing image files and
    update DB dims accordingly. Bbox values are NOT transformed — they are
    assumed to already be in EXIF-applied coords (the case for CVAT-imported
    annotations). For images annotated through this tool's broken canvas
    pre-fix, re-annotate after running this fix.

    Returns (n_fixed, n_skipped, n_failed) via flash params.
    """
    _get_project(pid)
    n_fixed = n_skipped = n_failed = 0
    with db() as conn:
        rows = conn.execute(
            "SELECT id, rel_path, width, height FROM media WHERE project_id=?",
            (pid,)).fetchall()
        for r in rows:
            src = path_from_rel(r["rel_path"])
            if not src.exists():
                n_failed += 1
                continue
            try:
                with Image.open(src) as im:
                    exif = im.getexif()
                    orient = int(exif.get(_EXIF_ORIENT_TAG, 1)) if exif else 1
                if orient == 1:
                    n_skipped += 1
                    continue
                new_w, new_h = normalize_image_orientation(src)
                if (new_w, new_h) != (r["width"], r["height"]):
                    conn.execute(
                        "UPDATE media SET width=?, height=? WHERE id=?",
                        (new_w, new_h, r["id"]))
                make_thumb(src, Path(r["rel_path"]).name)
                n_fixed += 1
            except Exception:
                n_failed += 1
    return redirect(url_for("project_index", pid=pid,
                            fixed=n_fixed, skipped=n_skipped, failed=n_failed))


# ── import ZIP (COCO/CVAT format) ─────────────────────────────────────────────

_IMPORT_PALETTE = ["#ff5a00","#1e88e5","#43a047","#8e24aa","#fdd835","#00acc1","#e53935"]


def _do_import_zip(pid: int, file_obj) -> tuple[int, int]:
    """Parse a COCO/CVAT ZIP and insert media+annotations into project pid.
    Returns (total_images, total_annotations)."""
    try:
        zf = zipfile.ZipFile(file_obj)
    except zipfile.BadZipFile as e:
        raise ValueError("invalid zip file") from e

    names = zf.namelist()

    json_entries = sorted(
        n for n in names if n.startswith("annotations/") and n.endswith(".json")
    ) or [n for n in names if n.endswith(".json")]
    if not json_entries:
        raise ValueError("ZIPにCOCO JSONが見つかりません (annotations/*.json)")

    img_in_zip = {
        Path(n).name: n for n in names
        if Path(n).suffix.lower() in ALLOWED_IMAGE_EXT
    }

    total_images = total_anns = 0

    with db() as conn:
        existing_cats = {
            r["name"]: r["id"] for r in conn.execute(
                "SELECT name, id FROM categories WHERE project_id=?", (pid,)).fetchall()
        }

        for json_path in json_entries:
            try:
                coco = json.loads(zf.read(json_path))
            except Exception:
                continue

            stem = Path(json_path).stem.lower()
            file_split = next((sp for sp in ("train", "val", "test") if sp in stem), None)

            cat_id_map: dict[int, int] = {}
            for cat in coco.get("categories", []):
                name = cat.get("name", "").strip()
                if not name:
                    continue
                if name in existing_cats:
                    cat_id_map[cat["id"]] = existing_cats[name]
                else:
                    cur = conn.execute(
                        "INSERT INTO categories(project_id,name,color,created_at)"
                        " VALUES(?,?,?,?)",
                        (pid, name,
                         _IMPORT_PALETTE[len(existing_cats) % len(_IMPORT_PALETTE)],
                         now_iso()))
                    cat_id_map[cat["id"]] = cur.lastrowid
                    existing_cats[name] = cur.lastrowid

            img_id_map: dict[int, int] = {}
            for img in coco.get("images", []):
                fname = Path(img.get("file_name", "")).name
                if not fname:
                    continue
                zip_path = img_in_zip.get(fname)
                if zip_path is None:
                    continue

                stored = unique_name(fname)
                dst = IMAGE_DIR / stored
                dst.write_bytes(zf.read(zip_path))
                # Bake EXIF orientation so file dims == displayed dims.
                # We then trust the on-disk dimensions over the COCO metadata,
                # since the file may have been rotated by normalization.
                try:
                    w, h = normalize_image_orientation(dst)
                except Exception:
                    w = int(img.get("width", 0))
                    h = int(img.get("height", 0))
                make_thumb(dst, stored)

                media_id = _insert_media(
                    conn, project_id=pid,
                    original_name=fname, stored_name=stored,
                    rel_path=rel_from_path(dst),
                    media_type="image", width=w, height=h)
                if file_split:
                    conn.execute("UPDATE media SET split=? WHERE id=?",
                                 (file_split, media_id))
                img_id_map[img["id"]] = media_id
                total_images += 1

            for ann in coco.get("annotations", []):
                media_id  = img_id_map.get(ann.get("image_id"))
                cat_db_id = cat_id_map.get(ann.get("category_id"))
                if media_id is None or cat_db_id is None:
                    continue
                bbox = ann.get("bbox", [])
                if len(bbox) != 4:
                    continue
                x, y, w, h = (float(v) for v in bbox)
                if w <= 0 or h <= 0:
                    continue
                conn.execute(
                    "INSERT INTO annotations"
                    "(media_id,category_id,x,y,w,h,score,source,created_at)"
                    " VALUES(?,?,?,?,?,?,NULL,'manual',?)",
                    (media_id, cat_db_id, x, y, w, h, now_iso()))
                total_anns += 1

    return total_images, total_anns


@app.route("/p/<int:pid>/import/zip", methods=["POST"])
@auth
def import_zip(pid):
    """Import ZIP into an existing project."""
    _get_project(pid)
    f = request.files.get("zipfile")
    if not f or not f.filename:
        return redirect(url_for("project_index", pid=pid))
    try:
        n_img, n_ann = _do_import_zip(pid, f)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return redirect(url_for("project_index", pid=pid,
                            imported_i=n_img, imported_a=n_ann))


@app.route("/import/zip", methods=["POST"])
@auth
def import_zip_new():
    """Create a new project from a ZIP import."""
    name = (request.form.get("name") or "").strip()
    f = request.files.get("zipfile")
    if not name or not f or not f.filename:
        return redirect(url_for("projects"))

    with db() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO projects(name,description,created_at) VALUES(?,?,?)",
                (name, "ZIPインポートで作成", now_iso()))
            pid = cur.lastrowid
        except sqlite3.IntegrityError:
            return jsonify({"error": f"プロジェクト名「{name}」は既に存在します"}), 409

    try:
        n_img, n_ann = _do_import_zip(pid, f)
    except ValueError as e:
        # roll back project creation
        with db() as conn:
            conn.execute("DELETE FROM projects WHERE id=?", (pid,))
        return jsonify({"error": str(e)}), 400

    return redirect(url_for("project_index", pid=pid,
                            imported_i=n_img, imported_a=n_ann))


# ── admin: users ──────────────────────────────────────────────────────────────

@app.route("/admin/users")
@auth
def admin_users():
    if REQUIRE_LOGIN and not current_user.is_admin:
        abort(403)
    with db() as conn:
        users = conn.execute(
            "SELECT id,username,is_admin,created_at FROM users ORDER BY id").fetchall()
    return render_template("admin_users.html", users=users)


@app.route("/admin/users", methods=["POST"])
@auth
def admin_add_user():
    if REQUIRE_LOGIN and not current_user.is_admin:
        abort(403)
    username = (request.form.get("username") or "").strip()
    password = (request.form.get("password") or "").strip()
    if username and password:
        with db() as conn:
            try:
                conn.execute(
                    "INSERT INTO users(username,password_hash,is_admin,created_at) VALUES(?,?,?,?)",
                    (username, generate_password_hash(password),
                     1 if request.form.get("is_admin") else 0, now_iso()))
            except sqlite3.IntegrityError:
                pass
    return redirect(url_for("admin_users"))


@app.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@auth
def admin_delete_user(user_id):
    if REQUIRE_LOGIN and not current_user.is_admin:
        abort(403)
    with db() as conn:
        conn.execute("DELETE FROM users WHERE id=?", (user_id,))
    return redirect(url_for("admin_users"))


# ── job worker ────────────────────────────────────────────────────────────────

def _process_video_extract(job_id, payload):
    import cv2
    video_id = payload["video_id"]
    interval_sec = payload.get("interval_sec", 1.0)
    project_id = payload["project_id"]

    with db() as conn:
        video = conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
    if not video:
        raise RuntimeError("video not found")

    cap = cv2.VideoCapture(str(path_from_rel(video["rel_path"])))
    if not cap.isOpened():
        raise RuntimeError("could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(int(round(fps * interval_sec)), 1)

    with db() as conn:
        conn.execute("UPDATE videos SET fps=?,frame_count=? WHERE id=?",
                     (fps, frame_count, video_id))

    extracted = 0
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % step == 0:
            sec = frame_idx / fps
            fname = f"video{video_id:04d}_frame{frame_idx:08d}_{sec:.2f}s.jpg"
            fpath = FRAME_DIR / fname
            cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            make_thumb(fpath, fname)
            h, w = frame.shape[:2]
            with db() as conn:
                _insert_media(conn, project_id=project_id,
                              original_name=f"{video['original_name']} @ {sec:.2f}s",
                              stored_name=fname, rel_path=rel_from_path(fpath),
                              media_type="video_frame", width=w, height=h,
                              source_video_id=video_id, frame_index=frame_idx,
                              timestamp_sec=sec)
            extracted += 1
            if extracted % 50 == 0:
                with db() as conn:
                    conn.execute("UPDATE jobs SET result=?,updated_at=? WHERE id=?",
                                 (json.dumps({"extracted": extracted}), now_iso(), job_id))
        frame_idx += 1
    cap.release()
    return {"extracted": extracted}


def _process_batch_annotate(job_id, payload):
    project_id = payload["project_id"]
    model_id = payload["model_id"]
    media_ids = payload["media_ids"]
    conf_th = payload.get("conf_th", 0.25)
    iou_th = payload.get("iou_th", 0.45)

    with db() as conn:
        model_row = conn.execute("SELECT * FROM onnx_models WHERE id=?", (model_id,)).fetchone()
    if not model_row:
        raise RuntimeError("model not found")

    cfg = dict(model_row)
    class_names = [x.strip() for x in cfg["class_names"].split(",") if x.strip()]
    if not class_names:
        with db() as conn:
            class_names = [r["name"] for r in conn.execute(
                "SELECT name FROM categories WHERE project_id=? ORDER BY id",
                (project_id,)).fetchall()]

    from auto_annotate import run_yolo_onnx
    total = 0
    for i, media_id in enumerate(media_ids):
        with db() as conn:
            conn.execute("UPDATE jobs SET result=?,updated_at=? WHERE id=?",
                         (json.dumps({"progress": i, "total": len(media_ids)}),
                          now_iso(), job_id))
            media = conn.execute("SELECT * FROM media WHERE id=?", (media_id,)).fetchone()
        if not media:
            continue
        try:
            detections = run_yolo_onnx(cfg, str(path_from_rel(media["rel_path"])),
                                       class_names, conf_th, iou_th)
        except Exception:
            continue
        with db() as conn:
            _store_detections(conn, project_id, media_id, detections)
        total += len(detections)
    return {"total_detections": total, "processed": len(media_ids)}


def _job_worker():
    while True:
        try:
            with db() as conn:
                job = conn.execute(
                    "SELECT * FROM jobs WHERE status='pending' ORDER BY created_at LIMIT 1"
                ).fetchone()
                if job:
                    updated = conn.execute(
                        "UPDATE jobs SET status='running',updated_at=? WHERE id=? AND status='pending'",
                        (now_iso(), job["id"])).rowcount
                    if updated == 0:
                        job = None
            if job:
                payload = json.loads(job["payload"])
                try:
                    if job["type"] == "video_extract":
                        result = _process_video_extract(job["id"], payload)
                    elif job["type"] == "batch_annotate":
                        result = _process_batch_annotate(job["id"], payload)
                    else:
                        result = {"error": f"unknown type: {job['type']}"}
                    with db() as conn:
                        conn.execute(
                            "UPDATE jobs SET status='done',result=?,updated_at=? WHERE id=?",
                            (json.dumps(result), now_iso(), job["id"]))
                except Exception as e:
                    with db() as conn:
                        conn.execute(
                            "UPDATE jobs SET status='error',result=?,updated_at=? WHERE id=?",
                            (json.dumps({"error": str(e)}), now_iso(), job["id"]))
        except Exception:
            pass
        time.sleep(2)


# ── startup ───────────────────────────────────────────────────────────────────

_initialized = False


@app.before_request
def _boot():
    global _initialized
    if not _initialized:
        _initialized = True
        init_db()
        threading.Thread(target=_job_worker, daemon=True, name="job-worker").start()


if __name__ == "__main__":
    init_db()
    debug = os.getenv("FLASK_DEBUG", "1") == "1"
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        threading.Thread(target=_job_worker, daemon=True, name="job-worker").start()
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=debug)
