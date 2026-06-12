const PID = window.PROJECT_ID;
let MID   = window.MEDIA_ID;

let state = {
  media: null,
  categories: [],
  annotations: [],
  img: new Image(),
  scale: 1,
  selected: -1,
  drawing: false,
  startX: 0, startY: 0,
  draft: null,
  resizing: null,   // {handle:'nw'|'n'|..., orig: {...annotation}}
  moving: null,     // {orig: {...annotation}, startX, startY, moved: bool}
  dirty: false,
};

// palette used as fallback when categories share the same stored color
const CAT_PALETTE = [
  '#ff5a00','#1976d2','#388e3c','#7b1fa2','#f57c00',
  '#c2185b','#0097a7','#5d4037','#303f9f','#e64a19',
  '#00897b','#546e7a','#c62828','#7cb342','#ffb300',
];

let mediaList = [];
let currentIdx = 0;

// persists across media navigation
let lastCategoryId = null;

// copy/paste buffer (annotation without id) — persists across navigation,
// page reloads and other tabs via localStorage (scoped per project)
const CLIPBOARD_KEY = `cocoann_clipboard_p${PID}`;
let clipboard = null;
try {
  const saved = localStorage.getItem(CLIPBOARD_KEY);
  if (saved) clipboard = JSON.parse(saved);
} catch (_) {}

function setClipboard(v) {
  clipboard = v;
  try {
    if (v) localStorage.setItem(CLIPBOARD_KEY, JSON.stringify(v));
    else   localStorage.removeItem(CLIPBOARD_KEY);
  } catch (_) {}
}

// cross-tab sync
window.addEventListener('storage', e => {
  if (e.key === CLIPBOARD_KEY) {
    try { clipboard = e.newValue ? JSON.parse(e.newValue) : null; } catch (_) {}
  }
});

const HANDLE_SIZE = 8;  // screen px (half-size for hit-test)

const canvas   = document.getElementById('canvas');
const ctx      = canvas.getContext('2d');
const catSel   = document.getElementById('categorySelect');
const annList  = document.getElementById('annList');
const modelSel = document.getElementById('modelSelect');
const confEl   = document.getElementById('confTh');
const iouEl    = document.getElementById('iouTh');
const slider   = document.getElementById('navSlider');
const navInput = document.getElementById('navInput');
const navCnt   = document.getElementById('navCounter');
const navInfo  = document.getElementById('navInfo');
const mediaTitle = document.getElementById('mediaTitle');
const mediaInfo  = document.getElementById('mediaInfo');

// ── canvas helpers ──────────────────────────────────────────────────────────

function toImage(x, y) { return {x: x / state.scale, y: y / state.scale}; }

function eventPos(e) {
  const r = canvas.getBoundingClientRect();
  return {x: e.clientX - r.left, y: e.clientY - r.top};
}

function catById(id) {
  const idx = state.categories.findIndex(c => Number(c.id) === Number(id));
  if (idx < 0) return {name:'?', color:'#888'};
  const c = state.categories[idx];
  // if multiple categories share this stored color, fall back to palette-by-index
  // so each class still renders as a distinct color in the annotator.
  const stored = (c.color || '').toLowerCase();
  const duplicates = state.categories.filter(x => (x.color || '').toLowerCase() === stored).length;
  const color = (!stored || duplicates > 1) ? CAT_PALETTE[idx % CAT_PALETTE.length] : c.color;
  return {...c, color};
}

function normalizeRect(r) {
  let {x, y, w, h} = r;
  if (w < 0) { x += w; w *= -1; }
  if (h < 0) { y += h; h *= -1; }
  x = Math.max(0, Math.min(x, state.media.width  - 1));
  y = Math.max(0, Math.min(y, state.media.height - 1));
  w = Math.max(1, Math.min(w, state.media.width  - x));
  h = Math.max(1, Math.min(h, state.media.height - y));
  return {...r, x, y, w, h};
}

function labelTextOf(a) {
  const c = catById(a.category_id);
  return `${c.name}${a.score ? ' ' + Number(a.score).toFixed(2) : ''}`;
}

// screen-space rect of the class-name tag above annotation a
function labelRectOf(a) {
  const prev = ctx.font;
  ctx.font = '14px sans-serif';
  const tw = ctx.measureText(labelTextOf(a)).width + 8;
  ctx.font = prev;
  const lx = a.x * state.scale;
  const ly = Math.max(0, a.y * state.scale - 20);
  return {x: lx, y: ly, w: tw, h: 20};
}

function drawRect(a, selected=false) {
  const c = catById(a.category_id);
  ctx.save();
  ctx.lineWidth = selected ? 4 : 2;
  ctx.strokeStyle = c.color || '#ff5a00';
  ctx.fillStyle   = c.color || '#ff5a00';
  ctx.globalAlpha = 0.95;
  ctx.strokeRect(a.x * state.scale, a.y * state.scale,
                 a.w * state.scale, a.h * state.scale);
  const lr = labelRectOf(a);
  ctx.fillRect(lr.x, lr.y, lr.w, lr.h);
  if (selected) {
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 2;
    ctx.strokeRect(lr.x + 0.5, lr.y + 0.5, lr.w - 1, lr.h - 1);
  }
  ctx.fillStyle = '#fff';
  ctx.font = '14px sans-serif';
  ctx.fillText(labelTextOf(a), lr.x + 4, lr.y + 15);
  ctx.restore();
}

function drawHandles(a) {
  const x1 = a.x * state.scale, y1 = a.y * state.scale;
  const x2 = (a.x + a.w) * state.scale, y2 = (a.y + a.h) * state.scale;
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const pts = [[x1,y1],[mx,y1],[x2,y1],[x2,my],[x2,y2],[mx,y2],[x1,y2],[x1,my]];
  ctx.save();
  ctx.fillStyle = '#fff';
  ctx.strokeStyle = '#222';
  ctx.lineWidth = 1.5;
  pts.forEach(([px, py]) => {
    ctx.fillRect(px - HANDLE_SIZE/2, py - HANDLE_SIZE/2, HANDLE_SIZE, HANDLE_SIZE);
    ctx.strokeRect(px - HANDLE_SIZE/2, py - HANDLE_SIZE/2, HANDLE_SIZE, HANDLE_SIZE);
  });
  ctx.restore();
}

function render() {
  if (!state.media) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(state.img, 0, 0, canvas.width, canvas.height);
  state.annotations.forEach((a, i) => drawRect(a, i === state.selected));
  if (state.selected >= 0) drawHandles(state.annotations[state.selected]);
  if (state.draft) {
    drawRect({...state.draft, category_id: Number(catSel.value), source:'manual'}, true);
  }
  renderList();
}

function renderList() {
  annList.innerHTML = '';
  state.annotations.forEach((a, i) => {
    const c = catById(a.category_id);
    const div = document.createElement('div');
    div.className = 'ann-item' + (i === state.selected ? ' selected' : '');
    div.innerHTML = `<b style="color:${c.color}">${c.name}</b>
      <span class="hint">${a.source || 'manual'}</span><br>
      x:${a.x.toFixed(0)} y:${a.y.toFixed(0)} w:${a.w.toFixed(0)} h:${a.h.toFixed(0)}
      ${a.score ? ' score:' + Number(a.score).toFixed(2) : ''}`;
    div.onclick = () => { state.selected = i; render(); };
    annList.appendChild(div);
  });
}

// image-space hit test against the full rectangle body (used for right-click
// context menu only — selection happens via the label tag).
function hitTest(x, y) {
  for (let i = state.annotations.length - 1; i >= 0; i--) {
    const a = state.annotations[i];
    if (x >= a.x && x <= a.x + a.w && y >= a.y && y <= a.y + a.h) return i;
  }
  return -1;
}

// screen-space hit test against the class-name tag above each annotation.
// This is the primary selection surface.
function hitLabel(sx, sy) {
  for (let i = state.annotations.length - 1; i >= 0; i--) {
    const r = labelRectOf(state.annotations[i]);
    if (sx >= r.x && sx <= r.x + r.w && sy >= r.y && sy <= r.y + r.h) return i;
  }
  return -1;
}

// screen-space hit-test against the 8 handles of annotation `idx`.
// Returns 'nw'|'n'|'ne'|'e'|'se'|'s'|'sw'|'w'|null.
function hitHandle(idx, sx, sy) {
  if (idx < 0) return null;
  const a = state.annotations[idx];
  const x1 = a.x * state.scale, y1 = a.y * state.scale;
  const x2 = (a.x + a.w) * state.scale, y2 = (a.y + a.h) * state.scale;
  const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
  const tol = HANDLE_SIZE;
  const near = (px, py) => Math.abs(sx - px) <= tol && Math.abs(sy - py) <= tol;
  if (near(x1, y1)) return 'nw';
  if (near(x2, y1)) return 'ne';
  if (near(x1, y2)) return 'sw';
  if (near(x2, y2)) return 'se';
  if (near(mx, y1)) return 'n';
  if (near(mx, y2)) return 's';
  if (near(x1, my)) return 'w';
  if (near(x2, my)) return 'e';
  return null;
}

const HANDLE_CURSOR = {
  n: 'ns-resize', s: 'ns-resize',
  e: 'ew-resize', w: 'ew-resize',
  nw: 'nwse-resize', se: 'nwse-resize',
  ne: 'nesw-resize', sw: 'nesw-resize',
};

function updateCursor(sx, sy, ix, iy) {
  if (state.selected >= 0) {
    const h = hitHandle(state.selected, sx, sy);
    if (h) { canvas.style.cursor = HANDLE_CURSOR[h]; return; }
  }
  canvas.style.cursor = hitLabel(sx, sy) >= 0 ? 'move' : 'crosshair';
}

// ── save indicator ────────────────────────────────────────────────────────────

let _saveToast = null;
function showSaveToast(msg = '保存済み') {
  if (!_saveToast) {
    _saveToast = document.createElement('div');
    _saveToast.style.cssText =
      'position:fixed;bottom:24px;right:24px;background:#333;color:#fff;' +
      'padding:8px 16px;border-radius:8px;font-size:14px;z-index:999;' +
      'transition:opacity .3s;pointer-events:none';
    document.body.appendChild(_saveToast);
  }
  _saveToast.textContent = msg;
  _saveToast.style.opacity = '1';
  clearTimeout(_saveToast._t);
  _saveToast._t = setTimeout(() => { _saveToast.style.opacity = '0'; }, 1500);
}

// ── canvas events ────────────────────────────────────────────────────────────

canvas.addEventListener('mousedown', e => {
  if (e.button !== 0) return;
  closeCtxMenu();
  const p = eventPos(e), ip = toImage(p.x, p.y);

  // 1. resize handle on currently selected annotation
  if (state.selected >= 0) {
    const h = hitHandle(state.selected, p.x, p.y);
    if (h) {
      state.resizing = {handle: h, orig: {...state.annotations[state.selected]}};
      return;
    }
  }

  // 2. click on class-name label tag → select + start move
  const hit = hitLabel(p.x, p.y);
  if (hit >= 0) {
    state.selected = hit;
    state.moving = {
      orig: {...state.annotations[hit]},
      startX: ip.x, startY: ip.y,
      moved: false,
    };
    render();
    return;
  }

  // 3. click elsewhere → draw a new rectangle
  state.drawing = true; state.selected = -1;
  state.startX = ip.x; state.startY = ip.y;
  state.draft = {x: ip.x, y: ip.y, w: 0, h: 0};
  render();
});

canvas.addEventListener('mousemove', e => {
  const p = eventPos(e), ip = toImage(p.x, p.y);

  if (state.resizing) {
    const o = state.resizing.orig, h = state.resizing.handle;
    let x1 = o.x, y1 = o.y, x2 = o.x + o.w, y2 = o.y + o.h;
    if (h.includes('w')) x1 = ip.x;
    if (h.includes('e')) x2 = ip.x;
    if (h.includes('n')) y1 = ip.y;
    if (h.includes('s')) y2 = ip.y;
    const nx = Math.min(x1, x2), ny = Math.min(y1, y2);
    const nw = Math.abs(x2 - x1), nh = Math.abs(y2 - y1);
    Object.assign(state.annotations[state.selected], normalizeRect({x: nx, y: ny, w: nw, h: nh}));
    render();
    return;
  }

  if (state.moving) {
    const m = state.moving, o = m.orig;
    const dx = ip.x - m.startX, dy = ip.y - m.startY;
    if (Math.abs(dx) > 1 || Math.abs(dy) > 1) m.moved = true;
    const nx = Math.max(0, Math.min(state.media.width  - o.w, o.x + dx));
    const ny = Math.max(0, Math.min(state.media.height - o.h, o.y + dy));
    state.annotations[state.selected].x = nx;
    state.annotations[state.selected].y = ny;
    render();
    return;
  }

  if (state.drawing) {
    state.draft = normalizeRect({x: state.startX, y: state.startY,
                                  w: ip.x - state.startX, h: ip.y - state.startY});
    render();
    return;
  }

  updateCursor(p.x, p.y, ip.x, ip.y);
});

canvas.addEventListener('mouseup', async () => {
  if (state.resizing) {
    state.resizing = null;
    render();
    await saveAnnotations(true);
    return;
  }
  if (state.moving) {
    const moved = state.moving.moved;
    state.moving = null;
    render();
    if (moved) await saveAnnotations(true);
    return;
  }
  if (!state.drawing) return;
  state.drawing = false;
  const r = normalizeRect(state.draft);
  state.draft = null;
  if (r.w > 2 && r.h > 2) {
    state.annotations.push({...r, category_id: Number(catSel.value), source:'manual'});
    state.selected = state.annotations.length - 1;
    render();
    await saveAnnotations(true);
  } else {
    render();
  }
});

// ── right-click context menu ──────────────────────────────────────────────────

const ctxMenu = document.getElementById('ctxMenu');

canvas.addEventListener('contextmenu', e => {
  e.preventDefault();
  const p = eventPos(e), ip = toImage(p.x, p.y);
  const hit = hitTest(ip.x, ip.y);
  if (hit < 0) return;
  state.selected = hit;
  render();
  showCtxMenu(e.clientX, e.clientY);
});

function showCtxMenu(x, y) {
  ctxMenu.innerHTML = state.categories.map(c => `
    <div class="ctx-item" data-id="${c.id}">
      <span class="ctx-swatch" style="background:${c.color}"></span>${c.name}
    </div>`).join('');
  ctxMenu.querySelectorAll('.ctx-item').forEach(el => {
    el.addEventListener('click', async () => {
      const catId = Number(el.dataset.id);
      state.annotations[state.selected].category_id = catId;
      lastCategoryId = catId;
      catSel.value = catId;
      render();
      closeCtxMenu();
      await saveAnnotations(true);
    });
  });
  ctxMenu.style.display = 'block';
  const mw = ctxMenu.offsetWidth, mh = ctxMenu.offsetHeight;
  ctxMenu.style.left = (x + mw > window.innerWidth  ? x - mw : x) + 'px';
  ctxMenu.style.top  = (y + mh > window.innerHeight ? y - mh : y) + 'px';
}

function closeCtxMenu() { ctxMenu.style.display = 'none'; }

document.addEventListener('click', closeCtxMenu);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeCtxMenu(); });

// ── category select: update selected annotation + remember ────────────────────

catSel.addEventListener('change', async () => {
  lastCategoryId = Number(catSel.value);
  if (state.selected < 0) return;
  state.annotations[state.selected].category_id = Number(catSel.value);
  render();
  await saveAnnotations(true);
});

// ── keyboard ──────────────────────────────────────────────────────────────────

window.addEventListener('keydown', async e => {
  // ignore when typing in input/select/textarea
  if (e.target.matches('input,select,textarea')) return;

  const mod = e.ctrlKey || e.metaKey;

  // Ctrl+C
  if (mod && (e.key === 'c' || e.key === 'C') && state.selected >= 0) {
    const src = state.annotations[state.selected];
    setClipboard({
      category_id: src.category_id,
      x: src.x, y: src.y, w: src.w, h: src.h,
      source: 'manual',
    });
    showSaveToast('コピーしました');
    e.preventDefault();
    return;
  }

  // Ctrl+V
  if (mod && (e.key === 'v' || e.key === 'V') && clipboard) {
    // if the copied category no longer exists in this project, fall back to catSel
    let catId = Number(clipboard.category_id);
    if (!state.categories.some(c => Number(c.id) === catId)) {
      catId = Number(catSel.value);
    }
    const off = 15;
    const np = normalizeRect({
      category_id: catId,
      x: clipboard.x + off,
      y: clipboard.y + off,
      w: clipboard.w,
      h: clipboard.h,
      source: 'manual',
    });
    state.annotations.push(np);
    state.selected = state.annotations.length - 1;
    render();
    await saveAnnotations(true);
    e.preventDefault();
    return;
  }

  if ((e.key === 'Delete' || e.key === 'Backspace') && state.selected >= 0) {
    state.annotations.splice(state.selected, 1);
    state.selected = -1;
    render();
    await saveAnnotations(true);
    return;
  }

  if (e.key === 'ArrowLeft')  prevMedia();
  if (e.key === 'ArrowRight') nextMedia();
});

// ── data loading ─────────────────────────────────────────────────────────────

async function loadMediaList() {
  const res = await fetch(`/p/${PID}/api/media_list`);
  const data = await res.json();
  mediaList = data.media;
  slider.max = Math.max(0, mediaList.length - 1);
  updateNavUI();
}

function updateNavUI() {
  const total = mediaList.length;
  if (total === 0) { navCnt.textContent = '0 / 0'; return; }
  currentIdx = mediaList.findIndex(m => m.id === MID);
  if (currentIdx < 0) currentIdx = 0;

  slider.value   = currentIdx;
  navInput.value = currentIdx + 1;
  navInput.max   = total;
  navCnt.textContent = `${currentIdx + 1} / ${total}`;
  const m = mediaList[currentIdx];
  if (m) {
    const splitBadge = m.split ? ` [${m.split}]` : '';
    navInfo.textContent = `#${m.id} ${m.original_name}${splitBadge}  ann:${m.ann_count}`;
  }
  document.getElementById('btnPrev').disabled = currentIdx <= 0;
  document.getElementById('btnNext').disabled = currentIdx >= total - 1;
}

async function reloadData() {
  const res = await fetch(`/p/${PID}/api/media/${MID}`);
  const data = await res.json();
  state.media       = data.media;
  state.categories  = data.categories;
  state.annotations = data.annotations.map(a => (
    {...a, x: Number(a.x), y: Number(a.y), w: Number(a.w), h: Number(a.h)}
  ));
  state.selected = -1;
  state.dirty = false;

  catSel.innerHTML = '';
  state.categories.forEach(c => {
    const opt = document.createElement('option');
    opt.value = c.id; opt.textContent = `${c.id}: ${c.name}`;
    catSel.appendChild(opt);
  });
  // restore remembered class across navigation
  if (lastCategoryId != null && state.categories.some(c => Number(c.id) === lastCategoryId)) {
    catSel.value = lastCategoryId;
  } else if (catSel.value) {
    lastCategoryId = Number(catSel.value);
  }

  const splitBadge = state.media.split
    ? `<span class="badge badge-${state.media.split}">${state.media.split}</span>` : '';
  mediaTitle.innerHTML = `#${state.media.id} ${state.media.original_name} ${splitBadge}`;
  mediaInfo.innerHTML =
    `ID: ${state.media.id}<br>` +
    `サイズ: ${state.media.width}×${state.media.height}<br>` +
    `種別: ${state.media.media_type}<br>` +
    (state.media.split ? `Split: <b>${state.media.split}</b><br>` : '') +
    (state.media.timestamp_sec != null
      ? `動画: ${state.media.source_video_id} / ${Number(state.media.timestamp_sec).toFixed(2)}s<br>` : '');

  state.img.onload = () => {
    const maxW = Math.min(1100, document.querySelector('.canvas-wrap').clientWidth - 40);
    state.scale = Math.min(1, maxW / state.media.width);
    canvas.width  = Math.round(state.media.width  * state.scale);
    canvas.height = Math.round(state.media.height * state.scale);
    render();
  };
  state.img.src = state.media.url + '?t=' + Date.now();

  updateNavUI();
}

// ── navigation ────────────────────────────────────────────────────────────────

async function navigateTo(idx) {
  if (mediaList.length === 0) return;
  idx = Math.max(0, Math.min(idx, mediaList.length - 1));
  if (idx === currentIdx && mediaList[idx]?.id === MID) return;

  if (state.dirty) {
    const ok = confirm('未保存の変更があります。移動しますか？（変更は破棄されます）');
    if (!ok) {
      slider.value   = currentIdx;
      navInput.value = currentIdx + 1;
      return;
    }
  }

  currentIdx = idx;
  MID = mediaList[idx].id;
  history.pushState(null, '', `/p/${PID}/annotate/${MID}`);
  await reloadData();
}

function prevMedia() { navigateTo(currentIdx - 1); }
function nextMedia() { navigateTo(currentIdx + 1); }

window.addEventListener('popstate', () => {
  const match = location.pathname.match(/\/annotate\/(\d+)/);
  if (match) { MID = parseInt(match[1]); reloadData(); }
});

// ── save / auto-annotate / delete ─────────────────────────────────────────────

async function saveAnnotations(silent = false) {
  const payload = {
    annotations: state.annotations.map(a => ({
      category_id: Number(a.category_id),
      x: a.x, y: a.y, w: a.w, h: a.h,
      score: a.score || null,
      source: a.source || 'manual',
    })),
  };
  const r = await fetch(`/p/${PID}/api/annotations/${MID}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  if (r.ok) {
    state.dirty = false;
    const entry = mediaList.find(m => m.id === MID);
    if (entry) entry.ann_count = state.annotations.length;
    updateNavUI();
    if (silent) {
      showSaveToast('保存済み');
    } else {
      alert('保存しました');
      await reloadData();
    }
  } else {
    alert('保存失敗');
  }
}

async function autoAnnotate() {
  const conf = parseFloat(confEl?.value) || 0.25;
  const iou  = parseFloat(iouEl?.value)  || 0.45;
  const model_id = modelSel?.value ? Number(modelSel.value) : undefined;
  const body = {conf_th: conf, iou_th: iou};
  if (model_id) body.model_id = model_id;

  const r = await fetch(`/p/${PID}/api/auto_annotate/${MID}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body),
  });
  const data = await r.json();
  if (!r.ok) {
    alert((data.error || '自動推論失敗') + (data.detail ? '\n' + data.detail : ''));
    return;
  }
  alert(`自動アノテーション: ${data.detections.length} 件`);
  await reloadData();
}

async function deleteThisMedia() {
  if (!confirm('この画像とアノテーションを物理削除します。戻せません。')) return;
  const r = await fetch(`/p/${PID}/api/media/${MID}`, {method: 'DELETE'});
  if (!r.ok) { alert('削除失敗'); return; }
  const idx = mediaList.findIndex(m => m.id === MID);
  mediaList.splice(idx, 1);
  if (mediaList.length === 0) {
    location.href = `/p/${PID}`;
  } else {
    await navigateTo(Math.min(idx, mediaList.length - 1));
  }
}

// ── history ───────────────────────────────────────────────────────────────────

async function loadHistory() {
  const r = await fetch(`/p/${PID}/api/history/${MID}`);
  const data = await r.json();
  const el = document.getElementById('historyList');
  if (!data.snapshots.length) {
    el.innerHTML = '<small class="hint">履歴なし</small>';
    return;
  }
  el.innerHTML = data.snapshots.map(s => `
    <div class="history-item">
      <div>
        <small>${new Date(s.created_at).toLocaleString('ja')}</small>
        <span class="hint"> ${s.count}件</span>
        ${s.note ? `<span class="hint"> – ${s.note}</span>` : ''}
      </div>
      <button onclick="restoreSnapshot(${s.id})">復元</button>
    </div>
  `).join('');
}

async function restoreSnapshot(snapId) {
  if (!confirm('このスナップショットに復元しますか？現在の注釈は上書きされます。')) return;
  const r = await fetch(`/p/${PID}/api/history/${MID}/restore/${snapId}`, {method:'POST'});
  if (r.ok) { await reloadData(); loadHistory(); }
  else alert('復元失敗');
}

// ── init ──────────────────────────────────────────────────────────────────────

(async () => {
  await reloadData();
  await loadMediaList();
})();
