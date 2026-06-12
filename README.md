# Flask COCO Annotator Sample

Flaskで動く、COCO 1.0風の矩形アノテーション作成サンプルです。
画像一括投入、動画からのフレーム抽出、クラス別矩形描画、ONNX自動アノテーション、COCO JSON/ZIP出力、画像・動画の物理削除を入れています。

## できること

- 画像の一括アップロード
- 動画アップロード後、指定秒ごとにJPEGフレームへ分割
- クラス追加
- HTML Canvasで矩形アノテーション
- COCO形式JSON出力
- 注釈済み画像 + `annotations/instances_default.json` のZIP出力
- 画像の物理削除。該当アノテーションもDBから削除
- 動画の物理削除。元動画、抽出フレーム、該当アノテーションも削除
- ONNXモデルによる自動アノテーション差し込み

## 起動方法

```bash
cd flask_coco_annotator_sample
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

ブラウザで `http://127.0.0.1:5000` を開きます。

## ONNX自動アノテーション

YOLOv5/YOLOv8系のONNXを想定した簡易デコーダを `auto_annotate.py` に入れています。
モデルごとに出力形状や前処理が違う場合は、このファイルだけ調整してください。

### Windows PowerShell

```powershell
$env:ONNX_MODEL_PATH="C:\models\best.onnx"
$env:ONNX_CLASS_NAMES="person,car,damage"
python app.py
```

### Linux / macOS

```bash
export ONNX_MODEL_PATH=/models/best.onnx
export ONNX_CLASS_NAMES="person,car,damage"
python app.py
```

未設定の場合、画面の「ONNX自動」を押すとエラーになります。手動アノテーション機能はそのまま使えます。

## COCO出力例

```json
{
  "images": [
    {"id": 1, "file_name": "images/sample.jpg", "width": 1920, "height": 1080}
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10,20,100,80], "area": 8000, "segmentation": [], "iscrowd": 0}
  ],
  "categories": [
    {"id": 1, "name": "person", "supercategory": "object"}
  ]
}
```

## データ保存場所

- DB: `instance/annotator.sqlite3`
- 画像: `instance/uploads/images/`
- 動画: `instance/uploads/videos/`
- 動画抽出フレーム: `instance/uploads/frames/`
- エクスポート: `instance/exports/`

> `instance/` 配下はランタイムデータ（DB・アップロード画像・エクスポートZIP）で、
> サイズが GB 規模になるためリポジトリには含めていません。
> チーム共有のスナップショット（バックアップ・初期データセット等）は
> ownCloud で配布しています:
> <https://bee.bndinc.net/owncloud/index.php/s/FAaBLc2umpfEXhs>

## 注意点

これは実装たたき台です。本番化するなら最低限、以下を追加してください。

- ログイン・権限管理
- プロジェクト単位のデータ分離
- アノテーション履歴・復元
- 大容量アップロードの非同期処理
- 動画フレーム抽出のジョブキュー化
- ONNXモデルごとの前処理・後処理設定画面
- COCO train/val split
- バックアップ、監査ログ
