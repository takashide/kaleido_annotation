from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image


def letterbox(img: Image.Image, new_shape=640):
    w, h = img.size
    scale = min(new_shape / w, new_shape / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (new_shape, new_shape), (114, 114, 114))
    pad_x = (new_shape - nw) // 2
    pad_y = (new_shape - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def nms(boxes, scores, iou_th=0.45):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter + 1e-9
        order = order[np.where(inter / union <= iou_th)[0] + 1]
    return keep


def _prepare_output(raw):
    arr = np.squeeze(np.asarray(raw)).astype(np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Unsupported ONNX output shape: {arr.shape}")
    # YOLOv8 returns [84, 8400]; YOLOv5 returns [25200, 85]
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 512:
        arr = arr.T
    return arr


def _decode_rows(arr, class_names, conf_th):
    detections = []
    num_classes = max(len(class_names), 1)
    for row in arr:
        cols = row.shape[0]
        if cols == 6:
            x1, y1, x2, y2, score, cls_id = row[:6]
            if score < conf_th:
                continue
            detections.append((float(x1), float(y1), float(x2), float(y2),
                                float(score), int(cls_id)))
        elif cols >= 5 + num_classes:
            # YOLOv5: cx,cy,w,h,obj,class_scores...
            cx, cy, bw, bh, obj = row[:5]
            cls_scores = row[5:]
            cls_id = int(np.argmax(cls_scores))
            score = float(obj * cls_scores[cls_id])
            if score < conf_th:
                continue
            x1 = cx - bw / 2; y1 = cy - bh / 2
            x2 = cx + bw / 2; y2 = cy + bh / 2
            detections.append((float(x1), float(y1), float(x2), float(y2), score, cls_id))
        elif cols >= 4 + num_classes:
            # YOLOv8: cx,cy,w,h,class_scores...
            cx, cy, bw, bh = row[:4]
            cls_scores = row[4:]
            cls_id = int(np.argmax(cls_scores))
            score = float(cls_scores[cls_id])
            if score < conf_th:
                continue
            x1 = cx - bw / 2; y1 = cy - bh / 2
            x2 = cx + bw / 2; y2 = cy + bh / 2
            detections.append((float(x1), float(y1), float(x2), float(y2), score, cls_id))
    return detections


def _build_providers(use_gpu: bool):
    if not use_gpu:
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        available = [p for p in ort.get_available_providers()
                     if "CUDA" in p or "TensorRT" in p]
        return available + ["CPUExecutionProvider"] if available else ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def run_yolo_onnx(model_cfg: dict, image_path: str,
                  class_names: List[str], conf_th=0.25, iou_th=0.45) -> List[Dict]:
    """
    Run YOLO-style ONNX inference.

    model_cfg keys:
      path        – absolute path to .onnx file
      input_size  – square input side length (default 640)
      model_type  – 'auto' | 'yolov5' | 'yolov8' | 'nms6'
      normalize   – 'div255' (YOLO default) | 'imagenet'
      use_gpu     – 0 or 1
    """
    try:
        import onnxruntime as ort
    except ImportError as e:
        raise RuntimeError("onnxruntime is not installed") from e

    input_size = int(model_cfg.get("input_size", 640))
    normalize  = model_cfg.get("normalize", "div255")
    use_gpu    = bool(model_cfg.get("use_gpu", 0))

    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size
    lb, scale, pad_x, pad_y = letterbox(img, input_size)

    x = np.asarray(lb, dtype=np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))  # HWC → CHW
    if normalize == "imagenet":
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    x = x[None, :, :, :]  # add batch dim

    providers = _build_providers(use_gpu)
    sess = ort.InferenceSession(str(model_cfg["path"]), providers=providers)
    input_name = sess.get_inputs()[0].name
    outputs = sess.run(None, {input_name: x})

    arr = _prepare_output(outputs[0])
    decoded = _decode_rows(arr, class_names, conf_th)

    boxes, scores, class_ids = [], [], []
    for x1, y1, x2, y2, score, cls_id in decoded:
        x1 = (x1 - pad_x) / scale;  x2 = (x2 - pad_x) / scale
        y1 = (y1 - pad_y) / scale;  y2 = (y2 - pad_y) / scale
        x1 = max(0.0, min(float(orig_w - 1), x1))
        x2 = max(0.0, min(float(orig_w),     x2))
        y1 = max(0.0, min(float(orig_h - 1), y1))
        y2 = max(0.0, min(float(orig_h),     y2))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        scores.append(score)
        class_ids.append(cls_id)

    final = []
    for cid in sorted(set(class_ids)):
        inds = [i for i, c in enumerate(class_ids) if c == cid]
        kept = nms([boxes[i] for i in inds], [scores[i] for i in inds], iou_th)
        for k in kept:
            i = inds[k]
            x1, y1, x2, y2 = boxes[i]
            name = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
            final.append({
                "class_id": int(cid),
                "class_name": name,
                "score": round(float(scores[i]), 4),
                "bbox": [round(float(x1), 2), round(float(y1), 2),
                         round(float(x2 - x1), 2), round(float(y2 - y1), 2)],
            })
    final.sort(key=lambda d: d["score"], reverse=True)
    return final
