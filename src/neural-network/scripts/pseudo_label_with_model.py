#!/usr/bin/env python3
"""
Pseudo-label images with a trained YOLOSeg checkpoint.

This script runs inference on an image folder and writes YOLO-format
bounding box labels so the generated labels can be reused for training.

Usage examples:
  python scripts/pseudo_label_with_model.py \
    --checkpoint experiments/unified_v3/best.pt \
    --cfg config/yolov8_sidewalk.yaml \
    --input-dir data/sources/new_images \
    --output-labels data/pseudo_labels/new_images \
    --output-vis data/pseudo_labels/new_images_vis

  python scripts/pseudo_label_with_model.py \
    --checkpoint experiments/unified_v3/best.pt \
    --cfg config/yolov8_sidewalk.yaml \
    --input-dir data/sources/new_images \
    --output-labels data/pseudo_labels/new_images \
    --conf-thresh 0.6 --iou-thresh 0.45 --min-box-size 10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch
import yaml

NN_ROOT = Path(__file__).resolve().parents[1]
if str(NN_ROOT) not in sys.path:
    sys.path.insert(0, str(NN_ROOT))

from models.yolo import YOLOSegModel

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pseudo-label images with a trained YOLO checkpoint")
    ap.add_argument("--checkpoint", required=True, help="Path to trained checkpoint (.pt)")
    ap.add_argument("--cfg", required=True, help="Path to model/data yaml config")
    ap.add_argument("--input-dir", required=True, help="Folder with images to pseudo-label")
    ap.add_argument("--output-labels", required=True, help="Folder to write YOLO .txt labels")
    ap.add_argument("--output-vis", default="", help="Optional folder to save debug visualizations")
    ap.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    ap.add_argument("--conf-thresh", type=float, default=0.60, help="Confidence threshold")
    ap.add_argument("--iou-thresh", type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--min-box-size", type=float, default=8.0, help="Drop boxes smaller than this size in pixels")
    ap.add_argument("--device", default="cuda:0", help="Device, e.g. cuda:0 or cpu")
    return ap.parse_args()


def load_model(checkpoint_path: Path, cfg_path: Path, device: torch.device) -> Tuple[YOLOSegModel, Dict]:
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    class_names = cfg["data"]["names"]
    model = YOLOSegModel(cfg["model"], len(class_names))

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, cfg


def preprocess(img_bgr, imgsz: int, device: torch.device):
    h, w = img_bgr.shape[:2]
    resized = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return tensor.to(device), (h, w)


def decode_predictions(outputs, num_classes: int, imgsz: int, conf_thresh: float):
    """Decode head outputs into xyxy boxes on the imgsz x imgsz inference plane."""
    strides = {"P3": 8, "P4": 16, "P5": 32, "P6": 64}

    all_boxes = []
    all_scores = []
    all_classes = []

    for level, stride in strides.items():
        if level not in outputs:
            continue

        pred = outputs[level]
        box_pred = pred["box"]
        cls_pred = pred["cls"]

        bsz, _, h, w = box_pred.shape
        if bsz != 1:
            continue

        cls_scores = torch.sigmoid(cls_pred)
        max_scores, max_classes = cls_scores.max(dim=1)
        mask = max_scores > conf_thresh

        y_idx, x_idx = torch.where(mask[0])
        if y_idx.numel() == 0:
            continue

        tx = box_pred[0, 0, y_idx, x_idx]
        ty = box_pred[0, 1, y_idx, x_idx]
        tw = torch.exp(box_pred[0, 2, y_idx, x_idx])
        th = torch.exp(box_pred[0, 3, y_idx, x_idx])

        cx = (x_idx.float() + tx) * stride
        cy = (y_idx.float() + ty) * stride
        bw = tw * stride
        bh = th * stride

        x1 = torch.clamp(cx - bw / 2, 0, imgsz)
        y1 = torch.clamp(cy - bh / 2, 0, imgsz)
        x2 = torch.clamp(cx + bw / 2, 0, imgsz)
        y2 = torch.clamp(cy + bh / 2, 0, imgsz)

        boxes = torch.stack([x1, y1, x2, y2], dim=1)
        scores = max_scores[0, y_idx, x_idx]
        classes = max_classes[0, y_idx, x_idx]

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_classes.append(classes)

    if not all_boxes:
        return (
            torch.zeros((0, 4), device=next(iter(outputs.values()))["box"].device),
            torch.zeros((0,), device=next(iter(outputs.values()))["box"].device),
            torch.zeros((0,), device=next(iter(outputs.values()))["box"].device, dtype=torch.long),
        )

    return torch.cat(all_boxes, dim=0), torch.cat(all_scores, dim=0), torch.cat(all_classes, dim=0)


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thresh: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = torch.argsort(scores, descending=True)

    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break

        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        w = (xx2 - xx1).clamp(min=0)
        h = (yy2 - yy1).clamp(min=0)
        inter = w * h
        union = areas[i] + areas[rest] - inter + 1e-9
        iou = inter / union

        order = rest[iou <= iou_thresh]

    return torch.stack(keep)


def classwise_nms(boxes: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor, iou_thresh: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)

    keep_all = []
    for cls_id in classes.unique():
        mask = classes == cls_id
        cls_idx = torch.where(mask)[0]
        keep_local = nms(boxes[mask], scores[mask], iou_thresh)
        keep_all.append(cls_idx[keep_local])

    if not keep_all:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    return torch.cat(keep_all)


def xyxy_to_yolo(x1, y1, x2, y2, w, h):
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0

    return (
        cx / max(1.0, float(w)),
        cy / max(1.0, float(h)),
        bw / max(1.0, float(w)),
        bh / max(1.0, float(h)),
    )


def draw_vis(img, detections: List[Tuple[int, float, float, float, float, float]], class_names: List[str]):
    colors = [(0, 200, 0), (0, 0, 220), (255, 220, 0), (220, 0, 220)]
    out = img.copy()
    for cls_id, conf, x1, y1, x2, y2 in detections:
        color = colors[cls_id % len(colors)]
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(out, p1, p2, color, 2)
        label = f"{class_names[cls_id]} {conf:.2f}"
        cv2.putText(out, label, (p1[0], max(12, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def main():
    args = parse_args()

    checkpoint = Path(args.checkpoint)
    cfg_path = Path(args.cfg)
    input_dir = Path(args.input_dir)
    output_labels = Path(args.output_labels)
    output_vis = Path(args.output_vis) if args.output_vis else None

    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")

    output_labels.mkdir(parents=True, exist_ok=True)
    if output_vis is not None:
        output_vis.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model, cfg = load_model(checkpoint, cfg_path, device)
    class_names = cfg["data"]["names"]
    num_classes = len(class_names)

    images = sorted([p for p in input_dir.rglob("*") if p.suffix.lower() in VALID_EXTS])
    if not images:
        print(f"No images found in {input_dir}")
        return

    total_written = 0
    total_images_with_labels = 0

    print(f"Using device: {device}")
    print(f"Found {len(images)} images")

    with torch.no_grad():
        for i, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[WARN] Cannot read image: {img_path}")
                continue

            tensor, (orig_h, orig_w) = preprocess(img, args.imgsz, device)
            outputs = model(tensor)
            boxes, scores, classes = decode_predictions(outputs["preds"], num_classes, args.imgsz, args.conf_thresh)

            keep = classwise_nms(boxes, scores, classes, args.iou_thresh)
            boxes = boxes[keep]
            scores = scores[keep]
            classes = classes[keep]

            sx = orig_w / float(args.imgsz)
            sy = orig_h / float(args.imgsz)

            lines = []
            vis_dets = []

            for b, s, c in zip(boxes, scores, classes):
                x1, y1, x2, y2 = b.tolist()
                x1, x2 = x1 * sx, x2 * sx
                y1, y2 = y1 * sy, y2 * sy

                bw = x2 - x1
                bh = y2 - y1
                if bw < args.min_box_size or bh < args.min_box_size:
                    continue

                cx, cy, nw, nh = xyxy_to_yolo(x1, y1, x2, y2, orig_w, orig_h)
                cls_id = int(c.item())
                conf = float(s.item())
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                vis_dets.append((cls_id, conf, x1, y1, x2, y2))

            out_label = output_labels / f"{img_path.stem}.txt"
            out_label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

            if lines:
                total_images_with_labels += 1
                total_written += len(lines)

            if output_vis is not None:
                vis = draw_vis(img, vis_dets, class_names)
                cv2.imwrite(str(output_vis / img_path.name), vis)

            if i % 100 == 0 or i == len(images):
                print(f"[{i}/{len(images)}] labeled_images={total_images_with_labels}, boxes={total_written}")

    print("\nDone pseudo-labeling")
    print(f"Images processed: {len(images)}")
    print(f"Images with >=1 label: {total_images_with_labels}")
    print(f"Total boxes written: {total_written}")
    print(f"Label output: {output_labels}")
    if output_vis is not None:
        print(f"Visualization output: {output_vis}")


if __name__ == "__main__":
    main()
