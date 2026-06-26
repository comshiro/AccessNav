#!/usr/bin/env python3
"""
Pseudo-label images using a generic pretrained detector (TorchVision COCO).

This script is for cases where you do NOT want to use a project-trained checkpoint.
It uses Faster R-CNN pretrained on COCO to propose boxes, then assigns the target
class id from an existing YOLO label file (anchor label) for each image.

Why anchor labels?
- COCO classes do not match your schema (sidewalk, obstacle, curb_ramp, surface_defect).
- We keep your class id from the anchor label and only improve box geometry.

Usage:
  python scripts/pseudo_label_with_torchvision.py \
    --input-dir data/pseudo_input/ps_tagger \
    --anchor-label-dir data/unified/labels \
    --output-labels data/pseudo_labels/ps_tagger_tv \
    --output-vis data/pseudo_labels/ps_tagger_tv_vis \
    --score-thresh 0.35 --min-box-size 12
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision
from torchvision.transforms.functional import to_tensor

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pseudo-label with TorchVision pretrained detector")
    ap.add_argument("--input-dir", required=True, help="Folder of images to pseudo-label")
    ap.add_argument("--anchor-label-dir", required=True, help="Folder with existing YOLO labels used as class/point anchor")
    ap.add_argument("--output-labels", required=True, help="Output YOLO label folder")
    ap.add_argument("--output-vis", default="", help="Optional visualization folder")
    ap.add_argument("--score-thresh", type=float, default=0.35, help="Detector score threshold")
    ap.add_argument("--min-box-size", type=float, default=12.0, help="Minimum width/height in pixels")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    return ap.parse_args()


def find_anchor_label(anchor_root: Path, stem: str) -> Optional[Path]:
    # Fast path: direct lookup
    direct = anchor_root / f"{stem}.txt"
    if direct.exists():
        return direct
    # Fallback: search recursively
    matches = list(anchor_root.rglob(f"{stem}.txt"))
    return matches[0] if matches else None


def read_anchor(label_path: Path) -> Optional[Tuple[int, float, float, float, float]]:
    try:
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return None
        parts = lines[0].split()
        if len(parts) < 5:
            return None
        cls_id = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        return cls_id, cx, cy, w, h
    except Exception:
        return None


def choose_box(boxes: np.ndarray, scores: np.ndarray, anchor_xy: Tuple[float, float]) -> Optional[np.ndarray]:
    if boxes.size == 0:
        return None

    ax, ay = anchor_xy

    # Prefer boxes that contain the anchor point.
    contains = (boxes[:, 0] <= ax) & (boxes[:, 1] <= ay) & (boxes[:, 2] >= ax) & (boxes[:, 3] >= ay)
    if contains.any():
        idxs = np.where(contains)[0]
        best = idxs[np.argmax(scores[idxs])]
        return boxes[best]

    # Otherwise nearest box center to anchor.
    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1)
    d2 = (centers[:, 0] - ax) ** 2 + (centers[:, 1] - ay) ** 2
    best = int(np.argmin(d2))
    return boxes[best]


def xyxy_to_yolo(box: np.ndarray, w: int, h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box.tolist()
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / max(1.0, w), cy / max(1.0, h), bw / max(1.0, w), bh / max(1.0, h)


def draw_vis(img: np.ndarray, anchor_xy: Tuple[int, int], box: np.ndarray, cls_id: int):
    out = img.copy()
    ax, ay = anchor_xy
    cv2.circle(out, (ax, ay), 5, (0, 255, 255), -1)
    x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.putText(out, f"cls={cls_id}", (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 1, cv2.LINE_AA)
    return out


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    anchor_dir = Path(args.anchor_label_dir)
    out_labels = Path(args.output_labels)
    out_vis = Path(args.output_vis) if args.output_vis else None

    if not input_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {input_dir}")
    if not anchor_dir.exists():
        raise FileNotFoundError(f"Anchor label dir not found: {anchor_dir}")

    out_labels.mkdir(parents=True, exist_ok=True)
    if out_vis is not None:
        out_vis.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    # External pretrained model (not your project checkpoint).
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()

    images = sorted([p for p in input_dir.rglob("*") if p.suffix.lower() in VALID_EXTS])
    if not images:
        print(f"No images found in {input_dir}")
        return

    done = 0
    fallback_anchor = 0

    print(f"Using device: {device}")
    print(f"Images found: {len(images)}")

    with torch.no_grad():
        for i, img_path in enumerate(images, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            anchor_path = find_anchor_label(anchor_dir, img_path.stem)
            anchor = read_anchor(anchor_path) if anchor_path else None
            if anchor is None:
                continue

            cls_id, acx, acy, aw, ah = anchor
            ax = int(round(acx * w))
            ay = int(round(acy * h))

            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensor = to_tensor(rgb).to(device)
            pred = model([tensor])[0]

            boxes = pred["boxes"].detach().cpu().numpy()
            scores = pred["scores"].detach().cpu().numpy()

            keep = scores >= args.score_thresh
            boxes = boxes[keep]
            scores = scores[keep]

            if boxes.size > 0:
                bw = boxes[:, 2] - boxes[:, 0]
                bh = boxes[:, 3] - boxes[:, 1]
                size_keep = (bw >= args.min_box_size) & (bh >= args.min_box_size)
                boxes = boxes[size_keep]
                scores = scores[size_keep]

            chosen = choose_box(boxes, scores, (ax, ay))
            if chosen is None:
                # Fallback to anchor box geometry if detector produced nothing useful.
                x1 = (acx - aw / 2.0) * w
                y1 = (acy - ah / 2.0) * h
                x2 = (acx + aw / 2.0) * w
                y2 = (acy + ah / 2.0) * h
                chosen = np.array([x1, y1, x2, y2], dtype=np.float32)
                fallback_anchor += 1

            cx, cy, nw, nh = xyxy_to_yolo(chosen, w, h)
            out_label = out_labels / f"{img_path.stem}.txt"
            out_label.write_text(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n", encoding="utf-8")
            done += 1

            if out_vis is not None:
                vis = draw_vis(img, (ax, ay), chosen, cls_id)
                cv2.imwrite(str(out_vis / img_path.name), vis)

            if i % 100 == 0 or i == len(images):
                print(f"[{i}/{len(images)}] labeled={done} fallback={fallback_anchor}")

    print("\nDone.")
    print(f"Labels written: {done}")
    print(f"Fallback-to-anchor count: {fallback_anchor}")
    print(f"Output labels: {out_labels}")
    if out_vis is not None:
        print(f"Output vis: {out_vis}")


if __name__ == "__main__":
    main()
