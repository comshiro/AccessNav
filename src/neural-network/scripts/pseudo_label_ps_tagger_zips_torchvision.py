#!/usr/bin/env python3
"""
Pseudo-label PS Tagger zip datasets directly (no extraction) using TorchVision COCO model.

This script reads images from zip entries under */crops/*, reads anchor points from
*/csv/train.csv and */csv/test.csv, predicts boxes with a generic pretrained detector,
then writes YOLO labels in your class schema.

Class mapping (project schema):
  CurbRamp -> 2
  Obstacle -> 1
  SurfaceProblem -> 3
  Crosswalk is skipped by default (not in schema)

Usage:
  python scripts/pseudo_label_ps_tagger_zips_torchvision.py \
    --zip-dir data/sources/ps_tagger \
    --output-labels data/pseudo_labels/ps_tagger_tv_all \
    --output-vis data/pseudo_labels/ps_tagger_tv_all_vis \
    --score-thresh 0.35 --min-box-size 12 --device cuda:0
"""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision
from torchvision.transforms.functional import to_tensor

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TAGGER_CLASS = {
    "CurbRamp": 2,
    "Obstacle": 1,
    "SurfaceProblem": 3,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Pseudo-label PS Tagger zips with TorchVision (no extraction)")
    ap.add_argument("--zip-dir", default="data/sources/ps_tagger", help="Folder containing PS Tagger zip files")
    ap.add_argument("--output-labels", required=True, help="Output folder for YOLO .txt labels")
    ap.add_argument("--output-vis", default="", help="Optional output folder for visualizations")
    ap.add_argument("--score-thresh", type=float, default=0.35, help="Detector score threshold")
    ap.add_argument("--min-box-size", type=float, default=12.0, help="Minimum box size in pixels")
    ap.add_argument("--fallback-frac", type=float, default=0.12, help="Fallback square size as image fraction")
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    return ap.parse_args()


def read_csv_lookup(zf: zipfile.ZipFile, class_name: str) -> Dict[str, Tuple[float, float]]:
    lookup: Dict[str, Tuple[float, float]] = {}
    for csv_name in (f"{class_name}/csv/train.csv", f"{class_name}/csv/test.csv"):
        try:
            with zf.open(csv_name) as f:
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
                for row in reader:
                    try:
                        lookup[row["filename"]] = (float(row["normalized_x"]), float(row["normalized_y"]))
                    except Exception:
                        continue
        except KeyError:
            continue
    return lookup


def choose_box(boxes: np.ndarray, scores: np.ndarray, anchor_xy: Tuple[float, float]) -> Optional[np.ndarray]:
    if boxes.size == 0:
        return None

    ax, ay = anchor_xy
    contains = (boxes[:, 0] <= ax) & (boxes[:, 1] <= ay) & (boxes[:, 2] >= ax) & (boxes[:, 3] >= ay)
    if contains.any():
        idxs = np.where(contains)[0]
        return boxes[idxs[np.argmax(scores[idxs])]]

    centers = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0], axis=1)
    d2 = (centers[:, 0] - ax) ** 2 + (centers[:, 1] - ay) ** 2
    return boxes[int(np.argmin(d2))]


def xyxy_to_yolo(box: np.ndarray, w: int, h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box.tolist()
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return cx / max(1.0, w), cy / max(1.0, h), bw / max(1.0, w), bh / max(1.0, h)


def fallback_box(nx: float, ny: float, w: int, h: int, frac: float) -> np.ndarray:
    bw = frac * w
    bh = frac * h
    cx = nx * w
    cy = ny * h
    x1 = max(0.0, cx - bw / 2.0)
    y1 = max(0.0, cy - bh / 2.0)
    x2 = min(float(w), cx + bw / 2.0)
    y2 = min(float(h), cy + bh / 2.0)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def draw_vis(img: np.ndarray, cls_id: int, anchor_xy: Tuple[int, int], box: np.ndarray) -> np.ndarray:
    out = img.copy()
    ax, ay = anchor_xy
    cv2.circle(out, (ax, ay), 4, (0, 255, 255), -1)
    x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
    cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.putText(out, f"cls={cls_id}", (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1, cv2.LINE_AA)
    return out


def main() -> None:
    args = parse_args()

    zip_dir = Path(args.zip_dir)
    out_labels = Path(args.output_labels)
    out_vis = Path(args.output_vis) if args.output_vis else None

    if not zip_dir.exists():
        raise FileNotFoundError(f"Zip dir not found: {zip_dir}")

    out_labels.mkdir(parents=True, exist_ok=True)
    if out_vis is not None:
        out_vis.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()

    total_images = 0
    total_written = 0
    total_fallback = 0

    print(f"Using device: {device}")

    with torch.no_grad():
        for zip_path in sorted(zip_dir.glob("*.zip")):
            class_name = zip_path.stem
            cls_id = TAGGER_CLASS.get(class_name)
            if cls_id is None:
                print(f"[SKIP] {zip_path.name} (not in schema)")
                continue

            print(f"Processing {zip_path.name} -> class {cls_id}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                lookup = read_csv_lookup(zf, class_name)
                prefix = f"{class_name}/crops/"

                entries = [
                    e for e in zf.infolist()
                    if (not e.is_dir()) and e.filename.startswith(prefix) and Path(e.filename).suffix.lower() in VALID_EXTS
                ]

                for idx, entry in enumerate(entries, start=1):
                    total_images += 1
                    fname = Path(entry.filename).name
                    stem = f"ps_tagger_{class_name}_{Path(fname).stem}"

                    try:
                        raw = zf.read(entry)
                    except Exception:
                        continue
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        continue

                    h, w = img.shape[:2]
                    nx, ny = lookup.get(fname, (0.5, 0.5))
                    ax = float(nx) * w
                    ay = float(ny) * h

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
                        chosen = fallback_box(float(nx), float(ny), w, h, args.fallback_frac)
                        total_fallback += 1

                    cx, cy, nw, nh = xyxy_to_yolo(chosen, w, h)
                    (out_labels / f"{stem}.txt").write_text(
                        f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n",
                        encoding="utf-8",
                    )
                    total_written += 1

                    if out_vis is not None:
                        vis = draw_vis(img, cls_id, (int(round(ax)), int(round(ay))), chosen)
                        cv2.imwrite(str(out_vis / f"{stem}.jpg"), vis)

                    if total_images % 200 == 0:
                        print(f"[{total_images}] written={total_written} fallback={total_fallback}")

    print("\nDone.")
    print(f"Images seen: {total_images}")
    print(f"Labels written: {total_written}")
    print(f"Fallback used: {total_fallback}")
    print(f"Output labels: {out_labels}")
    if out_vis is not None:
        print(f"Output vis: {out_vis}")


if __name__ == "__main__":
    main()
