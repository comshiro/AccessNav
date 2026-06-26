from pathlib import Path
import argparse

import cv2
import numpy as np


def letterbox_top_left(img: np.ndarray, size: int = 640):
    h, w = img.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    return canvas, nh, nw


def parse_yolo_labels(label_path: Path):
    labels = []
    if not label_path.exists():
        return labels
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        cx, cy, w, h = map(float, parts[1:5])
        labels.append((cls, cx, cy, w, h))
    return labels


def remap_to_letterbox(cx, cy, w, h, nh, nw, size=640):
    sx = nw / float(size)
    sy = nh / float(size)
    return cx * sx, cy * sy, w * sx, h * sy


def yolo_to_xyxy(cx, cy, w, h, size=640):
    x1 = int((cx - w / 2.0) * size)
    y1 = int((cy - h / 2.0) * size)
    x2 = int((cx + w / 2.0) * size)
    y2 = int((cy + h / 2.0) * size)
    return x1, y1, x2, y2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="visualisations/label_alignment_check.png")
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()

    image_path = Path(args.image)
    label_path = Path(args.label)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    labels = parse_yolo_labels(label_path)
    canvas, nh, nw = letterbox_top_left(bgr, size=args.size)

    # Draw remapped labels (green) on the transformed image.
    for cls, cx, cy, w, h in labels:
        rcx, rcy, rw, rh = remap_to_letterbox(cx, cy, w, h, nh=nh, nw=nw, size=args.size)
        x1, y1, x2, y2 = yolo_to_xyxy(rcx, rcy, rw, rh, size=args.size)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(canvas, f"c{cls}", (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

    cv2.imwrite(str(out_path), canvas)
    print(f"Saved {out_path}")
    print(f"Image original shape: {bgr.shape[:2]}")
    print(f"Letterbox scaled shape: ({nh}, {nw}) in {args.size}x{args.size}")
    print(f"Labels drawn: {len(labels)}")


if __name__ == "__main__":
    main()
