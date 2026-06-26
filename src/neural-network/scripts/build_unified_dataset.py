"""
build_unified_dataset.py
========================
Merges all dataset sources into a single unified YOLO-format dataset at:
  src/neural-network/data/unified/

Sources handled:
  1. RampNet full panoramas   -> crop perspective patches around each annotation
  2. RampNet crop model       -> already perspective crops, parse bbox from filename
  3. PS Tagger zips           -> extract crops + convert CSV point to centre-bbox
  4. PS Validator datasets    -> image-folder crops, derive bbox = full-image
    5. Cityscapes               -> build pavement-only labels from gtFine polygons

Class mapping (unified):
    0 = sidewalk / pavement
    1 = obstacle       (PS Tagger Obstacle, Validator obstacle)
  2 = curb_ramp      (RampNet, PS Tagger CurbRamp, Validator curbramp)
    3 = surface_defect (PS Tagger SurfaceProblem, Validator surfaceproblem)

Usage:
  python scripts/build_unified_dataset.py [--dry-run]
"""
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Optional

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("Install Pillow and numpy first:  pip install pillow numpy")
    sys.exit(1)

# ── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT      = Path(__file__).resolve().parents[3]          # e:\AccessNav
NN_ROOT        = Path(__file__).resolve().parents[1]          # src/neural-network
OUT_DIR        = NN_ROOT / "data" / "unified"
ORIG_DIR       = NN_ROOT / "data" / "unified" / "labels_original"

SOURCES = {
    "rampnet_panos":    NN_ROOT / "data" / "sources" / "rampnet_panos",
    "rampnet_crops":    NN_ROOT / "data" / "sources" / "rampnet_crops",
    "ps_tagger_zips":   NN_ROOT / "data" / "sources" / "ps_tagger",
    "validator_curb":   NN_ROOT / "data" / "sources" / "validator_curbramp",
    "validator_obs":    NN_ROOT / "data" / "sources" / "validator_obstacle",
    "validator_surf":   NN_ROOT / "data" / "sources" / "validator_surfaceproblem",
    "cityscapes":       NN_ROOT / "data" / "sources" / "cityscapes",
}

# Tagger zip → unified class id
TAGGER_CLASS = {
    "CurbRamp":       2,
    "Obstacle":       1,
    "SurfaceProblem": 3,
    "Crosswalk":      None,   # skip – not in current schema
}

VALID_IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Pre-compiled regexes for panorama-ID extraction
_TAGGER_RE  = re.compile(r'gsv-([a-z]+)-(\d+)-')          # ps_tagger_*_gsv-{city}-{id}-
_VALIDR_RE  = re.compile(r'validator_\w+_([a-z]+)_(\d+)$') # validator_{type}_{city}_{id}
_RAMPNET_RE = re.compile(r'rampnet_crop_([^_]+)_-_')       # rampnet_crop_{pano_id}_-_

# ── Helpers ────────────────────────────────────────────────────────────────

def _pano_key(stem: str) -> str:
    """Return a panorama-level grouping key so all crops from the same GSV scene
    land in the same split (prevents data leakage between ps_tagger and validator).
    Falls back to the full stem for sources with no shared panorama ID (Cityscapes).
    """
    m = _TAGGER_RE.search(stem)
    if m:
        return f"{m.group(1)}_{m.group(2)}"   # e.g. "amsterdam_1105"
    m = _VALIDR_RE.search(stem)
    if m:
        return f"{m.group(1)}_{m.group(2)}"   # e.g. "amsterdam_1105"
    m = _RAMPNET_RE.search(stem)
    if m:
        return m.group(1)                      # e.g. "008uhbxl"
    return stem                                # Cityscapes etc. — already unique


def _split(stem: str) -> str:
    """Deterministic 80/10/10 split, grouped by panorama ID to prevent data leakage."""
    key = _pano_key(stem)
    h = int(hashlib.sha1(key.encode()).hexdigest(), 16) % 100
    if h < 80:
        return "train"
    elif h < 90:
        return "val"
    return "test"


def _save_image(img: Image.Image, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(dest, "JPEG", quality=92)


def _save_label(lines: list[str], dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n" if lines else "")


def _point_to_yolo_box(nx: float, ny: float, frac: float = 0.10) -> tuple:
    """Convert a single normalised point to a small YOLO box."""
    half = frac / 2
    cx = max(half, min(1 - half, nx))
    cy = max(half, min(1 - half, ny))
    return cx, cy, frac, frac


def _pts_to_yolo_box(pts: list[list[float]], pad: float = 0.02) -> tuple:
    """Convert a list of normalised [x,y] points to a YOLO bounding box."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    w = max(xmax - xmin + pad, 0.04)
    h = max(ymax - ymin + pad, 0.04)
    cx = (xmin + xmax) / 2
    cy = (ymin + ymax) / 2
    cx = max(w/2, min(1-w/2, cx))
    cy = max(h/2, min(1-h/2, cy))
    return cx, cy, w, h


def _crop_panorama(img: Image.Image, pts: list[list[float]],
                   out_size: int = 480, pad_frac: float = 0.15) -> tuple:
    """
    Crop a perspective patch from an equirectangular panorama centred on
    the mean of the annotation points.  Returns (cropped_image, new_cx, new_cy, new_w, new_h)
    all normalised to the crop dimensions, or None if crop is degenerate.
    """
    W, H = img.size
    xs = [p[0] * W for p in pts]
    ys = [p[1] * H for p in pts]
    cx_px = sum(xs) / len(xs)
    cy_px = sum(ys) / len(ys)

    span_x = max(abs(x - cx_px) for x in xs) * 2 if len(xs) > 1 else 0
    span_y = max(abs(y - cy_px) for y in ys) * 2 if len(ys) > 1 else 0
    half = max(span_x, span_y, 40) * (1 + pad_frac)

    x1 = max(0, int(cx_px - half))
    y1 = max(0, int(cy_px - half))
    x2 = min(W, int(cx_px + half))
    y2 = min(H, int(cy_px + half))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None

    crop = img.crop((x1, y1, x2, y2)).resize((out_size, out_size), Image.LANCZOS)
    cw = x2 - x1
    ch = y2 - y1

    # Recompute points in crop space (normalised)
    new_pts = [((p[0]*W - x1)/cw, (p[1]*H - y1)/ch) for p in pts]
    ncx, ncy, nw, nh = _pts_to_yolo_box(new_pts)
    return crop, ncx, ncy, nw, nh


def _unique_stem(prefix: str, stem: str) -> str:
    return f"{prefix}_{stem}"


# ── Writers ────────────────────────────────────────────────────────────────

class DatasetWriter:
    def __init__(self, dry_run: bool = False):
        self.dry_run = dry_run
        self.counts = {}
        self.split_lists: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    def write(self, img, label_lines: list[str], stem: str, source_tag: str):
        split = _split(stem)
        img_path = OUT_DIR / "images" / split / f"{stem}.jpg"
        lbl_path = OUT_DIR / "labels" / split / f"{stem}.txt"
        if not self.dry_run and img is not None:
            _save_image(img, img_path)
            _save_label(label_lines, lbl_path)
        self.split_lists[split].append(str(img_path))
        self.counts[source_tag] = self.counts.get(source_tag, 0) + 1

    def write_splits(self):
        for split, paths in self.split_lists.items():
            p = OUT_DIR / "splits" / f"{split}.txt"
            if not self.dry_run:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(paths) + "\n")

    def summary(self):
        total = sum(self.counts.values())
        print(f"\n{'='*50}")
        print(f"{'DRY RUN — ' if self.dry_run else ''}Unified dataset summary")
        print(f"{'='*50}")
        for src, n in sorted(self.counts.items()):
            print(f"  {src:<35} {n:>6}")
        print(f"  {'TOTAL':<35} {total:>6}")
        for split, paths in self.split_lists.items():
            print(f"  {split}: {len(paths)}")


# ── Source processors ──────────────────────────────────────────────────────

def process_rampnet_panos(writer: DatasetWriter):
    """Crop perspective patches from full equirectangular RampNet panoramas."""
    src = SOURCES["rampnet_panos"]
    if not src.exists():
        print(f"  [SKIP] {src} not found")
        return
    for split in ("train", "val", "test"):
        img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            continue
        # Backup original labels
        orig_bak = ORIG_DIR / "rampnet_panos" / split
        orig_bak.mkdir(parents=True, exist_ok=True)

        for img_p in img_dir.iterdir():
            if img_p.suffix.lower() not in VALID_IMG:
                continue
            lbl_p = lbl_dir / (img_p.stem + ".txt")
            if not lbl_p.exists():
                continue

            # Back up original
            if not writer.dry_run:
                shutil.copy2(lbl_p, orig_bak / lbl_p.name)

            # Parse existing YOLO lines → extract points per instance
            instances = []
            for line in lbl_p.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                # Reconstruct approximate centre point
                instances.append((cls, [[cx, cy]]))

            if not instances:
                continue

            try:
                img = Image.open(img_p)
            except Exception:
                continue

            # Group all curb_ramp points together for one crop
            all_pts = [pt for _, pts in instances for pt in pts]
            result = _crop_panorama(img, all_pts)
            if result is None:
                continue
            crop, ncx, ncy, nw, nh = result
            label_lines = [f"{instances[0][0]} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}"]
            writer.write(crop, label_lines, f"rampnet_pano_{img_p.stem}", "rampnet_panos")


def process_rampnet_crops(writer: DatasetWriter):
    """Parse pixel coords from filename, extract 640x640 square patch, recompute YOLO bbox.

    RampNet crops are 682x2048 vertical strips from GSV panoramas. The filename
    encodes the annotation pixel coordinates: {id}_-_{x1}_{y1}_-_{x2}_{y2}.jpg
    We extract a CROP_SIZExCROP_SIZE square centred on those coords so the model
    sees a perspective-like patch rather than a tall distorted strip.
    """
    src = SOURCES["rampnet_crops"]
    if not src.exists():
        print(f"  [SKIP] {src} not found")
        return
    orig_bak = ORIG_DIR / "rampnet_crops"
    orig_bak.mkdir(parents=True, exist_ok=True)

    CROP_SIZE = 640

    for split_dir in (src / "train", src / "val", src / "test"):
        if not split_dir.exists():
            continue
        for img_p in split_dir.iterdir():
            if img_p.suffix.lower() not in VALID_IMG:
                continue

            # Parse pixel annotation points from filename
            parts = img_p.stem.split("_-_")
            pts_px: list = []
            for pt in parts[1:]:
                nums = pt.split("_")
                if len(nums) >= 2:
                    try:
                        pts_px.append([int(nums[0]), int(nums[1])])
                    except ValueError:
                        pass

            try:
                img = Image.open(img_p)
                W, H = img.size  # expected: 682x2048
            except Exception:
                continue

            if writer.dry_run:
                # Skip heavy crop operation — estimate label from filename only
                label_lines = [f"2 0.5 0.5 0.5 0.5"]
                writer.write(None, label_lines, f"rampnet_crop_{img_p.stem}", "rampnet_crops")
                continue
                # Centre the crop on the annotation centroid
                cx_px = sum(p[0] for p in pts_px) / len(pts_px)
                cy_px = sum(p[1] for p in pts_px) / len(pts_px)
                half = CROP_SIZE // 2
                x1 = int(cx_px - half)
                y1 = int(cy_px - half)
                # Clamp so patch stays within image bounds
                x1 = max(0, min(x1, W - CROP_SIZE))
                y1 = max(0, min(y1, H - CROP_SIZE))
                x2 = x1 + CROP_SIZE
                y2 = y1 + CROP_SIZE
                crop = img.crop((x1, y1, x2, y2))
                # Recompute annotation coords relative to crop, normalised
                norm_pts = [((p[0] - x1) / CROP_SIZE, (p[1] - y1) / CROP_SIZE)
                            for p in pts_px]
                ncx, ncy, nw, nh = _pts_to_yolo_box(norm_pts, pad=0.08)
                label_lines = [f"2 {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}"]
            else:
                # Fallback: resize full strip to square
                crop = img.resize((CROP_SIZE, CROP_SIZE), Image.LANCZOS)
                label_lines = [f"2 0.5 0.5 1.0 1.0"]

            if not writer.dry_run:
                (orig_bak / f"{img_p.stem}.txt").write_text("\n".join(label_lines) + "\n")

            writer.write(crop, label_lines, f"rampnet_crop_{img_p.stem}", "rampnet_crops")


def process_ps_tagger_zips(writer: DatasetWriter):
    """Extract PS Tagger zips: crops + CSV → YOLO bbox using (normalized_x, normalized_y)."""
    zip_dir = SOURCES["ps_tagger_zips"]
    if not zip_dir.exists():
        print(f"  [SKIP] {zip_dir} not found")
        return

    for zip_path in sorted(zip_dir.glob("*.zip")):
        class_name = zip_path.stem   # CurbRamp, Obstacle, SurfaceProblem, Crosswalk
        cls_id = TAGGER_CLASS.get(class_name)
        if cls_id is None:
            print(f"  [SKIP] {class_name} (not in class schema)")
            continue

        print(f"  Processing {zip_path.name} → class {cls_id} …")
        orig_bak = ORIG_DIR / "ps_tagger" / class_name
        orig_bak.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            # Read both CSV files into one lookup: filename → (nx, ny)
            csv_lookup: dict[str, tuple[float, float]] = {}
            for csv_name in (f"{class_name}/csv/train.csv", f"{class_name}/csv/test.csv"):
                try:
                    with zf.open(csv_name) as cf:
                        reader = csv.DictReader(line.decode() for line in cf)
                        for row in reader:
                            fname = row["filename"]
                            nx = float(row["normalized_x"])
                            ny = float(row["normalized_y"])
                            csv_lookup[fname] = (nx, ny)
                except KeyError:
                    pass

            # Back up CSV
            if not writer.dry_run:
                for csv_name in (f"{class_name}/csv/train.csv", f"{class_name}/csv/test.csv"):
                    try:
                        data = zf.read(csv_name)
                        (orig_bak / Path(csv_name).name).write_bytes(data)
                    except KeyError:
                        pass

            # Process images
            crop_prefix = f"{class_name}/crops/"
            for entry in zf.infolist():
                if not entry.filename.startswith(crop_prefix):
                    continue
                if entry.is_dir():
                    continue
                fname = Path(entry.filename).name
                if Path(fname).suffix.lower() not in VALID_IMG:
                    continue

                if writer.dry_run:
                    # Skip full image load in dry-run — just count
                    if fname in csv_lookup:
                        nx, ny = csv_lookup[fname]
                        cx, cy, w, h = _point_to_yolo_box(nx, ny, frac=0.12)
                    else:
                        cx, cy, w, h = 0.5, 0.5, 0.5, 0.5
                    label_lines = [f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"]
                    stem = f"ps_tagger_{class_name}_{Path(fname).stem}"
                    writer.write(None, label_lines, stem, f"ps_tagger_{class_name.lower()}")
                    continue

                try:
                    with zf.open(entry) as f:
                        img = Image.open(f)
                        img.load()
                except Exception:
                    continue

                if fname in csv_lookup:
                    nx, ny = csv_lookup[fname]
                    cx, cy, w, h = _point_to_yolo_box(nx, ny, frac=0.12)
                else:
                    # No CSV entry — centre box
                    cx, cy, w, h = 0.5, 0.5, 0.5, 0.5

                label_lines = [f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"]
                stem = f"ps_tagger_{class_name}_{Path(fname).stem}"
                writer.write(img, label_lines, stem, f"ps_tagger_{class_name.lower()}")


def process_validator(writer: DatasetWriter, source_key: str, cls_id: int, tag: str):
    """Validator datasets: correct/ crops get full-image bbox; incorrect/ are background negatives.

    Dataset structure: {split}/{correct|incorrect}/*.webp
    - correct/  = confirmed true-positives  → label with cls_id 0.5 0.5 1.0 1.0
    - incorrect/ = false-positives / negatives → empty label (background examples)
    """
    src = SOURCES[source_key]
    if not src.exists():
        print(f"  [SKIP] {src} not found")
        return
    orig_bak = ORIG_DIR / tag
    orig_bak.mkdir(parents=True, exist_ok=True)

    seen = set()
    for img_p in src.rglob("*"):
        if img_p.suffix.lower() not in VALID_IMG:
            continue
        if ".cache" in str(img_p):
            continue
        if img_p in seen:
            continue
        seen.add(img_p)

        # Determine if this is a true-positive or a negative example
        is_correct = "correct" in img_p.parts and "incorrect" not in img_p.parts
        label_lines = [f"{cls_id} 0.5 0.5 1.0 1.0"] if is_correct else []

        if writer.dry_run:
            writer.write(None, label_lines, f"{tag}_{img_p.stem}", tag)
            continue

        try:
            img = Image.open(img_p)
        except Exception:
            continue

        stem = f"{tag}_{img_p.stem}"
        content = label_lines[0] + "\n" if label_lines else ""
        (orig_bak / f"{img_p.stem}.txt").write_text(content)
        writer.write(img, label_lines, stem, tag)


def process_cityscapes(writer: DatasetWriter):
    """Build pavement-only Cityscapes labels from official gtFine polygons.

    Output schema for Cityscapes in this project:
      - Keep only polygons with label "sidewalk"
      - Map all kept boxes to unified class 0 (pavement)
    """
    gt_root = REPO_ROOT / "gtFine_trainvaltest" / "gtFine"
    left_root = REPO_ROOT / "leftImg8bit_trainvaltest" / "leftImg8bit"
    legacy_root = SOURCES["cityscapes"] / "images"
    orig_bak = ORIG_DIR / "cityscapes"
    orig_bak.mkdir(parents=True, exist_ok=True)

    if not gt_root.exists():
        print(f"  [SKIP] {gt_root} not found")
        return

    for split in ("train", "val"):
        split_dir = gt_root / split
        if not split_dir.exists():
            continue

        for city_dir in split_dir.iterdir():
            if not city_dir.is_dir():
                continue

            for poly_json in city_dir.glob("*_gtFine_polygons.json"):
                try:
                    data = json.loads(poly_json.read_text(encoding="utf-8"))
                except Exception:
                    continue

                img_w = float(data.get("imgWidth", 0))
                img_h = float(data.get("imgHeight", 0))
                if img_w <= 0 or img_h <= 0:
                    continue

                label_lines: list[str] = []
                for obj in data.get("objects", []):
                    if obj.get("label") != "sidewalk":
                        continue
                    pts = obj.get("polygon", [])
                    if len(pts) < 3:
                        continue

                    norm_pts = []
                    for p in pts:
                        if len(p) != 2:
                            continue
                        x = max(0.0, min(1.0, float(p[0]) / img_w))
                        y = max(0.0, min(1.0, float(p[1]) / img_h))
                        norm_pts.append([x, y])

                    if len(norm_pts) < 3:
                        continue

                    cx, cy, w, h = _pts_to_yolo_box(norm_pts, pad=0.0)
                    if w <= 0.0 or h <= 0.0:
                        continue
                    label_lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

                if not label_lines:
                    continue

                stem_base = poly_json.stem.replace("_gtFine_polygons", "")
                img_name = f"{stem_base}_leftImg8bit.png"
                img_raw = left_root / split / city_dir.name / img_name
                img_legacy = legacy_root / split / img_name
                img_p = img_raw if img_raw.exists() else img_legacy
                if not img_p.exists():
                    continue

                if writer.dry_run:
                    writer.write(None, label_lines, f"cityscapes_{stem_base}_leftImg8bit", "cityscapes")
                    continue

                try:
                    img = Image.open(img_p)
                except Exception:
                    continue

                backup_name = f"{city_dir.name}_{stem_base}.json"
                shutil.copy2(poly_json, orig_bak / backup_name)
                writer.write(img, label_lines, f"cityscapes_{stem_base}_leftImg8bit", "cityscapes")


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="Count what would be produced without writing files")
    ap.add_argument("--skip-rampnet-panos", action="store_true",
                    help="Skip the slow full-panorama crop step")
    ap.add_argument("--skip-validator", action="store_true",
                    help="Skip validator datasets (curbramp, obstacle, surfaceproblem)")
    args = ap.parse_args()

    if not args.dry_run:
        for split in ("train", "val", "test"):
            (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
            (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        ORIG_DIR.mkdir(parents=True, exist_ok=True)

    writer = DatasetWriter(dry_run=args.dry_run)

    print("Processing Cityscapes …")
    process_cityscapes(writer)

    print("Processing RampNet crops (manual labels) …")
    process_rampnet_crops(writer)

    print("Processing PS Tagger zips …")
    process_ps_tagger_zips(writer)

    if not args.skip_validator:
        print("Processing PS Validator – curb ramp …")
        process_validator(writer, "validator_curb", cls_id=2, tag="validator_curbramp")

        print("Processing PS Validator – obstacle …")
        process_validator(writer, "validator_obs", cls_id=1, tag="validator_obstacle")

        print("Processing PS Validator – surface problem …")
        process_validator(writer, "validator_surf", cls_id=3, tag="validator_surfaceproblem")
    else:
        print("[SKIP] PS Validator datasets (--skip-validator)")

    if not args.skip_rampnet_panos:
        print("Processing RampNet full panoramas (cropping patches) …")
        process_rampnet_panos(writer)
    else:
        print("[SKIP] RampNet full panoramas (--skip-rampnet-panos)")

    writer.write_splits()
    writer.summary()

    # Update config YAML
    if not args.dry_run:
        yaml_path = NN_ROOT / "config" / "yolov8_sidewalk.yaml"
        txt = yaml_path.read_text()
        txt = re.sub(r"train:.*", f"train: data/unified/splits/train.txt", txt)
        txt = re.sub(r"val:.*",   f"val:   data/unified/splits/val.txt",   txt)
        txt = re.sub(r"test:.*",  f"test:  data/unified/splits/test.txt",  txt)
        yaml_path.write_text(txt)
        print(f"\nUpdated {yaml_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
