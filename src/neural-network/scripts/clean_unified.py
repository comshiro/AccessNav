"""
clean_unified.py
================
Removes validator_* entries from the unified dataset splits and deletes
the corresponding image and label files.

Usage:
  python scripts/clean_unified.py [--dry-run]
"""
import argparse
from pathlib import Path

NN_ROOT = Path(__file__).resolve().parents[1]
UNIFIED = NN_ROOT / "data" / "unified"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for split in ("train", "val", "test"):
        txt = UNIFIED / "splits" / f"{split}.txt"
        lines = [l.strip() for l in txt.read_text().splitlines() if l.strip()]
        before = len(lines)

        kept = []
        removed = []
        for l in lines:
            stem = Path(l).stem
            if stem.startswith("validator_"):
                removed.append(l)
            else:
                kept.append(l)

        print(f"{split}: {before} → {len(kept)} (removing {len(removed)} validator entries)")

        deleted_imgs = 0
        deleted_lbls = 0
        for entry in removed:
            stem = Path(entry).stem
            img = UNIFIED / "images" / split / (stem + ".jpg")
            lbl = UNIFIED / "labels" / split / (stem + ".txt")
            if img.exists():
                if not args.dry_run:
                    img.unlink()
                deleted_imgs += 1
            if lbl.exists():
                if not args.dry_run:
                    lbl.unlink()
                deleted_lbls += 1

        print(f"  deleted {deleted_imgs} images, {deleted_lbls} labels"
              + (" (dry run)" if args.dry_run else ""))

        if not args.dry_run:
            txt.write_text("\n".join(kept) + "\n")

    print("\nDone.")


if __name__ == "__main__":
    main()
