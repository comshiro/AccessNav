#!/usr/bin/env python3
"""
Download Project Sidewalk datasets from HuggingFace.

Project Sidewalk publishes pre-validated datasets on HuggingFace Hub:
- projectsidewalk/rampnet-dataset (8000+ curb ramp images)
- projectsidewalk/surface-problem-dataset (1000+ surface defects)
- projectsidewalk/sidewalk-tagger-ai-validated (multiple classes)

This script downloads and converts them to YOLO format.

Installation:
    pip install datasets huggingface-hub pillow

Usage:
    python download_hf_datasets.py --source rampnet
    python download_hf_datasets.py --source surface_problem --limit 500
    python download_hf_datasets.py --source all
"""

import os
import sys
from pathlib import Path

# ===== LOAD .env BEFORE importing HuggingFace libraries =====
def _load_local_env() -> None:
    """Load HuggingFace token and cache settings from .env BEFORE HF libraries initialize."""
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"} and value:
                os.environ.setdefault("HF_TOKEN", value)
                os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", value)
            elif key == "HF_DATASETS_CACHE" and value:
                os.environ["HF_DATASETS_CACHE"] = value
            elif key == "HF_HOME" and value:
                os.environ["HF_HOME"] = value
    except OSError:
        pass

_load_local_env()

# ===== NOW import HuggingFace libraries =====
import argparse
import hashlib
import json
import logging
import itertools
from typing import Dict, List

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: datasets library not installed")
    print("Install with: pip install datasets huggingface-hub")
    sys.exit(1)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# HuggingFace datasets
DATASETS = {
    "rampnet": {
        "name": "projectsidewalk/rampnet-dataset",
        "class": 2,  # curb_ramp
        "class_name": "curb_ramp",
        "description": "8000+ curb ramp images with labels",
    },
    "surface_problem": {
        "name": "projectsidewalk/surface-problem-dataset",
        "class": 3,  # surface_defect
        "class_name": "surface_defect",
        "description": "1000+ surface defect images",
    },
    "validated": {
        "name": "projectsidewalk/sidewalk-tagger-ai-validated",
        "class": None,  # Multiple classes
        "class_name": "various",
        "description": "AI-validated accessibility labels",
    },
}

# Class mapping for multi-class datasets
CLASS_MAP = {
    "sidewalk": 0,
    "curb_ramp": 2,
    "surface_defect": 3,
    "surface_problem": 3,  # Same as surface_defect
    "obstacle": 1,
    "ramp": 2,  # Same as curb_ramp
}


def download_dataset(source: str, limit: int = None, streaming: bool = False):
    """
    Download dataset from HuggingFace.
    
    Args:
        source: Dataset source (rampnet, surface_problem, validated)
        limit: Limit number of samples (None = all)
        streaming: Use HuggingFace streaming mode to avoid full local caching
    
    Returns:
        Loaded dataset
    """
    if source not in DATASETS:
        raise ValueError(f"Unknown source: {source}. Choose: {list(DATASETS.keys())}")
    
    ds_info = DATASETS[source]
    ds_name = ds_info["name"]
    
    logger.info(f"Downloading {source} dataset from HuggingFace...")
    logger.info(f"  Dataset: {ds_name}")
    logger.info(f"  Description: {ds_info['description']}")
    
    try:
        dataset = load_dataset(ds_name, split="train", streaming=streaming)
        
        if limit and not streaming:
            dataset = dataset.select(range(min(limit, len(dataset))))

        if streaming:
            logger.info("✓ Streaming mode enabled (no full local cache)")
        else:
            logger.info(f"✓ Downloaded {len(dataset)} samples")

        columns = getattr(dataset, "column_names", None)
        if columns:
            logger.info(f"✓ Columns: {columns}")

        first_sample = None
        try:
            if streaming:
                first_sample = next(iter(dataset))
            else:
                first_sample = dataset[0]
        except Exception:
            first_sample = None

        if first_sample is not None:
            logger.info(f"✓ First sample keys: {list(first_sample.keys())}")
        
        return dataset
    
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.info("Check internet connection and that dataset exists")
        return None


def inspect_dataset(dataset, num_samples: int = 3):
    """Inspect dataset structure."""
    logger.info(f"\nDataset Inspection ({num_samples} samples):")
    logger.info("=" * 60)

    try:
        samples = [dataset[i] for i in range(min(num_samples, len(dataset)))]
    except TypeError:
        samples = list(itertools.islice(iter(dataset), num_samples))

    for i, sample in enumerate(samples):
        logger.info(f"\nSample {i}:")
        for key, value in sample.items():
            if isinstance(value, (str, int, float, bool)):
                logger.info(f"  {key}: {value}")
            elif isinstance(value, dict):
                logger.info(f"  {key}: {type(value).__name__} with keys {list(value.keys())[:3]}")
            elif isinstance(value, (list, tuple)):
                logger.info(f"  {key}: {type(value).__name__} of length {len(value)}")
            else:
                logger.info(f"  {key}: {type(value).__name__}")


def get_class_id(sample: Dict, default_class: int = 0) -> int:
    """Extract class ID from sample."""
    # Try common field names
    for field in ["class", "class_id", "label", "label_id", "category"]:
        if field in sample:
            value = sample[field]
            if isinstance(value, int):
                return value
            if isinstance(value, str):
                return CLASS_MAP.get(value.lower(), default_class)
    
    return default_class


def _build_yolo_lines(sample: Dict, class_id: int) -> List[str]:
    """Build YOLO label lines from RampNet point annotations."""
    points = sample.get("curb_ramp_points_normalized") or []
    if not points:
        return []

    yolo_lines = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x_center = float(point[0])
        y_center = float(point[1])
        box_size = 0.04
        x_center = min(max(x_center, 0.0), 1.0)
        y_center = min(max(y_center, 0.0), 1.0)
        yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_size:.6f} {box_size:.6f}")

    return yolo_lines


def _assign_split(sample_id: str, idx: int, source: str, train_ratio: float = 0.8, val_ratio: float = 0.1) -> str:
    """Assign a stable split using a hash so streaming exports stay balanced."""
    split_seed = f"{source}:{sample_id}:{idx}".encode("utf-8")
    bucket = int(hashlib.sha1(split_seed).hexdigest(), 16) % 10000
    train_cut = int(train_ratio * 10000)
    val_cut = int((train_ratio + val_ratio) * 10000)
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "test"


def convert_dataset_to_yolo(dataset, source: str, output_base: Path):
    """
    Convert HuggingFace dataset to YOLO format.
    
    Args:
        dataset: HuggingFace dataset
        source: Dataset source name
        output_base: Root directory for the dataset export
    """
    ds_info = DATASETS[source]
    class_id = ds_info["class"] or 0  # Use 0 for multi-class datasets
    class_name = ds_info["class_name"]
    
    labels_root = output_base / "labels"
    images_root = output_base / "images"
    splits_root = output_base / "splits"

    for root in [labels_root, images_root, splits_root]:
        root.mkdir(parents=True, exist_ok=True)
    for split_name in ["train", "val", "test"]:
        (labels_root / split_name).mkdir(parents=True, exist_ok=True)
        (images_root / split_name).mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\nConverting to YOLO format...")
    logger.info(f"  Output: {output_base}")
    logger.info(f"  Class: {class_name} ({class_id})")
    
    converted = 0
    metadata_list = []
    split_lists = {"train": [], "val": [], "test": []}
    
    for idx, sample in enumerate(dataset):
        try:
            # Get ID
            sample_id = sample.get("id", f"hf_{source}_{idx}")
            sample_id = str(sample_id)

            split_name = _assign_split(sample_id, idx, source)
            
            # Get class
            actual_class_id = get_class_id(sample, class_id)
            actual_class_name = next(
                (k for k, v in CLASS_MAP.items() if v == actual_class_id),
                class_name
            )
            
            # Save YOLO annotation
            label_file = labels_root / split_name / f"{actual_class_name}_{sample_id}.txt"
            with open(label_file, "w") as f:
                yolo_lines = _build_yolo_lines(sample, actual_class_id)
                if yolo_lines:
                    f.write("\n".join(yolo_lines) + "\n")

            # Save source image when available so streamed downloads are actually usable
            image = sample.get("image")
            if image is not None and hasattr(image, "save"):
                image_file = images_root / split_name / f"{actual_class_name}_{sample_id}.jpg"
                try:
                    if getattr(image, "mode", None) == "RGBA":
                        image = image.convert("RGB")
                    image.save(image_file, format="JPEG", quality=95)
                    split_lists[split_name].append(str(image_file.relative_to(output_base)))
                except Exception as image_error:
                    logger.warning(f"Error saving image for sample {idx}: {image_error}")
            
            # Collect metadata
            metadata_list.append({
                "id": sample_id,
                "class_id": actual_class_id,
                "class_name": actual_class_name,
                "source": source,
                "split": split_name,
                "hf_index": idx,
                "has_image": "image" in sample,
                "has_coordinates": any(k in sample for k in ["lat", "lng", "latitude", "longitude"]),
                "label_file": str(label_file),
            })
            
            converted += 1
            
            if (idx + 1) % 100 == 0:
                logger.info(f"  Converted {idx + 1} samples...")
        
        except Exception as e:
            logger.warning(f"Error converting sample {idx}: {e}")
    
    logger.info(f"✓ Converted {converted} samples to YOLO format")

    for split_name, entries in split_lists.items():
        split_file = splits_root / f"{split_name}.txt"
        with open(split_file, "w", encoding="utf-8") as f:
            f.write("\n".join(entries))
        logger.info(f"✓ Saved {split_name} split list with {len(entries)} images to {split_file}")
    
    return metadata_list


def save_metadata(metadata_list: List[Dict], output_file: Path):
    """Save metadata as JSON."""
    with open(output_file, "w") as f:
        json.dump(metadata_list, f, indent=2)
    logger.info(f"✓ Saved metadata to {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Download Project Sidewalk datasets from HuggingFace")
    parser.add_argument(
        "--source",
        choices=list(DATASETS.keys()) + ["all"],
        default="rampnet",
        help="Dataset to download"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples (None = all)"
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parents[1] / "data" / "project_sidewalk_rampnet"),
        help="Output directory"
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Just inspect the dataset structure, don't convert"
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Stream from HuggingFace instead of fully caching the dataset locally"
    )
    
    args = parser.parse_args()
    
    output_base = Path(args.output)
    output_base.mkdir(parents=True, exist_ok=True)
    
    # Determine sources to download
    sources = [args.source] if args.source != "all" else list(DATASETS.keys())
    
    logger.info(f"Project Sidewalk HuggingFace Dataset Downloader")
    logger.info("=" * 60)
    logger.info(f"Sources: {', '.join(sources)}")
    if args.limit:
        logger.info(f"Limit: {args.limit} samples per dataset")
    logger.info("=" * 60)
    
    # Download and process each source
    all_metadata = []
    
    for source in sources:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {source}")
        logger.info(f"{'='*60}")
        
        # Download
        dataset = download_dataset(source, args.limit, streaming=args.streaming)
        if not dataset:
            logger.error(f"Failed to download {source}")
            continue
        
        # Inspect
        if args.streaming:
            inspect_iter, convert_iter = itertools.tee(dataset)
            inspect_dataset(inspect_iter, num_samples=2)
        else:
            convert_iter = dataset
            inspect_dataset(dataset, num_samples=2)
        
        if args.inspect_only:
            logger.info("Inspect-only mode. Skipping conversion.")
            continue
        
        if args.streaming and args.limit:
            convert_iter = itertools.islice(convert_iter, args.limit)

        # Convert to YOLO
        metadata = convert_dataset_to_yolo(convert_iter, source, output_base)
        all_metadata.extend(metadata)
    
    # Save combined metadata
    if all_metadata and not args.inspect_only:
        metadata_file = output_base / "hf_metadata.json"
        save_metadata(all_metadata, metadata_file)
        
        logger.info(f"\n{'='*60}")
        logger.info("Summary:")
        logger.info(f"  Total samples: {len(all_metadata)}")
        logger.info(f"  Output: {output_base}")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
