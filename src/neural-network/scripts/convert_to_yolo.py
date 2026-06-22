#!/usr/bin/env python3
"""
Convert Project Sidewalk / OSM GeoJSON labels to YOLO format.

Takes GeoJSON with point coordinates and creates YOLO format
bbox annotations (centered small boxes around points).

Usage:
    python convert_to_yolo.py --input data/labels.json --output data/labels_yolo/
    python convert_to_yolo.py --input data.json --csv  # Also export CSV
"""

import json
import csv
import argparse
from pathlib import Path
from typing import Dict, List
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class mapping
CLASS_MAP = {
    "sidewalk": 0,
    "obstacle": 1,
    "curb_ramp": 2,
    "surface_defect": 3,
}

# Reverse mapping
CLASS_NAMES = {v: k for k, v in CLASS_MAP.items()}


def point_to_yolo_bbox(lon: float, lat: float, width: float = 0.15, height: float = 0.15) -> str:
    """
    Convert geographic point to YOLO bbox format.
    
    Point labels don't have spatial extent, so we create a small detection box
    roughly centered in the Street View image (640x480).
    
    Args:
        lon: Longitude (unused, for completeness)
        lat: Latitude (unused, for completeness)
        width: Box width as fraction of image (0-1)
        height: Box height as fraction of image (0-1)
    
    Returns:
        YOLO format string: "center_x center_y width height"
    """
    # For point labels, create small box centered in street view
    center_x = 0.5      # Center horizontally
    center_y = 0.4      # Slightly up (typical eye level in street view)
    
    return f"{center_x} {center_y} {width} {height}"


def get_class_id(feature: Dict) -> int:
    """
    Determine class ID from feature properties.
    
    Tries multiple approaches to classify:
    1. Direct 'class' field
    2. 'class_name' field
    3. 'label_type' field (Project Sidewalk)
    4. Tags (OSM)
    """
    props = feature.get('properties', {})
    
    # Try direct class field
    if 'class' in props:
        return int(props['class'])
    
    # Try class name
    if 'class_name' in props:
        class_name = props['class_name'].lower()
        return CLASS_MAP.get(class_name, 0)
    
    # Try label_type (Project Sidewalk)
    if 'label_type' in props:
        label_type = props['label_type'].lower()
        return CLASS_MAP.get(label_type, 0)
    
    # Try to infer from tags (OSM)
    if props.get('ramp') == 'yes':
        return 2  # curb_ramp
    if props.get('surface') in ['paved_rough', 'unpaved', 'cobblestone']:
        return 3  # surface_defect
    if props.get('wheelchair') == 'yes':
        return 0  # sidewalk
    
    # Default: obstacle
    return 1


def convert_geojson_to_yolo(geojson_file: Path, output_dir: Path, export_csv: bool = False) -> int:
    """
    Convert GeoJSON file to YOLO format annotations.
    
    Args:
        geojson_file: Path to input GeoJSON file
        output_dir: Output directory for .txt files
        export_csv: Also export CSV with full metadata
    
    Returns:
        Number of labels converted
    """
    # Load GeoJSON
    with open(geojson_file) as f:
        geojson = json.load(f)
    
    features = geojson.get('features', [])
    logger.info(f"Loaded {len(features)} features from {geojson_file}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Statistics
    class_counts = {i: 0 for i in range(4)}
    csv_rows = []
    
    # Convert each feature
    for idx, feature in enumerate(features):
        try:
            # Get coordinates
            coords = feature.get('geometry', {}).get('coordinates', [])
            if not coords:
                logger.warning(f"Feature {idx} has no coordinates, skipping")
                continue
            
            lon, lat = coords[0], coords[1]
            
            # Get properties
            props = feature.get('properties', {})
            feature_id = props.get('osm_id') or props.get('label_id') or str(idx)
            
            # Get class
            class_id = get_class_id(feature)
            class_counts[class_id] += 1
            
            # Get bbox
            bbox = point_to_yolo_bbox(lon, lat)
            
            # Generate filename
            class_name = CLASS_NAMES.get(class_id, 'unknown')
            filename = f"{class_name}_{feature_id}.txt"
            
            # Save YOLO annotation
            output_file = output_dir / filename
            with open(output_file, 'w') as f:
                f.write(f"{class_id} {bbox}\n")
            
            # Collect CSV data
            csv_rows.append({
                'feature_id': feature_id,
                'class_id': class_id,
                'class_name': class_name,
                'latitude': lat,
                'longitude': lon,
                'confidence': props.get('confidence', 0.0),
                'filename': filename,
                'source': props.get('osm_type', props.get('source', 'unknown')),
                'name': props.get('name', ''),
            })
        
        except Exception as e:
            logger.warning(f"Error processing feature {idx}: {e}")
    
    # Save CSV if requested
    if export_csv and csv_rows:
        csv_file = output_dir.parent / f"{output_dir.name}_metadata.csv"
        with open(csv_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
            writer.writeheader()
            writer.writerows(csv_rows)
        logger.info(f"✓ Exported metadata to {csv_file}")
    
    # Print summary
    logger.info("\n" + "="*60)
    logger.info("YOLO Conversion Summary")
    logger.info("="*60)
    logger.info(f"Total labels created: {len(csv_rows)}")
    logger.info("Class distribution:")
    for class_id in range(4):
        count = class_counts[class_id]
        name = CLASS_NAMES[class_id]
        logger.info(f"  {name:15s} ({class_id}): {count}")
    logger.info(f"Output directory: {output_dir}")
    logger.info("="*60 + "\n")
    
    return len(csv_rows)


def main():
    parser = argparse.ArgumentParser(description="Convert GeoJSON to YOLO format")
    parser.add_argument("--input", required=True, help="Input GeoJSON file")
    parser.add_argument("--output", default="data/labels_yolo", help="Output directory")
    parser.add_argument("--csv", action="store_true", help="Also export CSV metadata")
    
    args = parser.parse_args()
    
    input_file = Path(args.input)
    output_dir = Path(args.output)
    
    # Validate input
    if not input_file.exists():
        logger.error(f"Input file not found: {input_file}")
        return
    
    # Convert
    count = convert_geojson_to_yolo(input_file, output_dir, export_csv=args.csv)
    
    logger.info(f"✓ Successfully converted {count} labels")


if __name__ == "__main__":
    main()
