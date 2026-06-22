#!/usr/bin/env python3
"""
Download accessibility labels and Street View images from Project Sidewalk API.

Usage:
    python download_project_sidewalk.py --area downtown --limit 200
    python download_project_sidewalk.py --area university --limit 500 --types curb_ramp surface_defect
    python download_project_sidewalk.py --grid --radius 15 --cell-size 2000

Author: AccessNav Team
"""

import requests
import json
import os
import argparse
import time
import math
import random
from pathlib import Path
from typing import List, Dict, Tuple
from PIL import Image
from io import BytesIO
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
API_BASE = "https://sidewalk-sea.cs.washington.edu/api"
DATA_BASE = Path(__file__).parent.parent.parent.parent / "data" / "project_sidewalk"
RETRY_ATTEMPTS = 3
RETRY_DELAY = 5
REQUEST_DELAY = (0.5, 1.5)  # Random delay between requests (seconds)

# Class mapping from Project Sidewalk types to our 4 classes
TYPE_MAPPING = {
    "curb_ramp": 2,           # class 2: curb_ramp
    "surface_defect": 3,      # class 3: surface_defect
    "obstacle": 1,            # class 1: obstacle
    "sidewalk": 0,            # class 0: sidewalk
}

# Seattle neighborhoods
AREAS = {
    "downtown": {"lat": 47.6062, "lng": -122.3321, "radius": 3000},
    "university": {"lat": 47.6554, "lng": -122.3035, "radius": 3000},
    "capitol_hill": {"lat": 47.6205, "lng": -122.3212, "radius": 3000},
    "ballard": {"lat": 47.6687, "lng": -122.3849, "radius": 3000},
    "pike_place": {"lat": 47.6076, "lng": -122.3331, "radius": 2000},
}


def ensure_directories():
    """Create necessary data directories."""
    dirs = [
        DATA_BASE / "raw",
        DATA_BASE / "images",
        DATA_BASE / "labels",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured directory: {d}")


def create_grid(center_lat: float, center_lng: float, radius_km: float, 
                cell_size_m: int = 1000) -> List[Tuple[float, float]]:
    """
    Create grid of query points covering circular area.
    
    Args:
        center_lat: Center latitude
        center_lng: Center longitude
        radius_km: Radius in kilometers
        cell_size_m: Grid cell size in meters
    
    Returns:
        List of (lat, lng) tuples
    """
    # Rough conversion (valid for Seattle latitude ~47.6°)
    lat_per_meter = 1 / 111000
    lng_per_meter = 1 / (111000 * math.cos(math.radians(center_lat)))
    
    points = []
    half_width = (radius_km * 1000) / 2
    
    lat = center_lat - (half_width * lat_per_meter)
    while lat < center_lat + (half_width * lat_per_meter):
        lng = center_lng - (half_width * lng_per_meter)
        while lng < center_lng + (half_width * lng_per_meter):
            points.append((lat, lng))
            lng += cell_size_m * lng_per_meter
        lat += cell_size_m * lat_per_meter
    
    logger.info(f"Created grid with {len(points)} cells covering {radius_km}km radius")
    return points


def point_to_yolo_bbox(lon: float, lat: float, street_view_width: int = 640, 
                       street_view_height: int = 480) -> str:
    """
    Convert geographic point to YOLO bbox format.
    
    For point labels (which don't have spatial extent), we create a small
    bbox roughly centered in the Street View image.
    
    Args:
        lon: Longitude
        lat: Latitude
        street_view_width: Street View image width
        street_view_height: Street View image height
    
    Returns:
        YOLO format string: "center_x center_y width height" (normalized 0-1)
    """
    # Point labels are imprecise, create small detection box
    center_x = 0.5      # Center of image horizontally
    center_y = 0.4      # Slightly up from center (typical eye level)
    width = 0.15        # Small box (15% of image width)
    height = 0.15       # Small box (15% of image height)
    
    return f"{center_x} {center_y} {width} {height}"


def query_labels(lat: float, lng: float, radius: int = 1000, limit: int = 100,
                 label_types: List[str] = None, confidence_threshold: float = 0.8) -> Dict:
    """
    Query labels from Project Sidewalk API.
    
    Args:
        lat: Latitude
        lng: Longitude
        radius: Search radius in meters
        limit: Maximum results
        label_types: Filter by label types (e.g., ["curb_ramp", "surface_defect"])
        confidence_threshold: Minimum confidence score (0-1)
    
    Returns:
        GeoJSON FeatureCollection
    """
    params = {
        "lat": lat,
        "lng": lng,
        "radius": radius,
        "limit": limit,
    }
    
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = requests.get(f"{API_BASE}/v1/labels", params=params, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            
            # Filter by label type if specified
            if label_types:
                data['features'] = [
                    f for f in data['features'] 
                    if f['properties']['label_type'] in label_types
                ]
            
            # Filter by confidence
            data['features'] = [
                f for f in data['features']
                if f['properties'].get('confidence', 1.0) >= confidence_threshold
            ]
            
            logger.info(f"Query ({lat:.4f}, {lng:.4f}): {len(data['features'])} labels")
            return data
            
        except requests.exceptions.RequestException as e:
            if attempt < RETRY_ATTEMPTS - 1:
                logger.warning(f"Request failed (attempt {attempt + 1}/{RETRY_ATTEMPTS}): {e}")
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"Query failed after {RETRY_ATTEMPTS} attempts: {e}")
                return {"type": "FeatureCollection", "features": []}
        
        # Random delay between requests
        time.sleep(random.uniform(*REQUEST_DELAY))


def download_street_view(lat: float, lng: float, heading: int = 0, 
                        pitch: int = 0, width: int = 640, height: int = 480) -> bytes:
    """
    Download Street View image for coordinates.
    
    Args:
        lat: Latitude
        lng: Longitude
        heading: Camera direction (0-360 degrees)
        pitch: Camera angle (-90 to 90)
        width: Image width in pixels
        height: Image height in pixels
    
    Returns:
        Image bytes (JPEG)
    """
    params = {
        "lat": lat,
        "lng": lng,
        "heading": heading,
        "pitch": pitch,
        "width": width,
        "height": height,
    }
    
    for attempt in range(RETRY_ATTEMPTS):
        try:
            response = requests.get(f"{API_BASE}/v1/street_view", params=params, timeout=15)
            response.raise_for_status()
            return response.content
        except requests.exceptions.RequestException as e:
            if attempt < RETRY_ATTEMPTS - 1:
                logger.warning(f"Street View download failed (attempt {attempt + 1}): {e}")
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"Street View download failed after {RETRY_ATTEMPTS} attempts")
                return None
        
        time.sleep(random.uniform(*REQUEST_DELAY))


def save_label_data(features: List[Dict]) -> Tuple[int, int]:
    """
    Save label data as YOLO annotations and metadata.
    
    Args:
        features: GeoJSON features
    
    Returns:
        Tuple of (images_saved, labels_saved)
    """
    images_saved = 0
    labels_saved = 0
    metadata = []
    
    for feature in features:
        try:
            props = feature['properties']
            coords = feature['geometry']['coordinates']
            lng, lat = coords[0], coords[1]
            
            label_id = props.get('label_id', '').replace('/', '_')
            label_type = props.get('label_type', 'unknown')
            
            # Map to our class
            class_id = TYPE_MAPPING.get(label_type, 0)
            
            if not label_id:
                logger.warning("Skipping label without ID")
                continue
            
            filename_base = f"{label_type}_{label_id}"
            
            # Download Street View image
            image_data = download_street_view(lat, lng)
            if image_data:
                image_path = DATA_BASE / "images" / f"{filename_base}.jpg"
                try:
                    img = Image.open(BytesIO(image_data))
                    img.save(image_path)
                    images_saved += 1
                except Exception as e:
                    logger.error(f"Failed to save image {filename_base}: {e}")
            else:
                logger.warning(f"Failed to download Street View for {filename_base}")
            
            # Save YOLO label
            bbox = point_to_yolo_bbox(lng, lat)
            label_path = DATA_BASE / "labels" / f"{filename_base}.txt"
            with open(label_path, 'w') as f:
                f.write(f"{class_id} {bbox}\n")
            labels_saved += 1
            
            # Record metadata
            metadata.append({
                "label_id": label_id,
                "label_type": label_type,
                "class_id": class_id,
                "latitude": lat,
                "longitude": lng,
                "confidence": props.get('confidence', 0.0),
                "severity": props.get('severity', None),
                "filename": filename_base,
            })
            
        except Exception as e:
            logger.error(f"Error processing label: {e}")
    
    return images_saved, labels_saved, metadata


def main():
    parser = argparse.ArgumentParser(description="Download Project Sidewalk data")
    parser.add_argument("--area", choices=list(AREAS.keys()), 
                       help="Named area to download from")
    parser.add_argument("--lat", type=float, help="Center latitude")
    parser.add_argument("--lng", type=float, help="Center longitude")
    parser.add_argument("--radius", type=int, default=3000, help="Search radius in meters")
    parser.add_argument("--limit", type=int, default=200, help="Labels to download")
    parser.add_argument("--types", nargs="+", default=["curb_ramp", "surface_defect", "obstacle"],
                       help="Label types to download")
    parser.add_argument("--grid", action="store_true", help="Use grid search instead of single point")
    parser.add_argument("--grid-radius", type=float, default=15, help="Grid radius in km")
    parser.add_argument("--grid-cell-size", type=int, default=2000, help="Grid cell size in meters")
    parser.add_argument("--confidence", type=float, default=0.8, help="Minimum confidence (0-1)")
    
    args = parser.parse_args()
    
    ensure_directories()
    
    all_labels = []
    total_images = 0
    total_labels = 0
    
    # Determine query points
    if args.grid:
        center_lat = args.lat or 47.6062
        center_lng = args.lng or -122.3321
        points = create_grid(center_lat, center_lng, args.grid_radius, args.grid_cell_size)
    elif args.area:
        area_config = AREAS[args.area]
        points = [(area_config['lat'], area_config['lng'])]
        args.radius = area_config['radius']
    elif args.lat and args.lng:
        points = [(args.lat, args.lng)]
    else:
        logger.error("Specify --area, --grid, or --lat/--lng")
        return
    
    logger.info(f"Starting download with {len(points)} query point(s)")
    logger.info(f"Label types: {args.types}")
    
    # Query each point
    for idx, (lat, lng) in enumerate(points):
        logger.info(f"[{idx + 1}/{len(points)}] Querying ({lat:.4f}, {lng:.4f})")
        
        data = query_labels(
            lat=lat,
            lng=lng,
            radius=args.radius,
            limit=args.limit,
            label_types=args.types,
            confidence_threshold=args.confidence
        )
        
        if data['features']:
            images, labels, metadata = save_label_data(data['features'])
            total_images += images
            total_labels += labels
            all_labels.extend(metadata)
            
            logger.info(f"Downloaded {images} images, {labels} labels")
        
        time.sleep(random.uniform(*REQUEST_DELAY))
    
    # Save summary metadata
    metadata_file = DATA_BASE / "metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump({
            "download_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_images": total_images,
            "total_labels": total_labels,
            "labels": all_labels,
            "parameters": vars(args),
        }, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Download complete!")
    logger.info(f"Total images: {total_images}")
    logger.info(f"Total labels: {total_labels}")
    logger.info(f"Metadata saved to: {metadata_file}")
    logger.info(f"Data location: {DATA_BASE}")
    logger.info(f"{'='*60}")


if __name__ == "__main__":
    main()
