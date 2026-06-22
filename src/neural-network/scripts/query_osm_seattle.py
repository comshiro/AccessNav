#!/usr/bin/env python3
"""
Query OpenStreetMap for accessibility features in Seattle.

Uses Overpass API to find wheelchair access, ramps, and surface conditions.

Usage:
    python query_osm_seattle.py --output data/project_sidewalk/raw/osm_labels.json
    python query_osm_seattle.py --city seattle --radius 20 --output labels.json
"""

import requests
import json
import argparse
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Overpass API endpoint
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# Seattle area (approximate)
SEATTLE_BBOX = "47.4,-122.4,47.8,-122.2"  # south, west, north, east

# Overpass query template
QUERY_TEMPLATE = """
[timeout:60][bbox:{bbox}];
(
  node["wheelchair"="yes"];
  way["wheelchair"="yes"];
  node["ramp"="yes"];
  way["ramp"="yes"];
  node["surface"~"paved_rough|unpaved|cobblestone|gravel"];
  way["surface"~"paved_rough|unpaved|cobblestone|gravel"];
  node["kerb"~"raised|lowered|flush"];
  way["kerb"~"raised|lowered|flush"];
);
out center;
"""

def query_osm(bbox=SEATTLE_BBOX):
    """
    Query Overpass API for accessibility features.
    
    Args:
        bbox: Bounding box as "south,west,north,east"
    
    Returns:
        dict: Overpass JSON response
    """
    query = QUERY_TEMPLATE.format(bbox=bbox)
    
    logger.info(f"Querying Overpass API with bbox: {bbox}")
    logger.info("This may take 30-60 seconds...")
    
    try:
        headers = {
            'Content-Type': 'application/x-www-form-urlencoded',
            'User-Agent': 'AccessNav-OSM-Query/1.0'
        }
        
        response = requests.post(
            OVERPASS_URL,
            data={'data': query},  # Proper parameter format for Overpass
            headers=headers,
            timeout=120
        )
        response.raise_for_status()
        
        data = response.json()
        logger.info(f"✓ Query successful! Found {len(data.get('elements', []))} elements")
        
        return data
    
    except requests.exceptions.RequestException as e:
        logger.error(f"✗ Query failed: {e}")
        logger.info("Note: If Overpass is rate-limited, try again in a few minutes")
        return None


def convert_to_geojson(osm_data):
    """
    Convert Overpass JSON to GeoJSON format.
    
    Args:
        osm_data: Overpass API response
    
    Returns:
        dict: GeoJSON FeatureCollection
    """
    features = []
    
    for element in osm_data.get('elements', []):
        if element['type'] == 'node':
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [element['lon'], element['lat']]
                },
                "properties": {
                    "osm_id": element['id'],
                    "osm_type": "node",
                    "wheelchair": element['tags'].get('wheelchair', 'unknown'),
                    "ramp": element['tags'].get('ramp', 'no'),
                    "surface": element['tags'].get('surface', 'paved'),
                    "kerb": element['tags'].get('kerb', 'unknown'),
                    "name": element['tags'].get('name', 'N/A'),
                }
            }
            features.append(feature)
        
        elif element['type'] == 'way' and 'center' in element:
            # For ways, use the center point
            feature = {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [element['center']['lon'], element['center']['lat']]
                },
                "properties": {
                    "osm_id": element['id'],
                    "osm_type": "way",
                    "wheelchair": element['tags'].get('wheelchair', 'unknown'),
                    "ramp": element['tags'].get('ramp', 'no'),
                    "surface": element['tags'].get('surface', 'paved'),
                    "kerb": element['tags'].get('kerb', 'unknown'),
                    "name": element['tags'].get('name', 'N/A'),
                    "highway": element['tags'].get('highway', 'N/A'),
                }
            }
            features.append(feature)
    
    geojson = {
        "type": "FeatureCollection",
        "features": features,
        "metadata": {
            "source": "OpenStreetMap via Overpass API",
            "query_bbox": SEATTLE_BBOX,
            "total_features": len(features),
        }
    }
    
    return geojson


def classify_features(geojson):
    """
    Classify features into AccessNav classes.
    
    Maps OSM tags to our 4 classes:
    0 = sidewalk
    1 = obstacle
    2 = curb_ramp
    3 = surface_defect
    """
    for feature in geojson['features']:
        props = feature['properties']
        
        # Classify based on tags
        if props.get('ramp') == 'yes':
            feature['properties']['class'] = 2  # curb_ramp
            feature['properties']['class_name'] = 'curb_ramp'
        elif props.get('surface') in ['paved_rough', 'unpaved', 'cobblestone', 'gravel']:
            feature['properties']['class'] = 3  # surface_defect
            feature['properties']['class_name'] = 'surface_defect'
        elif props.get('wheelchair') == 'yes':
            feature['properties']['class'] = 0  # sidewalk
            feature['properties']['class_name'] = 'sidewalk'
        else:
            feature['properties']['class'] = 1  # obstacle (unknown accessibility)
            feature['properties']['class_name'] = 'obstacle'
    
    return geojson


def print_summary(geojson):
    """Print summary statistics."""
    classes = {}
    for feature in geojson['features']:
        class_name = feature['properties'].get('class_name', 'unknown')
        classes[class_name] = classes.get(class_name, 0) + 1
    
    logger.info("\n" + "="*60)
    logger.info("OSM Query Summary")
    logger.info("="*60)
    logger.info(f"Total features: {len(geojson['features'])}")
    logger.info("\nClass distribution:")
    for class_name, count in sorted(classes.items()):
        logger.info(f"  {class_name}: {count}")
    logger.info("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Query OSM for accessibility features")
    parser.add_argument("--bbox", default=SEATTLE_BBOX, help="Bounding box (south,west,north,east)")
    parser.add_argument("--city", choices=["seattle", "custom"], default="seattle", help="City to query")
    parser.add_argument("--output", required=True, help="Output GeoJSON file")
    
    args = parser.parse_args()
    
    # Create output directory
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Query Overpass
    osm_data = query_osm(args.bbox)
    
    if not osm_data:
        logger.error("Failed to query OSM")
        return
    
    # Convert to GeoJSON
    geojson = convert_to_geojson(osm_data)
    
    # Classify features
    geojson = classify_features(geojson)
    
    # Print summary
    print_summary(geojson)
    
    # Save to file
    with open(output_path, 'w') as f:
        json.dump(geojson, f, indent=2)
    
    logger.info(f"✓ Saved {len(geojson['features'])} features to {output_path}")


if __name__ == "__main__":
    main()
