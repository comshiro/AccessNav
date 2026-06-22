#!/usr/bin/env python3
"""
Test Project Sidewalk API connectivity and response format.

Helps verify API is accessible before running full downloads.

Usage:
    python test_project_sidewalk_api.py
"""

import requests
import json

API_BASE = "https://sidewalk-sea.cs.washington.edu/api"

def test_api():
    print("Testing Project Sidewalk API...")
    print(f"API Base: {API_BASE}\n")
    
    # Test 1: Query labels in downtown Seattle
    print("=" * 60)
    print("TEST 1: Query labels in downtown Seattle")
    print("=" * 60)
    
    try:
        params = {
            "lat": 47.6062,
            "lng": -122.3321,
            "radius": 1000,
            "limit": 10,  # Just 10 for test
        }
        
        response = requests.get(f"{API_BASE}/v1/labels", params=params, timeout=10)
        response.raise_for_status()
        
        data = response.json()
        print(f"✓ API connection successful!")
        print(f"✓ Found {len(data['features'])} labels\n")
        
        # Show first label details
        if data['features']:
            first_label = data['features'][0]
            print("First label details:")
            print(json.dumps(first_label, indent=2))
            
            # Extract info
            props = first_label['properties']
            coords = first_label['geometry']['coordinates']
            
            print(f"\nLabel type: {props.get('label_type', 'N/A')}")
            print(f"Confidence: {props.get('confidence', 'N/A')}")
            print(f"Location: ({coords[1]:.6f}, {coords[0]:.6f})")
        else:
            print("No labels returned. API working but area may have no labels.\n")
    
    except requests.exceptions.RequestException as e:
        print(f"✗ API connection failed: {e}\n")
        return False
    
    # Test 2: Query specific label type
    print("\n" + "=" * 60)
    print("TEST 2: Query specific label types")
    print("=" * 60)
    
    label_types = ["curb_ramp", "surface_defect", "obstacle"]
    type_counts = {t: 0 for t in label_types}
    
    try:
        response = requests.get(f"{API_BASE}/v1/labels", params=params, timeout=10)
        data = response.json()
        
        for feature in data['features']:
            label_type = feature['properties'].get('label_type')
            if label_type in type_counts:
                type_counts[label_type] += 1
        
        print(f"Label type distribution:")
        for t, count in type_counts.items():
            print(f"  {t}: {count}")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")
    
    # Test 3: Check response structure
    print("\n" + "=" * 60)
    print("TEST 3: Verify GeoJSON response structure")
    print("=" * 60)
    
    try:
        response = requests.get(f"{API_BASE}/v1/labels", params=params, timeout=10)
        data = response.json()
        
        checks = [
            ("Has 'type' field", 'type' in data),
            ("Type is 'FeatureCollection'", data.get('type') == 'FeatureCollection'),
            ("Has 'features' array", 'features' in data),
            ("First feature has geometry", data['features'] and 'geometry' in data['features'][0]),
            ("First feature has properties", data['features'] and 'properties' in data['features'][0]),
            ("Geometry has coordinates", data['features'] and 'coordinates' in data['features'][0]['geometry']),
        ]
        
        for check_name, result in checks:
            status = "✓" if result else "✗"
            print(f"{status} {check_name}")
    
    except Exception as e:
        print(f"✗ Error: {e}\n")
    
    # Test 4: Multiple queries to check rate limiting
    print("\n" + "=" * 60)
    print("TEST 4: Multiple rapid queries (check rate limiting)")
    print("=" * 60)
    
    try:
        for i in range(3):
            response = requests.get(f"{API_BASE}/v1/labels", params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            print(f"✓ Query {i + 1}: {len(data['features'])} labels")
    
    except Exception as e:
        print(f"✗ Rate limiting detected or error: {e}\n")
    
    print("\n" + "=" * 60)
    print("API TESTS COMPLETE")
    print("=" * 60)
    print("\nIf all tests passed, you can run the full download script:")
    print("  python download_project_sidewalk.py --area downtown --limit 200")
    
    return True

if __name__ == "__main__":
    test_api()
