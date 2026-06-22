# AccessNav Neural Network Scripts

## ⚠️ Important Update

Project Sidewalk **does not have a public API**. Use OpenStreetMap instead (free, immediate).

See `docs/PROJECT_SIDEWALK_GUIDE_UPDATED.md` for the complete workflow.

---

## Quick Start: Get Accessibility Data

### Setup
```powershell
# Install dependencies
pip install requests overpass pillow

# Create data folders
mkdir e:\AccessNav\data\project_sidewalk\raw
mkdir e:\AccessNav\data\project_sidewalk\images
mkdir e:\AccessNav\data\project_sidewalk\labels
```

### Step 1: Query OpenStreetMap (Immediate)
```powershell
cd e:\AccessNav\src\neural-network
python scripts\query_osm_seattle.py --output ../../../data/project_sidewalk/raw/osm_labels.json
```

This finds:
- Wheelchair-accessible areas
- Curb ramps
- Surface defects (rough pavement, potholes)
- Takes 30-60 seconds

**Output**: `e:\AccessNav\data\project_sidewalk\raw\osm_labels.json`

### Step 2: Email Project Sidewalk (Optional - Gets more data)
Send email to `sidewalk@cs.uw.edu` requesting bulk export (see GUIDE for template)

### Step 3: Convert to YOLO Format
```powershell
# Convert OSM data to YOLO annotations
python scripts\convert_to_yolo.py \
    --input ../../../data/project_sidewalk/raw/osm_labels.json \
    --output ../../../data/project_sidewalk/labels \
    --csv
```

**Outputs**:
- `e:\AccessNav\data\project_sidewalk\labels\` - YOLO format .txt files
- `e:\AccessNav\data\project_sidewalk\labels_metadata.csv` - Full metadata

### Step 4: Download Street View Images (Optional)
For production, download corresponding Street View images using Mapillary API.

For now, test model with Cityscapes imagery first.

---

## Class Mapping

```
0 = sidewalk (wheelchair accessible)
1 = obstacle (poles, trees, etc.)
2 = curb_ramp (wheelchair ramp)
3 = surface_defect (cracks, potholes)
```

---

## Scripts Overview

| Script | Purpose | Status |
|--------|---------|--------|
| `query_osm_seattle.py` | Query OpenStreetMap for accessibility features | ✅ Ready |
| `convert_to_yolo.py` | Convert GeoJSON to YOLO format | ✅ Ready |
| `download_project_sidewalk.py` | Project Sidewalk download (API not available) | ⚠️ Archived |
| `test_project_sidewalk_api.py` | API tester (returns 404) | ⚠️ Archived |

---

## Complete Workflow

1. **Query OSM** (5 minutes)
   ```powershell
   python scripts\query_osm_seattle.py --output ../../../data/project_sidewalk/raw/osm_labels.json
   ```

2. **Convert to YOLO** (2 minutes)
   ```powershell
   python scripts\convert_to_yolo.py --input ../../../data/project_sidewalk/raw/osm_labels.json --output ../../../data/project_sidewalk/labels --csv
   ```

3. **Merge with Cityscapes** (custom script needed)
   - Copy YOLO labels to `data_cityscapes/labels/train/`
   - Use image indices or download matching Street View

4. **Retrain Model** (30 minutes per epoch)
   ```powershell
   cd ..
   python train.py --epochs 15 --batch 8
   ```

---

## For More Details

See:
- `docs/PROJECT_SIDEWALK_GUIDE_UPDATED.md` - Complete workflow with email template
- `NEURAL_NETWORK_REVIEW.md` - Full project assessment and 7-phase roadmap


