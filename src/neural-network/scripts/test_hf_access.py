#!/usr/bin/env python3
"""
Diagnose HuggingFace dataset access and token requirements.

Usage:
    python test_hf_datasets.py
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

import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

print("="*60)
print("HuggingFace Dataset Access Diagnostic")
print("="*60)

# Step 1: Check if datasets library is installed
print("\n1. Checking datasets library...")
try:
    from datasets import load_dataset
    print("   ✓ datasets library installed")
except ImportError:
    print("   ✗ datasets library NOT installed")
    print("   Run: pip install datasets huggingface-hub")
    sys.exit(1)

# Step 2: Check if huggingface_hub is installed
print("\n2. Checking huggingface_hub...")
try:
    from huggingface_hub import hf_api, login
    print("   ✓ huggingface_hub installed")
except ImportError:
    print("   ✗ huggingface_hub NOT installed")
    print("   Run: pip install huggingface-hub")
    sys.exit(1)

# Step 3: Check authentication status
print("\n3. Checking HuggingFace authentication...")
try:
    from huggingface_hub import whoami
    user = whoami()
    print(f"   ✓ Logged in as: {user['name']}")
except Exception as e:
    print(f"   ⚠ Not authenticated: {e}")
    print("   (Some datasets may not require authentication)")

# Step 4: Try to access Project Sidewalk datasets
datasets_to_test = [
    "projectsidewalk/rampnet-dataset",
    "projectsidewalk/surface-problem-dataset",
    "projectsidewalk/sidewalk-tagger-ai-validated",
]

print("\n4. Testing Project Sidewalk datasets...")
for ds_name in datasets_to_test:
    print(f"\n   Testing: {ds_name}")
    try:
        print(f"     Attempting to load...")
        ds = load_dataset(ds_name, split="train", streaming=True)  # streaming=True doesn't download
        print(f"     ✓ Dataset accessible")
        print(f"       Columns: {ds.column_names}")
        
        # Try to get first sample
        print(f"       Getting first sample...")
        sample = next(iter(ds))
        print(f"       ✓ First sample keys: {list(sample.keys())}")
        
    except Exception as e:
        error_msg = str(e)
        print(f"     ✗ Error: {error_msg[:100]}...")
        
        if "401" in error_msg or "Unauthorized" in error_msg:
            print(f"       → Dataset requires authentication (need token)")
        elif "403" in error_msg or "Forbidden" in error_msg:
            print(f"       → Access denied (may be gated/private)")
        elif "404" in error_msg or "not found" in error_msg.lower():
            print(f"       → Dataset not found (may not exist)")
        else:
            print(f"       → Unknown error")

# Step 5: Alternative - check what's available
print("\n5. Alternative approach: List available Project Sidewalk datasets...")
try:
    from huggingface_hub import list_datasets
    
    print("   Searching for 'projectsidewalk' datasets on HuggingFace Hub...")
    
    # This might take a moment
    datasets = list(list_datasets(author="projectsidewalk"))
    
    if datasets:
        print(f"   ✓ Found {len(datasets)} datasets from projectsidewalk:")
        for ds in datasets[:10]:  # Show first 10
            print(f"     - {ds.id}")
    else:
        print("   ✗ No datasets found from projectsidewalk org")

except Exception as e:
    print(f"   ⚠ Could not list datasets: {e}")

# Step 6: Recommendations
print("\n6. Recommendations:")
print("""
If datasets are not accessible:

A. Try logging in with HuggingFace token:
   ```
   huggingface-cli login
   # Paste your token from https://huggingface.co/settings/tokens
   ```

B. Check if datasets are gated (require acceptance):
   - Visit dataset page directly
   - Accept terms if required
   - Re-authenticate

C. Alternative: Use OpenStreetMap data instead:
   ```
   python query_osm_seattle.py --output ../../../data/project_sidewalk/raw/osm_labels.json
   ```

D. Contact Project Sidewalk directly:
   - Email: sidewalk@cs.uw.edu
   - Request: bulk data export
""")

print("="*60)
print("Diagnostic complete!")
print("="*60)
