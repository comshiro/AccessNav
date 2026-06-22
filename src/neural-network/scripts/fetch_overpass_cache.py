"""One-shot script to fetch and cache the Overpass graph for the Galati route."""
import json
import requests
from pathlib import Path

QUERY = (
    "[out:json][timeout:60];\n"
    "(\n"
    "  way[\"highway\"](45.412,28.022,45.451,28.062);\n"
    ");\n"
    "(._;>;);\n"
    "out body;\n"
)

MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/cgi/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

OUT = Path(__file__).resolve().parents[1] / "experiments" / "route_trace" / "overpass_cache.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

for mirror in MIRRORS:
    print(f"Trying {mirror} ...")
    try:
        r = requests.post(
            mirror, data=QUERY,
            headers={"Content-Type": "text/plain;charset=UTF-8", "User-Agent": "AccessNav/1.0"},
            timeout=90,
        )
        r.raise_for_status()
        data = r.json()
        OUT.write_text(json.dumps(data), encoding="utf-8")
        print(f"OK — {len(data['elements'])} elements saved to {OUT}")
        break
    except Exception as exc:
        print(f"  failed: {exc}")
