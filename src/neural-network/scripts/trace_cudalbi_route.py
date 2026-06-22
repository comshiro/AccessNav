#!/usr/bin/env python3
"""
trace_cudalbi_route.py
======================
End-to-end debug trace for AccessNav routing + NN inference.

What it does:
1) Geocodes start/destination with Nominatim
2) Builds a walkable graph from Overpass OSM
3) Computes shortest path (Dijkstra)
4) Samples Google Street View images for path segments
5) Runs NN inference on sampled images
6) Saves raw + bbox overlay images
7) Writes a full JSON report with every step

Default route:
- Start: Cudalbi, Galati, Str. Orhideelor nr.12
- Destination: Strada gimnaziala emil panaintescu cudalbi

Usage:
  python scripts/trace_cudalbi_route.py
  python scripts/trace_cudalbi_route.py --out-dir visualisations/route_trace
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Force UTF-8 output on Windows so Romanian characters don't crash the terminal.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import cv2
import requests

# Make project imports available when script is run from repo root.
NN_ROOT = Path(__file__).resolve().parents[1]
if str(NN_ROOT) not in sys.path:
    sys.path.insert(0, str(NN_ROOT))

from api import app as ml_app
from api.pathfinder import compute_shortest_path
from api.segment_service import assess_segment_accessibility


WALKABLE_HIGHWAYS = {
    "footway",
    "path",
    "pedestrian",
    "living_street",
    "residential",
    "service",
    "unclassified",
    "tertiary",
    "secondary",
    "primary",
    "track",
    "cycleway",
    "steps",
}

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_MIRRORS = [
    os.environ.get("VITE_OVERPASS_URL", ""),
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/cgi/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]


def haversine_meters(start: Tuple[float, float], end: Tuple[float, float]) -> float:
    lat1, lon1 = start
    lat2, lon2 = end
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2) ** 2
    )
    return 6371000 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def corridor_bounds(start: Tuple[float, float], end: Tuple[float, float]) -> Dict[str, float]:
    start_lat, start_lng = start
    end_lat, end_lng = end
    lat_padding = min(0.01, max(0.003, abs(start_lat - end_lat) * 0.6 + 0.002))
    lng_padding = min(0.01, max(0.003, abs(start_lng - end_lng) * 0.6 + 0.002))

    return {
        "south": min(start_lat, end_lat) - lat_padding,
        "west": min(start_lng, end_lng) - lng_padding,
        "north": max(start_lat, end_lat) + lat_padding,
        "east": max(start_lng, end_lng) + lng_padding,
    }


def build_overpass_query(start: Tuple[float, float], end: Tuple[float, float]) -> str:
    b = corridor_bounds(start, end)
    return f"""
[out:json][timeout:25];
(
  way["highway"]({b['south']},{b['west']},{b['north']},{b['east']});
);
(._;>;);
out body;
"""


def nearest_node_id(nodes: List[Dict], point: Tuple[float, float]) -> Optional[str]:
    best_id = None
    best_dist = float("inf")
    for node in nodes:
        dist = haversine_meters(point, (node["lat"], node["lng"]))
        if dist < best_dist:
            best_dist = dist
            best_id = node["id"]
    return best_id


def edge_penalty(tags: Dict, preferences: Dict) -> Tuple[bool, float]:
    multiplier = 1.0
    highway = tags.get("highway")

    if highway == "steps":
        if preferences.get("stepFreeOnly") or preferences.get("avoidStairs"):
            return False, float("inf")
        multiplier *= 4.0

    if preferences.get("preferRamps") and tags.get("ramp") == "yes":
        multiplier *= 0.9

    if tags.get("footway") == "crossing":
        multiplier *= 1.05

    return True, multiplier


def overpass_to_graph(payload: Dict, start: Tuple[float, float], end: Tuple[float, float], preferences: Dict) -> Dict:
    nodes_by_id: Dict[int, Dict] = {}
    ways: List[Dict] = []

    for element in payload.get("elements", []):
        if element.get("type") == "node":
            nodes_by_id[element["id"]] = {
                "id": f"osm_node_{element['id']}",
                "lat": float(element["lat"]),
                "lng": float(element["lon"]),
            }
        elif element.get("type") == "way" and element.get("tags", {}).get("highway") in WALKABLE_HIGHWAYS:
            ways.append(element)

    graph_nodes: List[Dict] = []
    seen: set[str] = set()
    edges: List[Dict] = []

    for way in ways:
        refs = [nodes_by_id[nid] for nid in way.get("nodes", []) if nid in nodes_by_id]
        if len(refs) < 2:
            continue

        for node in refs:
            if node["id"] not in seen:
                seen.add(node["id"])
                graph_nodes.append(node)

        for idx in range(len(refs) - 1):
            current = refs[idx]
            nxt = refs[idx + 1]
            dist = haversine_meters((current["lat"], current["lng"]), (nxt["lat"], nxt["lng"]))
            accessible, multiplier = edge_penalty(way.get("tags", {}), preferences)
            weight = 999_999_999 if math.isinf(multiplier) else round(dist * multiplier)
            segment_id = f"way_{way['id']}_{idx}"
            edges.append(
                {
                    "u": current["id"],
                    "v": nxt["id"],
                    "weight": weight,
                    "segment_id": segment_id,
                    "accessible": accessible,
                    "tags": way.get("tags", {}),
                }
            )

    if not graph_nodes or not edges:
        raise RuntimeError("OSM returned no usable walking edges for this area")

    start_node_id = nearest_node_id(graph_nodes, start)
    end_node_id = nearest_node_id(graph_nodes, end)
    if not start_node_id or not end_node_id:
        raise RuntimeError("Could not snap start or destination to walking graph")

    start_nearest = next(n for n in graph_nodes if n["id"] == start_node_id)
    end_nearest = next(n for n in graph_nodes if n["id"] == end_node_id)

    nodes = [{"id": "start", "lat": start[0], "lng": start[1]}, *graph_nodes, {"id": "end", "lat": end[0], "lng": end[1]}]

    edges.extend(
        [
            {
                "u": "start",
                "v": start_node_id,
                "weight": round(haversine_meters(start, (start_nearest["lat"], start_nearest["lng"]))),
                "segment_id": "connector_start",
            },
            {
                "u": end_node_id,
                "v": "end",
                "weight": round(haversine_meters((end_nearest["lat"], end_nearest["lng"]), end)),
                "segment_id": "connector_end",
            },
        ]
    )

    return {"nodes": nodes, "edges": edges}


def geocode(query: str) -> Tuple[float, float, str]:
    headers = {"User-Agent": "AccessNav-Trace/1.0 (thesis-debug)"}

    # Try a few locality-expanded variants because Nominatim can be strict
    # for small-town street names or misspellings.
    candidates = [
        query,
        f"{query}, Romania",
        f"{query}, Galati, Romania",
        query.replace("Galati", "Galați"),
    ]

    seen = set()
    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)

        params = {
            "q": candidate,
            "format": "jsonv2",
            "limit": "1",
            "addressdetails": "1",
        }
        response = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        payload = response.json()
        if payload:
            result = payload[0]
            return float(result["lat"]), float(result["lon"]), result.get("display_name", candidate)

    raise RuntimeError(f"No geocoding result for: {query}")


def fetch_overpass_graph(start: Tuple[float, float], end: Tuple[float, float], preferences: Dict,
                         cache_path: Optional[Path] = None) -> Dict:
    # Use cached payload if available — avoids hammering public mirrors.
    if cache_path and cache_path.exists():
        print(f"      loading Overpass data from cache: {cache_path.name}")
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return overpass_to_graph(payload, start, end, preferences)

    query = build_overpass_query(start, end)
    last_err: Exception = RuntimeError("No Overpass mirrors configured")
    for mirror in OVERPASS_MIRRORS:
        if not mirror:
            continue
        try:
            print(f"      trying Overpass mirror: {mirror}")
            response = requests.post(
                mirror,
                data=query,
                headers={"Content-Type": "text/plain;charset=UTF-8", "User-Agent": "AccessNav-Trace/1.0"},
                timeout=60,
            )
            response.raise_for_status()
            payload = response.json()
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(payload), encoding="utf-8")
                print(f"      cached Overpass data to: {cache_path.name}")
            return overpass_to_graph(payload, start, end, preferences)
        except Exception as exc:
            print(f"      mirror failed ({exc}), trying next...")
            last_err = exc
    raise last_err


def edge_lookup(graph: Dict) -> Dict[Tuple[str, str], Dict]:
    lookup: Dict[Tuple[str, str], Dict] = {}
    for edge in graph.get("edges", []):
        lookup[(edge["u"], edge["v"])] = edge
        lookup[(edge["v"], edge["u"])] = edge
    return lookup


def path_to_edges(path_nodes: List[str], graph: Dict) -> List[Dict]:
    lookup = edge_lookup(graph)
    edges = []
    for i in range(len(path_nodes) - 1):
        pair = (path_nodes[i], path_nodes[i + 1])
        edge = lookup.get(pair)
        if edge is not None:
            edges.append(edge)
    return edges


def _way_id_from_segment(segment_id: str) -> str:
    """Extract the OSM way ID from a segment_id like 'way_12345_7'. Returns the raw string for connectors."""
    if segment_id.startswith("way_"):
        parts = segment_id.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:2])  # e.g. 'way_12345'
    return segment_id  # connectors stay as-is


def group_edges_by_way(path_edges: List[Dict]) -> List[Dict]:
    """
    Merge consecutive path edges that share the same parent OSM way into
    'way-groups'.  Each group describes the whole run of sub-edges along
    one way so that GSV sampling can be spread across the full length
    instead of repeating per tiny sub-edge.

    Returns a list of group dicts::

        {
            "way_id":     str,          # 'way_12345' or connector id
            "edges":      List[Dict],   # original edge dicts
            "segment_ids": List[str],
        }
    """
    if not path_edges:
        return []

    groups: List[Dict] = []
    current_way = _way_id_from_segment(str(path_edges[0].get("segment_id", "")))
    current_edges: List[Dict] = [path_edges[0]]

    for edge in path_edges[1:]:
        way = _way_id_from_segment(str(edge.get("segment_id", "")))
        if way == current_way:
            current_edges.append(edge)
        else:
            groups.append({"way_id": current_way, "edges": current_edges,
                           "segment_ids": [str(e["segment_id"]) for e in current_edges]})
            current_way = way
            current_edges = [edge]

    groups.append({"way_id": current_way, "edges": current_edges,
                   "segment_ids": [str(e["segment_id"]) for e in current_edges]})
    return groups


def sample_gsv_for_way_group(group: Dict, graph: Dict, max_imgs: int) -> Tuple[List[str], List[str]]:
    """
    Sample up to *max_imgs* GSV images spread evenly across all sub-edges of a
    way group, rather than calling _gsv_sources_for_edge on every tiny segment.
    """
    if not os.environ.get("GSV_API_KEY"):
        return [], ["GSV_API_KEY is not configured; skipping Street View sampling"]

    nodes_by_id = {n["id"]: n for n in graph.get("nodes", [])}
    edges = group["edges"]

    # Build ordered list of (lat, lng) waypoints along the entire way group.
    waypoints: List[Tuple[float, float]] = []
    for edge in edges:
        u_node = nodes_by_id.get(edge.get("u"))
        v_node = nodes_by_id.get(edge.get("v"))
        if not u_node or not v_node:
            continue
        u_pos = ml_app._get_node_lat_lng(u_node)
        v_pos = ml_app._get_node_lat_lng(v_node)
        if u_pos and v_pos:
            if not waypoints:
                waypoints.append(u_pos)
            waypoints.append(v_pos)

    if len(waypoints) < 2:
        return [], [f"Not enough geometry for group {group['way_id']}"]

    # Compute cumulative distances.
    cum_dist = [0.0]
    for i in range(1, len(waypoints)):
        cum_dist.append(cum_dist[-1] + ml_app._haversine_meters(waypoints[i - 1], waypoints[i]))
    total_dist = cum_dist[-1]

    if total_dist < 1.0:
        return [], [f"Way group {group['way_id']} too short ({total_dist:.1f}m)"]

    # Pick evenly-spaced fractions.
    n = min(max_imgs, max(1, int(total_dist // 40)))  # ~1 per 40 m, capped
    fractions = [(i + 1) / (n + 1) for i in range(n)]

    sources: List[str] = []
    warnings: List[str] = []
    for frac in fractions:
        target_d = frac * total_dist
        # Find segment containing target_d.
        seg_idx = next(
            (i for i in range(len(cum_dist) - 1) if cum_dist[i] <= target_d <= cum_dist[i + 1]),
            len(cum_dist) - 2,
        )
        seg_len = cum_dist[seg_idx + 1] - cum_dist[seg_idx]
        local_frac = (target_d - cum_dist[seg_idx]) / seg_len if seg_len > 0 else 0.5
        lat = waypoints[seg_idx][0] + local_frac * (waypoints[seg_idx + 1][0] - waypoints[seg_idx][0])
        lng = waypoints[seg_idx][1] + local_frac * (waypoints[seg_idx + 1][1] - waypoints[seg_idx][1])
        heading = ml_app._bearing_degrees(waypoints[seg_idx], waypoints[seg_idx + 1])
        try:
            if ml_app._gsv_metadata_has_imagery(lat, lng, heading):
                sources.append(ml_app._gsv_image_url(lat, lng, heading))
        except Exception as exc:
            warnings.append(f"GSV lookup failed for {group['way_id']} at ({lat:.5f},{lng:.5f}): {exc}")

    return sources, warnings


def draw_boxes(image_rgb, detections: List[Dict], output_path: Path) -> None:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
        cls_name = det.get("class_name", "unknown")
        conf = det.get("confidence", 0.0)
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (0, 200, 255), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(image_bgr, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(image_bgr, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), image_bgr)


async def ensure_model_loaded() -> None:
    if ml_app.model is None:
        await ml_app.load_model()
    if ml_app.model is None:
        raise RuntimeError(f"Model failed to load: {ml_app.model_status.get('error')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Trace full routing + NN pipeline for a fixed route.")
    parser.add_argument("--start", default="Colegiul National Vasile Alecsandri Galati Romania")
    parser.add_argument("--destination", default="Liceul Emil Racovita Galati")
    parser.add_argument("--out-dir", default="visualisations/route_trace")
    parser.add_argument("--conf", type=float, default=float(os.environ.get("CONF_THRESH", "0.25")))
    parser.add_argument("--iou", type=float, default=float(os.environ.get("IOU_THRESH", "0.45")))
    parser.add_argument("--topk", type=int, default=int(os.environ.get("TOPK_PER_LEVEL", "50")))
    parser.add_argument("--max-imgs-per-way", type=int, default=3,
                        help="Max GSV images sampled per OSM way (default 3)")
    args = parser.parse_args()

    out_dir = (NN_ROOT / args.out_dir).resolve()
    raw_dir = out_dir / "raw"
    overlay_dir = out_dir / "overlays"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("ACCESSNAV ROUTE TRACE")
    print("=" * 80)
    print(f"Start query      : {args.start}")
    print(f"Destination query: {args.destination}")
    print(f"Output directory : {out_dir}")

    print("\n[1/8] Geocoding start and destination...")
    start_lat, start_lng, start_label = geocode(args.start)
    dest_lat, dest_lng, dest_label = geocode(args.destination)
    start = (start_lat, start_lng)
    end = (dest_lat, dest_lng)
    print(f"  start       : {start} -> {start_label}")
    print(f"  destination : {end} -> {dest_label}")

    preferences = {
        "avoidStairs": True,
        "preferRamps": True,
        "stepFreeOnly": True,
        "preferTransit": False,
    }

    print("\n[2/8] Building walkable graph from Overpass...")
    overpass_cache = NN_ROOT / "experiments" / "route_trace" / "overpass_cache.json"
    graph = fetch_overpass_graph(start, end, preferences, cache_path=overpass_cache)
    print(f"  graph nodes: {len(graph.get('nodes', []))}")
    print(f"  graph edges: {len(graph.get('edges', []))}")

    print("\n[3/8] Computing initial shortest path (without exclusions)...")
    initial = compute_shortest_path(graph, "start", "end", excluded_segments=[])
    if initial is None:
        raise RuntimeError("No path found before segment analysis")
    path_nodes, total_weight = initial
    path_edges = path_to_edges(path_nodes, graph)
    print(f"  path nodes  : {len(path_nodes)}")
    print(f"  path edges  : {len(path_edges)}")
    print(f"  est. meters : {round(total_weight, 2)}")

    print("\n[4/8] Loading NN model...")
    asyncio.run(ensure_model_loaded())
    print(f"  model loaded checkpoint: {ml_app.model_status.get('checkpoint')}")

    way_groups = group_edges_by_way(path_edges)
    print(f"\n[5/8] Sampling Google Street View and running NN inference per OSM way...")
    print(f"  {len(path_edges)} path edges grouped into {len(way_groups)} way-groups (max {args.max_imgs_per_way} imgs/way)")
    trace_segments: List[Dict] = []
    excluded_segments: List[str] = []

    for grp_idx, group in enumerate(way_groups, start=1):
        way_id = group["way_id"]
        seg_ids = group["segment_ids"]
        print(f"\n  - Way-group {grp_idx}/{len(way_groups)} way={way_id} ({len(seg_ids)} edges)")

        sampled_sources, sample_warnings = sample_gsv_for_way_group(group, graph, args.max_imgs_per_way)
        if sample_warnings:
            for warning in sample_warnings:
                print(f"      warning: {warning}")

        if not sampled_sources:
            print("      no Street View imagery sampled for this way")
            for segment_id in seg_ids:
                trace_segments.append(
                    {
                        "segment_id": segment_id,
                        "way_group": way_id,
                        "sampled_sources": [],
                        "images": [],
                        "assessment": None,
                        "excluded": False,
                    }
                )
            continue

        print(f"      sampled sources ({len(sampled_sources)}):")
        for source in sampled_sources:
            print(f"        {source}")

        segment_detections: List[Dict] = []
        coverages: List[float] = []
        image_entries: List[Dict] = []

        for img_idx, source in enumerate(sampled_sources, start=1):
            rgb = ml_app._load_rgb_from_source(source)
            detections, metadata = ml_app._run_model_on_rgb_image(
                rgb,
                conf_thresh=args.conf,
                iou_thresh=args.iou,
                topk_per_level=args.topk,
            )

            detections_dict = [
                d.model_dump(exclude={"segmentation_mask"})
                for d in detections
            ]
            segment_detections.extend(detections_dict)
            coverages.append(float(metadata.sidewalk_coverage))

            raw_name = f"{way_id}_img{img_idx:02d}_raw.jpg"
            ov_name = f"{way_id}_img{img_idx:02d}_overlay.jpg"
            raw_path = raw_dir / raw_name
            ov_path = overlay_dir / ov_name

            cv2.imwrite(str(raw_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            draw_boxes(rgb, detections_dict, ov_path)

            print(
                "      "
                f"image {img_idx}: detections={len(detections_dict)} "
                f"coverage={metadata.sidewalk_coverage:.3f} "
                f"saved={ov_path.name}"
            )

            image_entries.append(
                {
                    "source_url": source,
                    "raw_image": str(raw_path),
                    "overlay_image": str(ov_path),
                    "num_detections": len(detections_dict),
                    "metadata": metadata.model_dump(),
                    "detections": detections_dict,
                }
            )

        avg_coverage = round(sum(coverages) / len(coverages), 3) if coverages else 0.0
        assessment = assess_segment_accessibility(
            segment_id=way_id,
            detections=segment_detections,
            image_metadata={"sidewalk_coverage": avg_coverage},
        )

        # Apply the same assessment to every sub-edge in this way group.
        if not assessment.include_in_pathfinding:
            excluded_segments.extend(seg_ids)

        print(
            "      "
            f"assessment: accessible={assessment.accessible} "
            f"score={assessment.accessibility_score} "
            f"include={assessment.include_in_pathfinding} "
            f"(applied to {len(seg_ids)} edges)"
        )
        print(f"      classes: {assessment.feature_counts}")

        assessment_dict = {
            "segment_id": assessment.segment_id,
            "accessible": assessment.accessible,
            "accessibility_score": assessment.accessibility_score,
            "confidence": assessment.confidence,
            "include_in_pathfinding": assessment.include_in_pathfinding,
            "reasons": assessment.reasons,
            "feature_counts": assessment.feature_counts,
        }

        for segment_id in seg_ids:
            trace_segments.append(
                {
                    "segment_id": segment_id,
                    "way_group": way_id,
                    "sampled_sources": sampled_sources,
                    "images": image_entries,
                    "assessment": assessment_dict,
                    "excluded": not assessment.include_in_pathfinding,
                }
            )

    print("\n[6/8] Recomputing route with excluded inaccessible segments...")
    final = compute_shortest_path(graph, "start", "end", excluded_segments=excluded_segments)
    if final is None:
        print("  no route found after exclusions")
        final_nodes, final_weight = [], None
    else:
        final_nodes, final_weight = final
        print(f"  final path nodes: {len(final_nodes)}")
        print(f"  final est. meters: {round(final_weight, 2)}")

    print("\n[7/8] Writing JSON report...")
    report = {
        "queries": {
            "start": args.start,
            "destination": args.destination,
        },
        "geocoding": {
            "start": {"lat": start_lat, "lng": start_lng, "display_name": start_label},
            "destination": {"lat": dest_lat, "lng": dest_lng, "display_name": dest_label},
        },
        "preferences": preferences,
        "graph": {
            "node_count": len(graph.get("nodes", [])),
            "edge_count": len(graph.get("edges", [])),
        },
        "initial_route": {
            "path_nodes": path_nodes,
            "estimated_meters": total_weight,
            "path_segment_ids": [str(e.get("segment_id")) for e in path_edges],
        },
        "segment_traces": trace_segments,
        "excluded_segments": excluded_segments,
        "final_route": {
            "path_nodes": final_nodes,
            "estimated_meters": final_weight,
        },
    }

    report_path = out_dir / "trace_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  report saved: {report_path}")

    print("\n[8/8] Done.")
    print("Open the overlay directory to inspect final input images with NN boxes:")
    print(f"  {overlay_dir}")


if __name__ == "__main__":
    main()
