import os
import sys
import time
import math
import json
import random
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import cv2
import numpy as np
import torch
import yaml
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from models.yolo import YOLOSegModel
from api.segment_service import assess_segment_accessibility, SegmentAccessibilityAssessment
from api.pathfinder import compute_shortest_path
from utils.targets import STRIDES

app = FastAPI(
    title="AccessNav ML API",
    description="Minimal FastAPI inference API for sidewalk accessibility detection",
    version="1.0.0"
)

_allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS") or os.environ.get("ALLOWED_ORIGIN")
if _allowed_origins_raw:
    allowed_origins = [origin.strip() for origin in _allowed_origins_raw.split(",") if origin.strip()]
else:
    allowed_origins = ["*"]

allow_credentials = "*" not in allowed_origins

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Response models
class Detection(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2]
    segmentation_mask: Optional[List[List[float]]] = None
    area: Optional[float] = None
    width_estimate: Optional[float] = None

class ImageMetadata(BaseModel):
    width: int
    height: int
    sidewalk_coverage: float
    num_obstacles: int
    num_ramps: int
    num_defects: int

class AnalysisResponse(BaseModel):
    detections: List[Detection]
    image_metadata: ImageMetadata
    processing_time_ms: float


class SegmentAssessmentRequest(BaseModel):
    segment_id: str
    detections: List[Detection]
    image_metadata: Optional[ImageMetadata] = None


class SegmentAssessmentResponse(BaseModel):
    segment_id: str
    accessible: bool
    accessibility_score: float
    confidence: float
    include_in_pathfinding: bool
    reasons: List[str]
    feature_counts: dict


class RouteRequest(BaseModel):
    graph: dict
    source: str
    target: str
    excluded_segments: Optional[List[str]] = None
    analyze_segments: bool = True
    preferences: Optional[Dict[str, Any]] = None


class RouteSegmentResult(BaseModel):
    segment_id: str
    accessible: bool
    accessibility_score: float
    confidence: float
    include_in_pathfinding: bool
    reasons: List[str]
    feature_counts: dict
    sidewalk_count: int = 0
    curb_ramp_count: int = 0
    obstacle_count: int = 0
    surface_defect_count: int = 0
    images_analyzed: int
    segment_weight: float = 0.0


class RouteResponse(BaseModel):
    nodes: List[str]
    total_weight: float
    estimated_meters: Optional[float] = None
    coordinates: List[List[float]] = []
    excluded_segments: List[str] = []
    analyzed_segments: List[RouteSegmentResult] = []
    warnings: List[str] = []


class ClientLogRequest(BaseModel):
    level: str
    message: str
    path: Optional[str] = None
    timestamp: Optional[str] = None


class OverpassProxyRequest(BaseModel):
    query: str
    preferred_url: Optional[str] = None

# Global model instance
model = None
device = None
class_names = ["sidewalk", "obstacle", "curb_ramp", "surface_defect"]
model_status = {
    "loaded": False,
    "checkpoint": None,
    "error": None,
}

OVERPASS_MIRRORS = [
    url.strip()
    for url in os.environ.get(
        "OVERPASS_MIRRORS",
        "https://overpass-api.de/api/interpreter,https://lz4.overpass-api.de/api/interpreter,https://overpass.kumi.systems/api/interpreter",
    ).split(",")
    if url.strip()
]
OVERPASS_TIMEOUT_SEC = int(os.environ.get("OVERPASS_TIMEOUT_SEC", "40"))
OVERPASS_CACHE_TTL_SEC = int(os.environ.get("OVERPASS_CACHE_TTL_SEC", "120"))
OVERPASS_USER_AGENT = os.environ.get(
    "OVERPASS_USER_AGENT",
    "AccessNav/1.0 (route proxy; contact: accessnav-project)",
)
_overpass_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}


def _load_env_file() -> None:
    env_candidates = [
        Path(__file__).resolve().parents[3] / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    env_path = next((candidate for candidate in env_candidates if candidate.exists()), None)
    if env_path is None:
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()


def _overpass_cache_key(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _get_cached_overpass_payload(query: str) -> Optional[Dict[str, Any]]:
    cache_key = _overpass_cache_key(query)
    entry = _overpass_cache.get(cache_key)
    if entry is None:
        return None
    expires_at, payload = entry
    if time.time() >= expires_at:
        _overpass_cache.pop(cache_key, None)
        return None
    return payload


def _set_cached_overpass_payload(query: str, payload: Dict[str, Any]) -> None:
    cache_key = _overpass_cache_key(query)
    _overpass_cache[cache_key] = (time.time() + OVERPASS_CACHE_TTL_SEC, payload)


def _post_overpass(url: str, query: str) -> Dict[str, Any]:
    body = urlencode({"data": query}).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
            "Accept": "application/json",
            "User-Agent": OVERPASS_USER_AGENT,
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=OVERPASS_TIMEOUT_SEC) as response:
            raw = response.read().decode("utf-8")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Overpass payload shape")
        return payload
    except Exception as exc:
        print(f"[Overpass Proxy] Failed to fetch from {url}: {type(exc).__name__}: {str(exc)[:200]}")
        raise


def _ordered_overpass_mirrors(preferred_url: Optional[str]) -> List[str]:
    if preferred_url and preferred_url in OVERPASS_MIRRORS:
        return [preferred_url, *[url for url in OVERPASS_MIRRORS if url != preferred_url]]
    return OVERPASS_MIRRORS


@app.post("/api/overpass")
async def proxy_overpass(request: OverpassProxyRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Overpass query is required")

    cached = _get_cached_overpass_payload(query)
    if cached is not None:
        return cached

    failures: List[str] = []
    mirrors = _ordered_overpass_mirrors(request.preferred_url)
    print(f"[Overpass Proxy] Attempting {len(mirrors)} mirror(s): {mirrors}")

    for index, mirror in enumerate(mirrors):
        try:
            print(f"[Overpass Proxy] Trying mirror {index + 1}/{len(mirrors)}: {mirror}")
            payload = _post_overpass(mirror, query)
            print(f"[Overpass Proxy] Success with {mirror}")
            _set_cached_overpass_payload(query, payload)
            return payload
        except HTTPError as exc:
            msg = f"{mirror}: HTTP {exc.code}"
            print(f"[Overpass Proxy] {msg}")
            failures.append(msg)
        except URLError as exc:
            msg = f"{mirror}: {str(exc.reason)[:150]}"
            print(f"[Overpass Proxy] {msg}")
            failures.append(msg)
        except Exception as exc:
            msg = f"{mirror}: {type(exc).__name__}: {str(exc)[:150]}"
            print(f"[Overpass Proxy] {msg}")
            failures.append(msg)

        if index < len(mirrors) - 1:
            delay = 0.5 + random.random() * 1.0
            print(f"[Overpass Proxy] Waiting {delay:.1f}s before next mirror...")
            time.sleep(delay)

    error_summary = " | ".join(failures) if failures else "All mirrors failed (no error details)"
    print(f"[Overpass Proxy] All mirrors exhausted. Errors: {error_summary}")
    raise HTTPException(
        status_code=502,
        detail=f"Overpass unavailable after mirror retries: {error_summary}",
    )


def _download_model_from_url(model_url: str, target_path: Path) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    timeout_seconds = int(os.environ.get("MODEL_DOWNLOAD_TIMEOUT_SEC", "300"))

    print(f"Downloading model checkpoint from {model_url} to {target_path}")
    with urlopen(model_url, timeout=timeout_seconds) as response, target_path.open("wb") as output_file:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            output_file.write(chunk)
    print("Model download complete")
    return target_path


def _resolve_model_path() -> Path:
    configured = os.environ.get("MODEL_PATH")
    model_url = os.environ.get("MODEL_URL")

    if configured and Path(configured).exists():
        return Path(configured)

    if model_url:
        if configured:
            target_path = Path(configured)
        else:
            parsed = urlparse(model_url)
            filename = Path(parsed.path).name or "accessnav-model.pt"
            target_path = Path("/tmp") / filename

        if target_path.exists():
            return target_path
        return _download_model_from_url(model_url, target_path)

    if configured:
        return Path(configured)

    candidates = [
        Path(__file__).parent.parent / "experiments" / "unified_v2" / "best.pt",
        Path(__file__).parent.parent / "experiments" / "unified_v1" / "best.pt",
        Path(__file__).parent.parent / "experiments" / "smoke" / "best.pt",
        Path(__file__).parent.parent / "experiments" / "debug_run" / "best.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _get_node_lat_lng(node: dict) -> Optional[tuple[float, float]]:
    if "lat" in node and "lng" in node:
        return float(node["lat"]), float(node["lng"])
    if "y" in node and "x" in node:
        return float(node["y"]), float(node["x"])
    return None


def _haversine_meters(start: tuple[float, float], end: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, start)
    lat2, lon2 = map(math.radians, end)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371000 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _interpolate_lat_lng(start: tuple[float, float], end: tuple[float, float], ratio: float) -> tuple[float, float]:
    return (
        start[0] + (end[0] - start[0]) * ratio,
        start[1] + (end[1] - start[1]) * ratio,
    )


def _bearing_degrees(start: tuple[float, float], end: tuple[float, float]) -> float:
    lat1, lon1 = map(math.radians, start)
    lat2, lon2 = map(math.radians, end)
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360.0) % 360.0


def _sample_edge_points(start: tuple[float, float], end: tuple[float, float]) -> List[tuple[float, float]]:
    distance = _haversine_meters(start, end)
    spacing = max(10.0, float(os.environ.get("GSV_SAMPLE_SPACING_METERS", "35")))
    max_samples = max(1, int(os.environ.get("GSV_MAX_SAMPLES_PER_EDGE", "2")))

    if distance <= spacing:
        return [_interpolate_lat_lng(start, end, 0.5)]

    approx_samples = min(max_samples, max(1, int(distance // spacing)))
    return [
        _interpolate_lat_lng(start, end, (idx + 1) / (approx_samples + 1))
        for idx in range(approx_samples)
    ]


def _gsv_image_url(lat: float, lng: float, heading: float) -> str:
    query = urlencode({
        "size": os.environ.get("GSV_IMAGE_SIZE", "640x640"),
        "location": f"{lat:.6f},{lng:.6f}",
        "heading": f"{heading:.1f}",
        "pitch": os.environ.get("GSV_PITCH", "0"),
        "fov": os.environ.get("GSV_FOV", "90"),
        "key": os.environ["GSV_API_KEY"],
    })
    return f"https://maps.googleapis.com/maps/api/streetview?{query}"


def _gsv_metadata_has_imagery(lat: float, lng: float, heading: float) -> bool:
    query = urlencode({
        "size": os.environ.get("GSV_IMAGE_SIZE", "640x640"),
        "location": f"{lat:.6f},{lng:.6f}",
        "heading": f"{heading:.1f}",
        "pitch": os.environ.get("GSV_PITCH", "0"),
        "fov": os.environ.get("GSV_FOV", "90"),
        "key": os.environ["GSV_API_KEY"],
    })
    metadata_url = f"https://maps.googleapis.com/maps/api/streetview/metadata?{query}"
    with urlopen(metadata_url, timeout=15) as response:
        payload = response.read().decode("utf-8")
    data = yaml.safe_load(payload)
    return str(data.get("status", "")).upper() == "OK"


def _gsv_sources_for_edge(graph: dict, edge: dict) -> tuple[List[str], List[str]]:
    warnings: List[str] = []
    if not os.environ.get("GSV_API_KEY"):
        warnings.append("GSV_API_KEY is not configured; skipping Street View sampling")
        return [], warnings

    nodes = {node["id"]: node for node in graph.get("nodes", [])}
    start_node = nodes.get(edge.get("u"))
    end_node = nodes.get(edge.get("v"))
    if not start_node or not end_node:
        warnings.append(f"Missing node geometry for edge {edge.get('segment_id')}")
        return [], warnings

    start = _get_node_lat_lng(start_node)
    end = _get_node_lat_lng(end_node)
    if not start or not end:
        warnings.append(f"Missing lat/lng coordinates for edge {edge.get('segment_id')}")
        return [], warnings

    heading = _bearing_degrees(start, end)
    sources: List[str] = []
    for lat, lng in _sample_edge_points(start, end):
        try:
            if _gsv_metadata_has_imagery(lat, lng, heading):
                sources.append(_gsv_image_url(lat, lng, heading))
        except Exception as exc:
            warnings.append(f"GSV lookup failed for {edge.get('segment_id')}: {exc}")

    return sources, warnings


def _encode_mask_for_response(mask: torch.Tensor, max_side: int = 96) -> List[List[float]]:
    """Downsample and quantize a probability mask for JSON response payloads."""
    mask_cpu = mask.detach().float().cpu().clamp(0.0, 1.0)
    height, width = mask_cpu.shape
    scale = min(1.0, float(max_side) / float(max(height, width)))
    if scale < 1.0:
        out_h = max(1, int(round(height * scale)))
        out_w = max(1, int(round(width * scale)))
        mask_cpu = torch.nn.functional.interpolate(
            mask_cpu.unsqueeze(0).unsqueeze(0),
            size=(out_h, out_w),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    return [[round(float(value), 3) for value in row] for row in mask_cpu.tolist()]


def _decode_detections(preds: dict, proto: Optional[torch.Tensor], img_size: int, orig_h: int, orig_w: int,
                       conf_thresh: float, iou_thresh: float, topk_per_level: int) -> List[Detection]:
    all_boxes = []
    all_scores = []
    all_classes = []
    all_coeffs = []

    for lvl, pred in preds.items():
        stride = STRIDES[lvl]
        box = pred["box"][0]
        cls_logits = pred["cls"][0]
        coef = pred["coef"][0]
        height, width = box.shape[-2], box.shape[-1]

        ys, xs = torch.meshgrid(
            torch.arange(height, device=box.device),
            torch.arange(width, device=box.device),
            indexing="ij",
        )
        tx, ty, tw, th = box[0], box[1], box[2], box[3]
        # tx, ty are sigmoid-activated in the head (offset within cell, [0,1])
        # tw, th are raw logits — apply exp() to decode into stride-space widths/heights
        cx = (xs + tx).float() * stride
        cy = (ys + ty).float() * stride
        bw = (torch.exp(tw) * stride).clamp(min=1e-3, max=img_size * 4)
        bh = (torch.exp(th) * stride).clamp(min=1e-3, max=img_size * 4)

        cls_scores = torch.sigmoid(cls_logits).view(len(class_names), -1).transpose(0, 1)
        coef_cells = coef.permute(1, 2, 0).reshape(-1, coef.shape[0])
        scores, cls_ids = torch.max(cls_scores, dim=1)
        keep = scores >= conf_thresh
        if keep.sum() == 0:
            continue

        cx = cx.reshape(-1)[keep]
        cy = cy.reshape(-1)[keep]
        bw = bw.reshape(-1)[keep]
        bh = bh.reshape(-1)[keep]
        scores = scores[keep]
        cls_ids = cls_ids[keep]
        coef_cells = coef_cells[keep]

        if scores.numel() > topk_per_level:
            scores, idxs = torch.topk(scores, topk_per_level)
            cx = cx[idxs]
            cy = cy[idxs]
            bw = bw[idxs]
            bh = bh[idxs]
            cls_ids = cls_ids[idxs]
            coef_cells = coef_cells[idxs]

        x1 = (cx - bw / 2).clamp(0, img_size)
        y1 = (cy - bh / 2).clamp(0, img_size)
        x2 = (cx + bw / 2).clamp(0, img_size)
        y2 = (cy + bh / 2).clamp(0, img_size)
        boxes = torch.stack([x1, y1, x2, y2], dim=1)

        all_boxes.append(boxes)
        all_scores.append(scores)
        all_classes.append(cls_ids)
        all_coeffs.append(coef_cells)

    if not all_boxes:
        return []

    boxes = torch.cat(all_boxes, dim=0)
    scores = torch.cat(all_scores, dim=0)
    classes = torch.cat(all_classes, dim=0)
    coeffs = torch.cat(all_coeffs, dim=0)

    # Class-aware NMS without extra dependencies.
    keep_indices = []
    for class_id in torch.unique(classes):
        class_mask = classes == class_id
        cls_boxes = boxes[class_mask]
        cls_scores = scores[class_mask]
        cls_indices = torch.where(class_mask)[0]
        order = torch.argsort(cls_scores, descending=True)

        while order.numel() > 0:
            current = order[0]
            keep_indices.append(cls_indices[current].item())
            if order.numel() == 1:
                break

            current_box = cls_boxes[current]
            other_boxes = cls_boxes[order[1:]]

            xx1 = torch.maximum(current_box[0], other_boxes[:, 0])
            yy1 = torch.maximum(current_box[1], other_boxes[:, 1])
            xx2 = torch.minimum(current_box[2], other_boxes[:, 2])
            yy2 = torch.minimum(current_box[3], other_boxes[:, 3])

            inter_w = (xx2 - xx1).clamp(min=0)
            inter_h = (yy2 - yy1).clamp(min=0)
            inter = inter_w * inter_h
            area_current = (current_box[2] - current_box[0]) * (current_box[3] - current_box[1])
            area_others = (other_boxes[:, 2] - other_boxes[:, 0]) * (other_boxes[:, 3] - other_boxes[:, 1])
            union = area_current + area_others - inter
            iou = inter / (union + 1e-7)
            order = order[1:][iou <= iou_thresh]

    scale = min(img_size / orig_h, img_size / orig_w)
    proto_map = proto[0] if proto is not None and proto.ndim == 4 else None
    has_masks = proto_map is not None and proto_map.shape[0] == coeffs.shape[1]
    # Horizon cutoff: discard detections whose centre is in the top 45% of the
    # image.  In a Street View frame the ground plane (sidewalks, obstacles,
    # surface defects) always lives in the lower half; the upper portion is sky,
    # building facades and tree canopies — common sources of false positives.
    horizon_cutoff = img_size * 0.45
    detections: List[Detection] = []
    for idx in keep_indices:
        x1, y1, x2, y2 = boxes[idx].tolist()
        cy_scaled = (y1 + y2) / 2.0
        if cy_scaled < horizon_cutoff:
            continue  # above horizon — skip
        x1 = max(0.0, min(orig_w, x1 / scale))
        y1 = max(0.0, min(orig_h, y1 / scale))
        x2 = max(0.0, min(orig_w, x2 / scale))
        y2 = max(0.0, min(orig_h, y2 / scale))
        area = max(0.0, (x2 - x1) * (y2 - y1))
        class_name = class_names[int(classes[idx].item())]

        segmentation_mask = None
        if has_masks:
            coef_k = coeffs[idx].float()
            logit_mask = torch.einsum("p,phw->hw", coef_k, proto_map.float()).clamp(-20.0, 20.0)
            prob_mask = torch.sigmoid(logit_mask)
            prob_mask = torch.nn.functional.interpolate(
                prob_mask.unsqueeze(0).unsqueeze(0),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            segmentation_mask = _encode_mask_for_response(prob_mask)

        detections.append(
            Detection(
                class_name=class_name,
                confidence=round(float(scores[idx].item()), 3),
                bbox=[round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                segmentation_mask=segmentation_mask,
                area=round(area, 1),
                width_estimate=round((x2 - x1) / 50.0, 2) if class_name == "sidewalk" else None,
            )
        )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def _run_model_on_rgb_image(
    img_rgb: np.ndarray,
    conf_thresh: float,
    iou_thresh: float,
    topk_per_level: int,
) -> tuple[List[Detection], ImageMetadata]:
    orig_h, orig_w = img_rgb.shape[:2]
    img_resized = preprocess_image(img_rgb, target_size=640)
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)

    detections = _decode_detections(
        outputs["preds"],
        outputs.get("proto"),
        img_size=640,
        orig_h=orig_h,
        orig_w=orig_w,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        topk_per_level=topk_per_level,
    )
    metadata = calculate_metadata(detections, orig_h, orig_w)
    return detections, metadata


def _load_rgb_from_source(source: str) -> np.ndarray:
    parsed = urlparse(source)
    if parsed.scheme in {"http", "https"}:
        with urlopen(source, timeout=15) as response:
            raw = response.read()
    else:
        source_path = Path(source)
        candidates = [
            source_path,
            Path(__file__).parent.parent / source,
            Path(__file__).resolve().parents[2] / source.lstrip("/"),
            Path(__file__).resolve().parents[3] / source.lstrip("/"),
        ]
        resolved = next((candidate for candidate in candidates if candidate.exists()), None)
        if resolved is None:
            raise FileNotFoundError(f"Image source not found: {source}")
        raw = resolved.read_bytes()

    nparr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Invalid image source: {source}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _coordinates_for_path(graph: dict, nodes: List[str]) -> List[List[float]]:
    node_lookup = {node["id"]: node for node in graph.get("nodes", [])}
    coordinates = []
    for node_id in nodes:
        node = node_lookup.get(node_id)
        if not node:
            continue
        if "lat" in node and "lng" in node:
            coordinates.append([float(node["lat"]), float(node["lng"])])
        elif "y" in node and "x" in node:
            coordinates.append([float(node["y"]), float(node["x"])])
    return coordinates


def _path_distance_meters(graph: dict, nodes: List[str]) -> Optional[float]:
    if len(nodes) < 2:
        return 0.0

    node_lookup = {node["id"]: node for node in graph.get("nodes", [])}
    total_meters = 0.0
    for idx in range(len(nodes) - 1):
        current = node_lookup.get(nodes[idx])
        nxt = node_lookup.get(nodes[idx + 1])
        if not current or not nxt:
            return None

        current_lat_lng = _get_node_lat_lng(current)
        next_lat_lng = _get_node_lat_lng(nxt)
        if not current_lat_lng or not next_lat_lng:
            return None

        total_meters += _haversine_meters(current_lat_lng, next_lat_lng)

    return total_meters


def _graph_with_ml_penalties(
    graph: dict,
    analyzed_segments: List[RouteSegmentResult],
    excluded_segments: List[str],
    penalty_lambda: float,
) -> dict:
    if penalty_lambda <= 0:
        return graph

    excluded_set = set(excluded_segments)
    score_by_segment: Dict[str, float] = {}
    for segment in analyzed_segments:
        if segment.segment_id in excluded_set:
            continue
        score_by_segment[segment.segment_id] = max(0.0, min(1.0, float(segment.accessibility_score)))

    if not score_by_segment:
        return graph

    weighted_graph = dict(graph)
    weighted_edges: List[dict] = []
    for edge in graph.get("edges", []):
        edge_copy = dict(edge)
        segment_id = str(edge_copy.get("segment_id") or f"{edge_copy.get('u')}-{edge_copy.get('v')}")
        score = score_by_segment.get(segment_id)
        if score is not None and segment_id not in excluded_set:
            base_weight = float(edge_copy.get("weight", 1.0))
            ml_penalty = 1.0 + penalty_lambda * (1.0 - score)
            edge_copy["weight"] = base_weight * ml_penalty
        weighted_edges.append(edge_copy)

    weighted_graph["edges"] = weighted_edges
    return weighted_graph


def _analyze_graph_segments(graph: dict, conf_thresh: float, iou_thresh: float,
                            topk_per_level: int, preferences: Optional[Dict[str, Any]] = None) -> tuple[List[str], List[RouteSegmentResult], List[str]]:
    excluded_segments: List[str] = []
    analyzed_segments: List[RouteSegmentResult] = []
    warnings: List[str] = []

    for edge in graph.get("edges", []):
        segment_id = str(edge.get("segment_id") or f"{edge.get('u')}-{edge.get('v')}")
        image_sources = edge.get("image_sources") or edge.get("images") or []
        if edge.get("accessible") is False:
            excluded_segments.append(segment_id)
            segment_weight = float(edge.get("weight", 0.0))
            analyzed_segments.append(
                RouteSegmentResult(
                    segment_id=segment_id,
                    accessible=False,
                    accessibility_score=0.0,
                    confidence=1.0,
                    include_in_pathfinding=False,
                    reasons=["Segment marked inaccessible before route planning"],
                    feature_counts={"sidewalk": 0, "curb_ramp": 0, "obstacle": 0, "surface_defect": 0},
                    sidewalk_count=0,
                    curb_ramp_count=0,
                    obstacle_count=0,
                    surface_defect_count=0,
                    images_analyzed=0,
                    segment_weight=segment_weight,
                )
            )
            continue

        if not image_sources:
            auto_sources, auto_warnings = _gsv_sources_for_edge(graph, edge)
            warnings.extend(auto_warnings)
            image_sources = auto_sources
        if not image_sources:
            continue

        segment_detections = []
        coverages = []
        images_analyzed = 0
        for source in image_sources:
            try:
                rgb = _load_rgb_from_source(str(source))
                detections, metadata = _run_model_on_rgb_image(rgb, conf_thresh, iou_thresh, topk_per_level)
                segment_detections.extend([det.model_dump() for det in detections])
                coverages.append(metadata.sidewalk_coverage)
                images_analyzed += 1
            except Exception as exc:
                warnings.append(f"Skipped {segment_id} image '{source}': {exc}")

        if images_analyzed == 0:
            warnings.append(f"No usable imagery for segment {segment_id}; leaving it eligible")
            continue

        image_metadata = {
            "sidewalk_coverage": round(sum(coverages) / len(coverages), 3) if coverages else 0.0,
        }
        assessment = assess_segment_accessibility(
            segment_id=segment_id,
            detections=segment_detections,
            image_metadata=image_metadata,
            preferences=preferences,
        )
        segment_weight = float(edge.get("weight", 0.0))
        analyzed_segments.append(
            RouteSegmentResult(
                segment_id=assessment.segment_id,
                accessible=assessment.accessible,
                accessibility_score=assessment.accessibility_score,
                confidence=assessment.confidence,
                include_in_pathfinding=assessment.include_in_pathfinding,
                reasons=assessment.reasons,
                feature_counts=assessment.feature_counts,
                sidewalk_count=int(assessment.feature_counts.get("sidewalk", 0)),
                curb_ramp_count=int(assessment.feature_counts.get("curb_ramp", 0)),
                obstacle_count=int(assessment.feature_counts.get("obstacle", 0)),
                surface_defect_count=int(assessment.feature_counts.get("surface_defect", 0)),
                images_analyzed=images_analyzed,
                segment_weight=segment_weight,
            )
        )
        if not assessment.include_in_pathfinding:
            excluded_segments.append(segment_id)

    return excluded_segments, analyzed_segments, warnings

@app.on_event("startup")
async def load_model():
    """Load YOLOv8 model on startup"""
    global model, device, model_status
    
    try:
        requested_device = os.environ.get("DEVICE")
        if requested_device:
            device = torch.device(requested_device)
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        config_path = Path(__file__).parent.parent / "config" / "yolov8_sidewalk.yaml"
        with config_path.open("r", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        
        model = YOLOSegModel(cfg["model"], num_classes=len(cfg["data"]["names"]))
        
        checkpoint_path = _resolve_model_path()
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        print(f"Loaded checkpoint from {checkpoint_path}")
        
        model.to(device)
        model.eval()
        model_status = {
            "loaded": True,
            "checkpoint": str(checkpoint_path),
            "error": None,
        }
        print("Model loaded successfully!")
    except Exception as e:
        model = None
        model_status = {
            "loaded": False,
            "checkpoint": None,
            "error": str(e),
        }
        print(f"Error loading model: {e}")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "model_loaded": model_status["loaded"],
        "device": str(device),
        "checkpoint": model_status["checkpoint"],
        "error": model_status["error"],
        "version": "1.0.0"
    }

@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)):
    """
    Analyze a Street View image for accessibility features.
    
    Returns detected sidewalks, obstacles, curb ramps, and surface defects.
    """
    if model is None:
        raise HTTPException(status_code=503, detail=model_status["error"] or "Model not loaded")
    
    try:
        start_time = time.time()
        conf_thresh = float(os.environ.get("CONF_THRESH", "0.25"))
        iou_thresh = float(os.environ.get("IOU_THRESH", "0.45"))
        topk_per_level = int(os.environ.get("TOPK_PER_LEVEL", "50"))
        
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        detections, metadata = _run_model_on_rgb_image(
            img_rgb,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            topk_per_level=topk_per_level,
        )

        processing_time = (time.time() - start_time) * 1000

        return AnalysisResponse(
            detections=detections,
            image_metadata=metadata,
            processing_time_ms=round(processing_time, 2)
        )
    except Exception as e:
        error_detail = f"Processing error: {type(e).__name__}: {str(e)}"
        print(error_detail)
        raise HTTPException(status_code=500, detail=error_detail[:500])


@app.post("/api/assess-segment", response_model=SegmentAssessmentResponse)
async def assess_segment(request: SegmentAssessmentRequest):
    """Assess whether a segment should be included in accessible pathfinding."""
    assessment = assess_segment_accessibility(
        segment_id=request.segment_id,
        detections=[d.model_dump() for d in request.detections],
        image_metadata=request.image_metadata.model_dump() if request.image_metadata else None,
    )

    return SegmentAssessmentResponse(**assessment.__dict__)


@app.post("/api/route", response_model=RouteResponse)
async def compute_route(request: RouteRequest):
    """Compute shortest accessible path on a provided graph structure.

    If image_sources are provided on edges, the model analyzes them first and excludes
    segments assessed as inaccessible before running Dijkstra.
    """
    excluded_segments = list(request.excluded_segments or [])
    analyzed_segments: List[RouteSegmentResult] = []
    warnings: List[str] = []

    if request.analyze_segments:
        if model is None:
            warnings.append("Model not loaded; route computed without segment filtering")
        else:
            conf_thresh = float(os.environ.get("CONF_THRESH", "0.25"))
            iou_thresh = float(os.environ.get("IOU_THRESH", "0.45"))
            topk_per_level = int(os.environ.get("TOPK_PER_LEVEL", "50"))
            extra_excluded, analyzed_segments, warnings = _analyze_graph_segments(
                request.graph,
                conf_thresh,
                iou_thresh,
                topk_per_level,
                request.preferences,
            )
            excluded_segments.extend(extra_excluded)

    # Deduplicate while keeping stable order.
    excluded_segments = list(dict.fromkeys(excluded_segments))

    penalty_lambda = float(os.environ.get("ML_SOFT_PENALTY_LAMBDA", "1.0"))
    penalized_graph = _graph_with_ml_penalties(
        request.graph,
        analyzed_segments,
        excluded_segments,
        penalty_lambda=penalty_lambda,
    )
    result = compute_shortest_path(penalized_graph, request.source, request.target, excluded_segments=excluded_segments)
    if result is None:
        raise HTTPException(
            status_code=404,
            detail={
                "message": "No route found with given constraints",
                "excluded_segments": excluded_segments,
                "warnings": warnings,
            },
        )
    nodes, total = result
    estimated_meters = _path_distance_meters(request.graph, nodes)
    if estimated_meters is None:
        estimated_meters = total
    return RouteResponse(
        nodes=nodes,
        total_weight=total,
        estimated_meters=estimated_meters,
        coordinates=_coordinates_for_path(request.graph, nodes),
        excluded_segments=excluded_segments,
        analyzed_segments=analyzed_segments,
        warnings=warnings,
    )


@app.post("/api/client-log")
async def client_log(request: ClientLogRequest):
    """Development helper: print frontend browser logs in the backend terminal."""
    level = str(request.level or "info").upper()
    path = request.path or "-"
    stamp = request.timestamp or "-"
    print(f"[ClientLog][{level}] {stamp} {path} :: {request.message}")
    return {"ok": True}

def preprocess_image(img: np.ndarray, target_size: int = 640) -> np.ndarray:
    """Resize and pad image to target size"""
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    nh, nw = int(h * scale), int(w * scale)
    
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    
    return canvas

def calculate_metadata(detections: List[Detection], img_h: int, img_w: int) -> ImageMetadata:
    """Calculate image-level metadata from detections"""
    total_pixels = img_h * img_w
    sidewalk_pixels = 0
    num_obstacles = 0
    num_ramps = 0
    num_defects = 0
    
    for det in detections:
        if det.class_name == "sidewalk" and det.area:
            sidewalk_pixels += det.area
        elif det.class_name == "obstacle":
            num_obstacles += 1
        elif det.class_name == "curb_ramp":
            num_ramps += 1
        elif det.class_name == "surface_defect":
            num_defects += 1
    
    sidewalk_coverage = sidewalk_pixels / total_pixels if total_pixels > 0 else 0.0
    
    return ImageMetadata(
        width=img_w,
        height=img_h,
        sidewalk_coverage=round(sidewalk_coverage, 3),
        num_obstacles=num_obstacles,
        num_ramps=num_ramps,
        num_defects=num_defects
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="debug")
