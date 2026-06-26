"""Segment accessibility scoring for AccessNav path filtering."""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional


ACCESSIBLE_THRESHOLD = 0.65
CRITICAL_CLASSES = {"obstacle", "surface_defect"}
SUPPORT_CLASSES = {"sidewalk", "curb_ramp"}

DEFAULT_SCORE_WEIGHTS = {
    "sidewalk_confidence": 0.5,
    "sidewalk_coverage": 0.3,
    "curb_ramp_confidence": 0.2,
    "critical_penalty": 1.0,
}

OBSTACLE_PENALTY_PER_DETECTION = float(os.environ.get("OBSTACLE_PENALTY_PER_DETECTION", "0.04"))
SURFACE_DEFECT_PENALTY_PER_DETECTION = float(os.environ.get("SURFACE_DEFECT_PENALTY_PER_DETECTION", "0.06"))
CRITICAL_PENALTY_CAP = float(os.environ.get("CRITICAL_PENALTY_CAP", "0.45"))


@dataclass
class SegmentAccessibilityAssessment:
    """Decision and score for one map segment."""

    segment_id: str
    accessible: bool
    accessibility_score: float
    confidence: float
    include_in_pathfinding: bool
    reasons: List[str]
    feature_counts: Dict[str, int]


def _resolve_score_weights(preferences: Optional[Dict] = None) -> Dict[str, float]:
    resolved = dict(DEFAULT_SCORE_WEIGHTS)
    preferences = preferences or {}

    explicit_weights = (
        preferences.get("segment_score_weights")
        or preferences.get("segmentScoreWeights")
        or {}
    )
    for key, value in explicit_weights.items():
        if key in resolved:
            try:
                resolved[key] = max(0.0, float(value))
            except (TypeError, ValueError):
                continue

    if preferences.get("stepFreeOnly") or preferences.get("avoidStairs"):
        resolved["curb_ramp_confidence"] = max(resolved["curb_ramp_confidence"], 0.4)
    elif preferences.get("preferRamps"):
        resolved["curb_ramp_confidence"] = max(resolved["curb_ramp_confidence"], 0.25)

    penalty_weight = preferences.get("critical_penalty_weight")
    if penalty_weight is None:
        penalty_weight = preferences.get("criticalPenaltyWeight")
    if penalty_weight is not None:
        try:
            resolved["critical_penalty"] = max(0.0, float(penalty_weight))
        except (TypeError, ValueError):
            pass

    return resolved


def assess_segment_accessibility(
    segment_id: str,
    detections: List[Dict],
    image_metadata: Optional[Dict] = None,
    preferences: Optional[Dict] = None,
) -> SegmentAccessibilityAssessment:
    """Score a segment from neural-network detections and decide if it should be traversed."""
    image_metadata = image_metadata or {}
    score_weights = _resolve_score_weights(preferences)

    feature_counts = {
        "sidewalk": 0,
        "curb_ramp": 0,
        "obstacle": 0,
        "surface_defect": 0,
    }

    sidewalk_confidence = 0.0
    curb_ramp_confidence = 0.0
    obstacle_confidence = 0.0
    surface_defect_confidence = 0.0
    reasons: List[str] = []

    for detection in detections:
        class_name = str(detection.get("class_name", "")).lower()
        confidence = float(detection.get("confidence", 0.0))

        if class_name in feature_counts:
            feature_counts[class_name] += 1

        if class_name == "sidewalk":
            sidewalk_confidence = max(sidewalk_confidence, confidence)
        elif class_name == "curb_ramp":
            curb_ramp_confidence = max(curb_ramp_confidence, confidence)
        elif class_name == "obstacle":
            obstacle_confidence = max(obstacle_confidence, confidence)
        elif class_name == "surface_defect":
            surface_defect_confidence = max(surface_defect_confidence, confidence)

    sidewalk_coverage = float(image_metadata.get("sidewalk_coverage", 0.0) or 0.0)

    # Keep obstacle-related penalties conservative and confidence-weighted to
    # reduce impact from known false positives while still incorporating risk.
    obstacle_penalty = (
        feature_counts["obstacle"]
        * OBSTACLE_PENALTY_PER_DETECTION
        * max(0.25, obstacle_confidence)
    )
    surface_defect_penalty = (
        feature_counts["surface_defect"]
        * SURFACE_DEFECT_PENALTY_PER_DETECTION
        * max(0.25, surface_defect_confidence)
    )
    critical_penalty = min(CRITICAL_PENALTY_CAP, obstacle_penalty + surface_defect_penalty)

    # Final score includes positive accessibility evidence minus obstacle risk.
    # The weights are preference-aware, but the score still stays in [0, 1].
    base_score = max(0.0, min(1.0,
        sidewalk_confidence * score_weights["sidewalk_confidence"]
        + min(sidewalk_coverage, 1.0) * score_weights["sidewalk_coverage"]
        + curb_ramp_confidence * score_weights["curb_ramp_confidence"]
        - critical_penalty * score_weights["critical_penalty"]
    ))
    score = base_score

    has_traversable_surface = sidewalk_confidence > 0.35 or sidewalk_coverage > 0.15

    if feature_counts["sidewalk"] > 0:
        reasons.append("Sidewalk surface detected")
    else:
        reasons.append("No sidewalk surface detected")

    if feature_counts["curb_ramp"] > 0:
        reasons.append("Curb ramp detected")

    if feature_counts["obstacle"] > 0:
        reasons.append(f"Detected {feature_counts['obstacle']} obstacle(s)")

    if feature_counts["surface_defect"] > 0:
        reasons.append(f"Detected {feature_counts['surface_defect']} surface defect(s)")

    if not has_traversable_surface:
        accessible = False
        reasons.append("No traversable surface detected")
    else:
        accessible = score >= ACCESSIBLE_THRESHOLD or (
            feature_counts["sidewalk"] > 0 and feature_counts["curb_ramp"] > 0
            and score >= (ACCESSIBLE_THRESHOLD - 0.15)
        )

    if critical_penalty > 0:
        reasons.append(f"Applied obstacle risk penalty: {critical_penalty:.3f}")

    include_in_pathfinding = accessible
    confidence = max(sidewalk_confidence, curb_ramp_confidence, obstacle_confidence, surface_defect_confidence)

    return SegmentAccessibilityAssessment(
        segment_id=segment_id,
        accessible=accessible,
        accessibility_score=round(score, 3),
        confidence=round(confidence, 3),
        include_in_pathfinding=include_in_pathfinding,
        reasons=reasons,
        feature_counts=feature_counts,
    )