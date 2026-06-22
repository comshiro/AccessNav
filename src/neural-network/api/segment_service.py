"""Segment accessibility scoring for AccessNav path filtering."""

from dataclasses import dataclass
from typing import Dict, List, Optional


ACCESSIBLE_THRESHOLD = 0.65
CRITICAL_CLASSES = {"obstacle", "surface_defect"}
SUPPORT_CLASSES = {"sidewalk", "curb_ramp"}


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


def assess_segment_accessibility(
    segment_id: str,
    detections: List[Dict],
    image_metadata: Optional[Dict] = None,
) -> SegmentAccessibilityAssessment:
    """Score a segment from neural-network detections and decide if it should be traversed."""
    image_metadata = image_metadata or {}

    feature_counts = {
        "sidewalk": 0,
        "curb_ramp": 0,
        "obstacle": 0,
        "surface_defect": 0,
    }

    sidewalk_confidence = 0.0
    curb_ramp_confidence = 0.0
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

    sidewalk_coverage = float(image_metadata.get("sidewalk_coverage", 0.0) or 0.0)

    # NOTE: obstacle and surface_defect counts are currently unreliable — the
    # model generalises "obstacle" to parked cars, walls, and general street
    # furniture at a ~50% false-positive rate.  Until the model is retrained
    # with hard-negative examples those classes are excluded from the
    # accessibility decision and score.  Only positive evidence (sidewalk
    # presence and curb ramps) drives the decision.
    score = min(1.0,
        sidewalk_confidence * 0.5
        + min(sidewalk_coverage, 1.0) * 0.3
        + curb_ramp_confidence * 0.2
    )

    has_traversable_surface = sidewalk_confidence > 0.35 or sidewalk_coverage > 0.15

    if feature_counts["sidewalk"] > 0:
        reasons.append("Sidewalk surface detected")
    else:
        reasons.append("No sidewalk surface detected")

    if feature_counts["curb_ramp"] > 0:
        reasons.append("Curb ramp detected")

    if not has_traversable_surface:
        accessible = False
        reasons.append("No traversable surface detected")
    else:
        accessible = score >= ACCESSIBLE_THRESHOLD or (
            feature_counts["sidewalk"] > 0 and feature_counts["curb_ramp"] > 0
        )

    include_in_pathfinding = accessible
    confidence = max(sidewalk_confidence, curb_ramp_confidence)

    return SegmentAccessibilityAssessment(
        segment_id=segment_id,
        accessible=accessible,
        accessibility_score=round(score, 3),
        confidence=round(confidence, 3),
        include_in_pathfinding=include_in_pathfinding,
        reasons=reasons,
        feature_counts=feature_counts,
    )