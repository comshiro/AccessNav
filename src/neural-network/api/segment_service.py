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
    obstacle_penalty = 0.0
    defect_penalty = 0.0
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
            obstacle_penalty += confidence * 0.35
            reasons.append("Obstacle detected on the segment")
        elif class_name == "surface_defect":
            defect_penalty += confidence * 0.25
            reasons.append("Surface defect detected on the segment")

    sidewalk_coverage = float(image_metadata.get("sidewalk_coverage", 0.0) or 0.0)

    base_score = 0.0
    base_score += sidewalk_confidence * 0.45
    base_score += curb_ramp_confidence * 0.25
    base_score += min(sidewalk_coverage, 1.0) * 0.3
    base_score -= obstacle_penalty
    base_score -= defect_penalty

    if feature_counts["sidewalk"] > 0:
        reasons.append("Sidewalk surface detected")
    else:
        reasons.append("No sidewalk surface detected")

    if feature_counts["curb_ramp"] > 0:
        reasons.append("Curb ramp detected")

    score = max(0.0, min(1.0, base_score))

    if feature_counts["obstacle"] > 0:
        accessible = False
        reasons.append("Blocked by an obstacle")
    elif feature_counts["surface_defect"] > 0 and score < ACCESSIBLE_THRESHOLD:
        accessible = False
        reasons.append("Surface condition is too poor for safe travel")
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