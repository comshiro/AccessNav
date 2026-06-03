"""
visualize.py - Run inference with a trained checkpoint and draw bboxes + masks on an image.

Usage:
    python visualize.py --checkpoint experiments/unified_v1/best.pt --image path/to/image.jpg
    python visualize.py --checkpoint experiments/unified_v1/best.pt --image path/to/image.jpg --conf 0.3 --out result.jpg
"""

import argparse
import yaml
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from models.yolo import YOLOSegModel
from utils.loss import bbox_decode, box_cxcywh_to_xyxy

# ── colours per class ────────────────────────────────────────────────────────
CLASS_COLORS = {
    "sidewalk":       (100, 220, 100),   # green
    "obstacle":       (50,  50,  220),   # red (BGR)
    "curb_ramp":      (220, 180, 50),    # blue-ish
    "surface_defect": (50,  200, 220),   # yellow
}
DEFAULT_COLOR = (200, 200, 200)

STRIDES = {"P3": 8, "P4": 16, "P5": 32, "P6": 64}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    ap.add_argument("--image",      required=True, help="Path to input image")
    ap.add_argument("--cfg",        default="config/yolov8_sidewalk.yaml")
    ap.add_argument("--imgsz",      type=int,   default=640)
    ap.add_argument("--conf",       type=float, default=0.25, help="Confidence threshold")
    ap.add_argument("--iou",        type=float, default=0.45, help="NMS IoU threshold")
    ap.add_argument("--out",        default="",  help="Output image path (default: <image>_pred.jpg)")
    ap.add_argument("--device",     default="cuda:0")
    ap.add_argument("--no-mask",    action="store_true", help="Skip mask overlay")
    return ap.parse_args()


# ── helpers ───────────────────────────────────────────────────────────────────

def load_model(cfg_path, checkpoint_path, num_classes, device):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    model = YOLOSegModel(cfg["model"], num_classes)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')}, loss={ckpt.get('loss', '?'):.4f}")
    return model


def preprocess(img_bgr, imgsz):
    """Letterbox-resize to imgsz×imgsz, return float tensor (1,3,H,W) and scale info."""
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    canvas[:nh, :nw] = resized
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).float() / 255.0
    tensor = tensor.unsqueeze(0)   # (1,3,H,W)
    return tensor, scale, nh, nw


def nms(boxes, scores, iou_thresh):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = x1[order[1:]].clamp(min=x1[i].item())
        yy1 = y1[order[1:]].clamp(min=y1[i].item())
        xx2 = x2[order[1:]].clamp(max=x2[i].item())
        yy2 = y2[order[1:]].clamp(max=y2[i].item())
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-7)
        order = order[1:][iou <= iou_thresh]
    return keep


def decode_level(pred_dict, level_name, imgsz, conf_thresh, device):
    """Decode one FPN level into (boxes_xyxy, scores, class_ids, coefs)."""
    stride = STRIDES[level_name]
    box_map  = pred_dict["box"]   # (1, 4, H, W)
    cls_map  = pred_dict["cls"]   # (1, C, H, W)
    coef_map = pred_dict["coef"]  # (1, P, H, W)

    B, C, H, W = cls_map.shape
    # Confidence: max sigmoid over classes
    cls_sig = torch.sigmoid(cls_map[0])               # (C, H, W)
    conf, cls_ids = cls_sig.max(dim=0)                 # (H, W) each

    mask = conf > conf_thresh
    if mask.sum() == 0:
        return None

    y_idx, x_idx = mask.nonzero(as_tuple=True)        # grid cell indices
    b_idx = torch.zeros_like(y_idx)

    tbox_raw = box_map[0, :, y_idx, x_idx].T          # (K, 4)
    decoded = bbox_decode(tbox_raw, x_idx, y_idx, stride, H, W, device, is_prediction=True)
    boxes_xyxy = box_cxcywh_to_xyxy(decoded)

    # Clip to image
    boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2].clamp(0, imgsz)
    boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2].clamp(0, imgsz)

    scores   = conf[y_idx, x_idx]
    class_ids = cls_ids[y_idx, x_idx]
    coefs = coef_map[0, :, y_idx, x_idx].T            # (K, P)

    return boxes_xyxy, scores, class_ids, coefs


def decode_all_levels(preds, proto, imgsz, conf_thresh, iou_thresh, class_names, device, draw_mask):
    """Collect detections from all FPN levels, run NMS, return list of dicts."""
    all_boxes, all_scores, all_cls, all_coefs = [], [], [], []

    for lvl in ["P3", "P4", "P5", "P6"]:
        result = decode_level(preds[lvl], lvl, imgsz, conf_thresh, device)
        if result is None:
            continue
        boxes, scores, cls_ids, coefs = result
        all_boxes.append(boxes)
        all_scores.append(scores)
        all_cls.append(cls_ids)
        all_coefs.append(coefs)

    if not all_boxes:
        return []

    all_boxes  = torch.cat(all_boxes)
    all_scores = torch.cat(all_scores)
    all_cls    = torch.cat(all_cls)
    all_coefs  = torch.cat(all_coefs)

    keep = nms(all_boxes, all_scores, iou_thresh)

    detections = []
    proto_f32 = proto[0].float()   # (P, Hp, Wp)
    Hp, Wp = proto_f32.shape[-2:]

    for i in keep:
        x1, y1, x2, y2 = all_boxes[i].tolist()
        score = all_scores[i].item()
        cls_id = all_cls[i].item()
        coef = all_coefs[i].float()   # (P,)
        name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)

        seg_mask = None
        if draw_mask:
            logit_mask = torch.einsum("p,phw->hw", coef, proto_f32).clamp(-20., 20.)
            soft_mask = torch.sigmoid(logit_mask).cpu().numpy()   # (Hp, Wp)
            # Scale proto mask to imgsz
            seg_mask = cv2.resize(soft_mask, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            # Crop to bbox region
            seg_mask_crop = np.zeros((imgsz, imgsz), dtype=np.float32)
            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(imgsz, int(x2)), min(imgsz, int(y2))
            seg_mask_crop[iy1:iy2, ix1:ix2] = seg_mask[iy1:iy2, ix1:ix2]
            seg_mask = seg_mask_crop

        detections.append({
            "bbox": (x1, y1, x2, y2),
            "score": score,
            "class_id": cls_id,
            "class_name": name,
            "mask": seg_mask,
        })

    return detections


def draw_detections(img_bgr, detections, scale, orig_h, orig_w):
    """Draw bboxes and semi-transparent masks on the *original-size* image."""
    result = img_bgr.copy()
    overlay = result.copy()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        # Map from model-input coords back to original image coords
        x1o = int(x1 / scale)
        y1o = int(y1 / scale)
        x2o = int(x2 / scale)
        y2o = int(y2 / scale)
        x1o, y1o = max(0, x1o), max(0, y1o)
        x2o, y2o = min(orig_w, x2o), min(orig_h, y2o)

        color = CLASS_COLORS.get(det["class_name"], DEFAULT_COLOR)
        label = f"{det['class_name']} {det['score']:.2f}"

        # Mask overlay
        if det["mask"] is not None:
            mask_full = cv2.resize(det["mask"], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            bin_mask = (mask_full > 0.5).astype(np.uint8)
            for c in range(3):
                overlay[:, :, c] = np.where(bin_mask == 1,
                    np.clip(overlay[:, :, c].astype(int) * 0.5 + color[c] * 0.5, 0, 255).astype(np.uint8),
                    overlay[:, :, c])

        # Bounding box
        cv2.rectangle(result, (x1o, y1o), (x2o, y2o), color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(result, (x1o, y1o - th - 6), (x1o + tw + 4, y1o), color, -1)
        cv2.putText(result, label, (x1o + 2, y1o - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    # Blend mask overlay
    result = cv2.addWeighted(overlay, 0.35, result, 0.65, 0)
    return result


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    with open(args.cfg) as f:
        cfg = yaml.safe_load(f)
    class_names = cfg["data"]["names"]
    num_classes  = len(class_names)

    model = load_model(args.cfg, args.checkpoint, num_classes, device)

    # Load image
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    orig_h, orig_w = img_bgr.shape[:2]
    print(f"Image: {orig_w}×{orig_h}")

    # Preprocess
    tensor, scale, nh, nw = preprocess(img_bgr, args.imgsz)
    tensor = tensor.to(device)

    # Inference
    with torch.no_grad():
        outputs = model(tensor)

    preds = outputs["preds"]
    proto = outputs["proto"]    # (1, P, Hp, Wp)

    # Decode & NMS
    detections = decode_all_levels(
        preds, proto, args.imgsz,
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        class_names=class_names,
        device=device,
        draw_mask=not args.no_mask
    )

    print(f"Detections: {len(detections)}")
    for d in detections:
        print(f"  {d['class_name']:16s}  conf={d['score']:.3f}  "
              f"bbox=[{d['bbox'][0]:.0f},{d['bbox'][1]:.0f},{d['bbox'][2]:.0f},{d['bbox'][3]:.0f}]")

    # Draw
    result = draw_detections(img_bgr, detections, scale, orig_h, orig_w)

    # Save
    out_path = args.out or str(Path(args.image).with_suffix("")) + "_pred.jpg"
    cv2.imwrite(out_path, result)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
