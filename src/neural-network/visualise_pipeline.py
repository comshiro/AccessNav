"""
visualise_pipeline.py
---------------------
Shows how an input image is transformed at every stage of the network:
  Backbone (P3, P4, P5, P6) → Neck (N3, N4, N5, N6) → Head outputs → Proto masks

Usage:
    python visualise_pipeline.py --checkpoint experiments/unified_v1/best.pt --image path/to/image.jpg
    python visualise_pipeline.py --checkpoint experiments/unified_v1/best.pt  # uses a random noise image
"""

import argparse
import sys
import os
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")           # headless — saves files instead of opening windows
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from models.yolo import YOLOSegModel
from models.backbone import CSPBackbone
from models.neck import FPNPAN
from models.head import DetectionHead, ProtoNet
from config.yolov8_sidewalk import load_config

# ── helpers ───────────────────────────────────────────────────────────────────

CLASS_NAMES = ["sidewalk", "obstacle", "curb_ramp", "surface_defect"]
CLASS_COLOURS = ["#2196F3", "#F44336", "#4CAF50", "#FF9800"]


def load_image(path: str, imgsz: int = 640) -> torch.Tensor:
    """Load and normalise a real image to (1,3,H,W) float32 in [0,1]."""
    import cv2
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (imgsz, imgsz))
    t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return t.unsqueeze(0)   # (1,3,H,W)


def random_image(imgsz: int = 640) -> torch.Tensor:
    """Create a random RGB image — useful when no real image is available."""
    return torch.rand(1, 3, imgsz, imgsz)


def mean_channel_grid(feat: torch.Tensor, max_maps: int = 16):
    """
    Return a grid image (H, grid_W) showing up to max_maps channels of a
    feature map, each normalised to [0,1] for display.
    feat: (1, C, H, W)
    """
    feat = feat[0].detach().cpu().float()   # (C, H, W)
    C = feat.shape[0]
    n = min(C, max_maps)
    rows = []
    for i in range(n):
        ch = feat[i]
        mn, mx = ch.min(), ch.max()
        ch = (ch - mn) / (mx - mn + 1e-7)
        rows.append(ch.numpy())
    # tile horizontally
    return np.concatenate(rows, axis=1)   # (H, n*W)


def activation_mean(feat: torch.Tensor) -> np.ndarray:
    """
    Compute mean activation across all channels → (H, W) heatmap in [0,1].
    feat: (1, C, H, W)
    """
    h = feat[0].detach().cpu().float().mean(0)
    mn, mx = h.min(), h.max()
    return ((h - mn) / (mx - mn + 1e-7)).numpy()


# ── hook infrastructure ───────────────────────────────────────────────────────

class FeatureCapture:
    """Attach forward hooks to named submodules and collect their outputs."""

    def __init__(self):
        self.captures: dict[str, torch.Tensor] = {}
        self._hooks = []

    def register(self, module: nn.Module, name: str):
        def _hook(mod, inp, out):
            # Some modules return lists (e.g. head)
            if isinstance(out, (list, tuple)):
                self.captures[name] = out
            else:
                self.captures[name] = out.detach()
        self._hooks.append(module.register_forward_hook(_hook))

    def remove_all(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ── per-stage visualisation functions ────────────────────────────────────────

def vis_input(img_tensor: torch.Tensor, out_dir: Path):
    """Save the input image."""
    img = img_tensor[0].permute(1, 2, 0).cpu().numpy()
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(img)
    ax.set_title("Input image  (640×640 RGB)", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_dir / "00_input.png", dpi=150)
    plt.close(fig)
    print("  [saved] 00_input.png")


def vis_backbone(captures: dict, out_dir: Path):
    """4 panels: mean activation heatmap for P3, P4, P5, P6."""
    levels = [("backbone_p3", "P3  stride 8  (80×80)"),
              ("backbone_p4", "P4  stride 16 (40×40)"),
              ("backbone_p5", "P5  stride 32 (20×20)"),
              ("backbone_p6", "P6  stride 64 (10×10)")]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Backbone — mean activation per feature map", fontsize=12, fontweight="bold")

    for ax, (key, title) in zip(axes, levels):
        if key not in captures:
            ax.set_visible(False)
            continue
        hmap = activation_mean(captures[key].unsqueeze(0) if captures[key].dim() == 3 else captures[key])
        im = ax.imshow(hmap, cmap="viridis", interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "01_backbone_heatmaps.png", dpi=150)
    plt.close(fig)
    print("  [saved] 01_backbone_heatmaps.png")

    # Also show individual channels for P3 (most spatially detailed)
    if "backbone_p3" in captures:
        feat = captures["backbone_p3"]
        if feat.dim() == 3:
            feat = feat.unsqueeze(0)
        grid = mean_channel_grid(feat, max_maps=16)
        fig2, ax2 = plt.subplots(figsize=(18, 3))
        ax2.imshow(grid, cmap="magma", interpolation="nearest")
        ax2.set_title("Backbone P3 — first 16 individual channels (each normalised to [0,1])", fontsize=10)
        ax2.axis("off")
        fig2.tight_layout()
        fig2.savefig(out_dir / "02_backbone_p3_channels.png", dpi=150)
        plt.close(fig2)
        print("  [saved] 02_backbone_p3_channels.png")


def vis_neck(captures: dict, out_dir: Path):
    """Mean activation heatmaps for neck outputs N3′, N4″, N5″, N6″."""
    levels = [("neck_n3", "N3′  (P3 refined)  80×80"),
              ("neck_n4", "N4″  (P4 refined)  40×40"),
              ("neck_n5", "N5″  (P5 refined)  20×20"),
              ("neck_n6", "N6″  (P6 refined)  10×10")]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    fig.suptitle("Neck (FPN+PAN) — mean activation per level", fontsize=12, fontweight="bold")

    for ax, (key, title) in zip(axes, levels):
        if key not in captures:
            ax.set_visible(False)
            continue
        feat = captures[key]
        if feat.dim() == 3:
            feat = feat.unsqueeze(0)
        hmap = activation_mean(feat)
        im = ax.imshow(hmap, cmap="plasma", interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "03_neck_heatmaps.png", dpi=150)
    plt.close(fig)
    print("  [saved] 03_neck_heatmaps.png")


def vis_proto(captures: dict, out_dir: Path):
    """Show 32 prototype masks produced by ProtoNet."""
    if "proto" not in captures:
        print("  [skip] proto not captured")
        return

    proto = captures["proto"]   # (1, 32, 128, 128)
    if isinstance(proto, (list, tuple)):
        proto = proto[0]
    proto = proto[0].detach().cpu().float()   # (32, 128, 128)

    fig, axes = plt.subplots(4, 8, figsize=(20, 10))
    fig.suptitle("ProtoNet — 32 prototype mask bases  (128×128 each)", fontsize=12, fontweight="bold")

    for i, ax in enumerate(axes.flat):
        if i >= 32:
            ax.set_visible(False)
            continue
        ch = proto[i]
        mn, mx = ch.min(), ch.max()
        ch = (ch - mn) / (mx - mn + 1e-7)
        ax.imshow(ch.numpy(), cmap="RdBu_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"proto {i}", fontsize=7)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_dir / "04_proto_masks.png", dpi=120)
    plt.close(fig)
    print("  [saved] 04_proto_masks.png")


def vis_head(captures: dict, out_dir: Path):
    """
    For each detection level show three heatmaps:
      - Max class confidence per cell
      - Predicted class ID per cell (argmax)
      - Mean coefficient magnitude per cell
    """
    head_outputs = captures.get("head")   # list of dicts: [{box,cls,coef}, ...]
    if head_outputs is None:
        print("  [skip] head not captured")
        return

    level_names = ["P3 (80×80)", "P4 (40×40)", "P5 (20×20)", "P6 (10×10)"]
    n_levels = len(head_outputs)

    fig = plt.figure(figsize=(18, 4 * n_levels))
    fig.suptitle("Detection Head — per-cell predictions", fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(n_levels, 3, figure=fig, hspace=0.45, wspace=0.3)

    cmap_conf = "hot"
    cmap_cls  = matplotlib.colors.ListedColormap(CLASS_COLOURS)
    cmap_coef = "cividis"

    for row, (pred_dict, lvl_name) in enumerate(zip(head_outputs, level_names)):
        cls_logits = pred_dict["cls"][0].detach().cpu().float()   # (C, H, W)
        coef_map   = pred_dict["coef"][0].detach().cpu().float()  # (P, H, W)

        probs = torch.sigmoid(cls_logits)                          # (C, H, W)
        max_conf, argmax_cls = probs.max(dim=0)                    # (H, W) each
        coef_mag = coef_map.abs().mean(dim=0)                      # (H, W)

        # Panel 1 — max confidence
        ax1 = fig.add_subplot(gs[row, 0])
        im1 = ax1.imshow(max_conf.numpy(), cmap=cmap_conf, vmin=0, vmax=1, interpolation="nearest")
        ax1.set_title(f"{lvl_name} — max class confidence", fontsize=9)
        ax1.axis("off")
        plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

        # Panel 2 — predicted class ID
        ax2 = fig.add_subplot(gs[row, 1])
        im2 = ax2.imshow(argmax_cls.numpy(), cmap=cmap_cls, vmin=-0.5, vmax=3.5, interpolation="nearest")
        ax2.set_title(f"{lvl_name} — predicted class (argmax)", fontsize=9)
        ax2.axis("off")
        cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, ticks=[0, 1, 2, 3])
        cbar2.ax.set_yticklabels(CLASS_NAMES, fontsize=7)

        # Panel 3 — mean coef magnitude
        ax3 = fig.add_subplot(gs[row, 2])
        mn, mx = coef_mag.min(), coef_mag.max()
        coef_norm = (coef_mag - mn) / (mx - mn + 1e-7)
        im3 = ax3.imshow(coef_norm.numpy(), cmap=cmap_coef, interpolation="nearest")
        ax3.set_title(f"{lvl_name} — mean mask-coef magnitude", fontsize=9)
        ax3.axis("off")
        plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    fig.savefig(out_dir / "05_head_predictions.png", dpi=130)
    plt.close(fig)
    print("  [saved] 05_head_predictions.png")


def vis_channel_stats(captures: dict, out_dir: Path):
    """Bar chart: mean absolute activation per stage (single summary figure)."""
    stage_order = [
        ("backbone_p3", "Backbone P3"),
        ("backbone_p4", "Backbone P4"),
        ("backbone_p5", "Backbone P5"),
        ("backbone_p6", "Backbone P6"),
        ("neck_n3",     "Neck N3"),
        ("neck_n4",     "Neck N4"),
        ("neck_n5",     "Neck N5"),
        ("neck_n6",     "Neck N6"),
    ]
    names, means, stds = [], [], []
    for key, label in stage_order:
        if key not in captures:
            continue
        feat = captures[key]
        if isinstance(feat, torch.Tensor):
            if feat.dim() == 3:
                feat = feat.unsqueeze(0)
            v = feat.detach().cpu().float().abs()
            names.append(label)
            means.append(v.mean().item())
            stds.append(v.std().item())

    if not names:
        return

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12, 4))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#2196F3"] * 4 + ["#4CAF50"] * 4, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Mean |activation|")
    ax.set_title("Activation magnitude across pipeline stages", fontsize=11, fontweight="bold")
    ax.legend(handles=[
        matplotlib.patches.Patch(color="#2196F3", label="Backbone"),
        matplotlib.patches.Patch(color="#4CAF50", label="Neck"),
    ])
    fig.tight_layout()
    fig.savefig(out_dir / "06_activation_stats.png", dpi=150)
    plt.close(fig)
    print("  [saved] 06_activation_stats.png")


# ── main ──────────────────────────────────────────────────────────────────────

def build_model(checkpoint_path: str, device: torch.device) -> YOLOSegModel:
    cfg_path = Path(__file__).parent / "config" / "yolov8_sidewalk.yaml"
    model_cfg = load_config(str(cfg_path))
    num_classes = len(CLASS_NAMES)
    model = YOLOSegModel(model_cfg, num_classes=num_classes)

    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("No checkpoint — using random weights")

    model.to(device).eval()
    return model


def register_hooks(model: YOLOSegModel, cap: FeatureCapture):
    """Hook into backbone stages, neck outputs, head, and protonet."""

    # Backbone — hook each stage's output
    cap.register(model.backbone.stage3,  "backbone_p3")
    cap.register(model.backbone.stage4,  "backbone_p4")
    cap.register(model.backbone.stage5,  "backbone_p5")
    cap.register(model.backbone.down6,   "backbone_p6")

    # Neck — hook the final C2f blocks that produce the refined features
    cap.register(model.neck.c2f_p3,  "neck_n3")    # P3' (top-down end)
    cap.register(model.neck.c2f_n4,  "neck_n4")    # P4''
    cap.register(model.neck.c2f_n5,  "neck_n5")    # P5''
    cap.register(model.neck.c2f_n6,  "neck_n6")    # P6''

    # Head — full list output
    cap.register(model.head,      "head")
    cap.register(model.protonet,  "proto")


def main():
    ap = argparse.ArgumentParser(description="Visualise AccessNav YOLOSeg pipeline stages")
    ap.add_argument("--checkpoint", default="", help="Path to .pt checkpoint (optional)")
    ap.add_argument("--image",      default="", help="Path to input image (optional; random if omitted)")
    ap.add_argument("--imgsz",      type=int, default=640)
    ap.add_argument("--out-dir",    default="visualisations", help="Directory to save output images")
    ap.add_argument("--device",     default="cpu", help="cpu or cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load model ───────────────────────────────────────────────────────────
    model = build_model(args.checkpoint, device)

    # ── prepare image ────────────────────────────────────────────────────────
    if args.image:
        img = load_image(args.image, args.imgsz).to(device)
    else:
        print("No image provided — using random noise input")
        img = random_image(args.imgsz).to(device)

    # ── register hooks ───────────────────────────────────────────────────────
    cap = FeatureCapture()
    register_hooks(model, cap)

    # ── forward pass ─────────────────────────────────────────────────────────
    print("\nRunning forward pass...")
    with torch.no_grad():
        _ = model(img)
    cap.remove_all()

    print(f"\nCaptured stages: {list(cap.captures.keys())}")
    print(f"\nSaving visualisations to: {out_dir.resolve()}\n")

    # ── visualise each stage ─────────────────────────────────────────────────
    vis_input(img.cpu(), out_dir)
    vis_backbone(cap.captures, out_dir)
    vis_neck(cap.captures, out_dir)
    vis_proto(cap.captures, out_dir)
    vis_head(cap.captures, out_dir)
    vis_channel_stats(cap.captures, out_dir)

    print(f"\nDone. Open the '{out_dir}' folder to see all images.")


if __name__ == "__main__":
    main()
