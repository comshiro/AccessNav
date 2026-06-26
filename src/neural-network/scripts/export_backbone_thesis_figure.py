import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.yolo import YOLOSegModel
from config.yolov8_sidewalk import load_config


def preprocess_like_pipeline(image_path: Path, imgsz: int = 640):
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # For thesis readability, avoid padding artifacts and match visualise_pipeline behavior.
    resized = cv2.resize(img_rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
    return resized, tensor.unsqueeze(0)


def _normalize_2d(arr: np.ndarray) -> np.ndarray:
    mn = float(arr.min())
    mx = float(arr.max())
    return (arr - mn) / (mx - mn + 1e-7)


def select_representative_channels(feat: torch.Tensor, k: int = 4) -> list[int]:
    """
    Pick channels with strongest spatial variation (proxy for informative structure).
    feat: (1, C, H, W)
    """
    x = feat[0].detach().cpu().float()  # (C, H, W)
    c = x.shape[0]
    if c <= k:
        return list(range(c))

    flat = x.view(c, -1)
    var_score = flat.var(dim=1)

    # Penalize channels dominated by border artifacts and reward richer textures.
    scores = []
    for i in range(c):
        ch = x[i].numpy()
        chn = _normalize_2d(ch)

        h, w = chn.shape
        bh = max(1, h // 16)
        bw = max(1, w // 16)
        border = np.concatenate(
            [
                chn[:bh, :].ravel(),
                chn[-bh:, :].ravel(),
                chn[:, :bw].ravel(),
                chn[:, -bw:].ravel(),
            ]
        )
        interior = chn[bh:h - bh, bw:w - bw]
        if interior.size == 0:
            interior = chn

        border_mean = float(border.mean())
        interior_mean = float(interior.mean())
        border_ratio = border_mean / (interior_mean + 1e-7)

        hist, _ = np.histogram(chn, bins=16, range=(0.0, 1.0), density=True)
        hist = hist + 1e-8
        hist = hist / hist.sum()
        entropy = float(-(hist * np.log(hist)).sum())

        score = float(var_score[i].item()) * entropy / (1.0 + max(0.0, border_ratio - 1.0))
        scores.append(score)

    score_tensor = torch.tensor(scores)
    idx = torch.topk(score_tensor, k=min(k, c), largest=True).indices.tolist()
    idx.sort()
    return idx


def draw_stage_channels(ax, feat: torch.Tensor, stage_name: str, stride: int, k: int = 4):
    """Render k representative channels as a 2x2 montage inside one panel."""
    x = feat[0].detach().cpu().float()  # (C, H, W)
    h, w = x.shape[1], x.shape[2]
    indices = select_representative_channels(feat, k=k)

    tiles = []
    for i in indices:
        ch = x[i].numpy()
        tiles.append(_normalize_2d(ch))

    while len(tiles) < 4:
        tiles.append(np.zeros((h, w), dtype=np.float32))

    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bot = np.concatenate([tiles[2], tiles[3]], axis=1)
    mosaic = np.concatenate([top, bot], axis=0)

    ax.imshow(mosaic, cmap="magma", interpolation="nearest")
    ax.set_title(
        f"{stage_name} (stride {stride}, {h}x{w})\\n"
        f"channels: {indices[0]}, {indices[1]}, {indices[2]}, {indices[3]}",
        fontsize=9,
    )
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out-dir", default="visualisations/thesis_backbone")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    cfg_path = Path(__file__).resolve().parents[1] / "config" / "yolov8_sidewalk.yaml"
    model_cfg = load_config(str(cfg_path))
    model = YOLOSegModel(model_cfg, num_classes=4)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state)
    model.to(device).eval()

    input_canvas, x = preprocess_like_pipeline(Path(args.image), imgsz=args.imgsz)
    x = x.to(device)

    with torch.no_grad():
        p3, p4, p5, p6 = model.backbone(x)

    fig = plt.figure(figsize=(13, 11), constrained_layout=True)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.15, 1.0, 1.0])

    ax_input = fig.add_subplot(gs[0, :])
    ax_input.imshow(input_canvas)
    ax_input.set_title("Input image (preprocessed to 640x640)", fontsize=11)
    ax_input.axis("off")

    ax_p3 = fig.add_subplot(gs[1, 0])
    ax_p4 = fig.add_subplot(gs[1, 1])
    ax_p5 = fig.add_subplot(gs[2, 0])
    ax_p6 = fig.add_subplot(gs[2, 1])

    draw_stage_channels(ax_p3, p3, "P3", stride=8, k=4)
    draw_stage_channels(ax_p4, p4, "P4", stride=16, k=4)
    draw_stage_channels(ax_p5, p5, "P5", stride=32, k=4)
    draw_stage_channels(ax_p6, p6, "P6", stride=64, k=4)

    fig.suptitle(
        "Backbone Feature Representations: Input -> P3/P4 -> P5/P6",
        fontsize=13,
        fontweight="bold",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "thesis_backbone_channels.png"
    svg_path = out_dir / "thesis_backbone_channels.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
