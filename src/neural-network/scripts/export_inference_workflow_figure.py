from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, xy, w, h, text, fc="#F8FAFC", ec="#1F2937", fs=8.6):
    patch = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color="#111827")


def add_arrow(ax, p1, p2, color="#334155"):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.5,
        color=color,
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(arr)


def cr(x, y, w, h):
    return (x + w, y + h / 2)


def cl(x, y, w, h):
    return (x, y + h / 2)


def main():
    fig, ax = plt.subplots(figsize=(19, 6), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 44)
    ax.set_ylim(0, 12)
    ax.axis("off")

    ax.text(
        0.8,
        11.1,
        "AccessNav API Inference Workflow (implementation-specific)",
        fontsize=13,
        fontweight="bold",
        color="#111827",
    )

    w, h = 4.7, 3.0
    x0, y = 0.8, 4.0

    steps = [
        ("Model outputs\nP3-P6 dict: {box, cls, coef}\n+ proto", "#E0F2FE", "#0369A1"),
        ("Aggregate P3-P6\nflatten per-cell predictions\nconcat across levels", "#ECFEFF", "#0E7490"),
        ("Decode boxes\ncx=(x+tx)*stride\nbw=exp(tw)*stride", "#FEF3C7", "#B45309"),
        ("Confidence\nscore=max(sigmoid(class logits))\n(no objectness branch)", "#FFEDD5", "#9A3412"),
        ("Thresholding\nkeep: score >= CONF_THRESH", "#FCE7F3", "#BE185D"),
        ("Top-K per level\nif > TOPK_PER_LEVEL\nthen torch.topk", "#F3E8FF", "#7E22CE"),
        ("Class-aware NMS\nrun per class\nIoU <= IOU_THRESH", "#DCFCE7", "#166534"),
        ("Mask reconstruction\nlogit=einsum(coef_k, proto)\nmask=sigmoid(logit)", "#ECFCCB", "#3F6212"),
        ("Resize + API response\nbilinear to HxW\nencode + JSON output", "#E2E8F0", "#475569"),
    ]

    boxes = []
    gap = 0.35
    for i, (label, fc, ec) in enumerate(steps):
        x = x0 + i * (w + gap)
        boxes.append((x, y, w, h))
        add_box(ax, (x, y), w, h, label, fc=fc, ec=ec)

    for i in range(len(boxes) - 1):
        add_arrow(ax, cr(*boxes[i]), cl(*boxes[i + 1]))

    ax.text(1.1, 1.2, "Env-configured defaults in API: CONF_THRESH=0.25, IOU_THRESH=0.45, TOPK_PER_LEVEL=50", fontsize=9, color="#374151")

    out_dir = Path("visualisations/thesis_training_inference")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "inference_workflow_impl.svg"
    png_path = out_dir / "inference_workflow_impl.png"

    fig.savefig(svg_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
