from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, xy, w, h, text, fc="#F8FAFC", ec="#1F2937", fs=8.5, lw=1.2):
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, color="#111827")
    return box


def add_arrow(ax, p1, p2, color="#334155", lw=1.4, ms=10):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(arr)
    return arr


def cr(x, y, w, h):
    return (x + w, y + h / 2)


def cl(x, y, w, h):
    return (x, y + h / 2)


def ct(x, y, w, h):
    return (x + w / 2, y + h)


def cb(x, y, w, h):
    return (x + w / 2, y)


def main():
    fig, ax = plt.subplots(figsize=(17, 9), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 20)
    ax.axis("off")

    ax.text(
        0.6,
        19.1,
        "AccessNav ProtoNet and Mask Generation Pipeline (implementation-specific)",
        fontsize=13,
        fontweight="bold",
        color="#111827",
    )

    # Top lane: prototype generation from N3
    n3 = (1.0, 13.8)
    pw, ph = 4.8, 1.4
    add_box(ax, n3, pw, ph, "N3 from neck\n(1,256,80,80)", fc="#ECFEFF", ec="#0E7490")

    proto_net = (7.2, 13.8)
    add_box(ax, proto_net, 6.5, 1.4, "ProtoNet\nConv -> Conv -> 1x1", fc="#FCE7F3", ec="#BE185D")

    proto = (15.2, 13.8)
    add_box(ax, proto, 7.2, 1.4, "Prototype tensor\nProto: (1,32,128,128)", fc="#FDF2F8", ec="#9D174D")

    add_arrow(ax, cr(*n3, pw, ph), cl(*proto_net, 6.5, 1.4), color="#0E7490")
    add_arrow(ax, cr(*proto_net, 6.5, 1.4), cl(*proto, 7.2, 1.4), color="#9D174D")

    # Bottom lane: coefficients from detection head outputs
    p3 = (1.0, 7.4)
    p4 = (1.0, 5.4)
    p5 = (1.0, 3.4)
    p6 = (1.0, 1.4)
    lw_box, lh_box = 6.2, 1.2

    add_box(ax, p3, lw_box, lh_box, "P3 head output\ncoef:(1,32,80,80)", fc="#EEF2FF", ec="#4338CA", fs=8)
    add_box(ax, p4, lw_box, lh_box, "P4 head output\ncoef:(1,32,40,40)", fc="#EEF2FF", ec="#4338CA", fs=8)
    add_box(ax, p5, lw_box, lh_box, "P5 head output\ncoef:(1,32,20,20)", fc="#EEF2FF", ec="#4338CA", fs=8)
    add_box(ax, p6, lw_box, lh_box, "P6 head output\ncoef:(1,32,10,10)", fc="#EEF2FF", ec="#4338CA", fs=8)

    gather = (9.0, 4.2)
    add_box(ax, gather, 6.6, 2.0, "Decode gather\nconcat coeffs across levels\ncoeffs:(N,32)", fc="#FEF3C7", ec="#B45309")

    for b in [p3, p4, p5, p6]:
        add_arrow(ax, cr(*b, lw_box, lh_box), cl(*gather, 6.6, 2.0), color="#4338CA")

    select = (17.0, 4.2)
    add_box(ax, select, 5.8, 2.0, "Select detection i\ncoef_k = coeffs[i]\n(32,)", fc="#FFEDD5", ec="#9A3412")
    add_arrow(ax, cr(*gather, 6.6, 2.0), cl(*select, 5.8, 2.0), color="#9A3412")

    # Reconstruction
    einsum = (24.0, 8.0)
    add_box(
        ax,
        einsum,
        8.8,
        2.0,
        "Linear combination (einsum)\nlogit_mask = einsum('p,phw->hw', coef_k, Proto[0])\n(128,128)",
        fc="#DCFCE7",
        ec="#166534",
        fs=8,
    )

    add_arrow(ax, cr(*select, 5.8, 2.0), cl(*einsum, 8.8, 2.0), color="#166534")
    add_arrow(ax, cb(*proto, 7.2, 1.4), ct(*einsum, 8.8, 2.0), color="#166534")

    sigmoid = (24.0, 5.2)
    add_box(ax, sigmoid, 8.8, 1.6, "Sigmoid\nprob_mask = sigmoid(logit_mask)", fc="#ECFCCB", ec="#3F6212", fs=8.2)
    add_arrow(ax, cb(*einsum, 8.8, 2.0), ct(*sigmoid, 8.8, 1.6), color="#3F6212")

    resize = (24.0, 2.8)
    add_box(ax, resize, 8.8, 1.6, "Resize to original image\nbilinear interpolate", fc="#E0F2FE", ec="#0369A1", fs=8.2)
    add_arrow(ax, cb(*sigmoid, 8.8, 1.6), ct(*resize, 8.8, 1.6), color="#0369A1")

    out = (24.0, 0.6)
    add_box(ax, out, 8.8, 1.6, "Final instance mask\nencoded for response", fc="#F1F5F9", ec="#334155", fs=8.2)
    add_arrow(ax, cb(*resize, 8.8, 1.6), ct(*out, 8.8, 1.6), color="#334155")

    ax.text(1.0, 16.3, "Prototype branch (once per image)", fontsize=10, color="#9D174D", fontweight="bold")
    ax.text(1.0, 9.1, "Detection coefficients branch (per candidate detection)", fontsize=10, color="#4338CA", fontweight="bold")

    out_dir = Path("visualisations/thesis_protonet")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "protonet_mask_pipeline_impl.svg"
    png_path = out_dir / "protonet_mask_pipeline_impl.png"

    fig.savefig(svg_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
