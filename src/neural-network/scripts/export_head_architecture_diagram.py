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
    fig, ax = plt.subplots(figsize=(17, 10), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 36)
    ax.set_ylim(0, 20)
    ax.axis("off")

    ax.text(
        0.6,
        19.1,
        "AccessNav Detection Head + Proto Mask Reconstruction (implementation-specific)",
        fontsize=13,
        fontweight="bold",
        color="#111827",
    )

    # Neck outputs
    nw, nh = 4.2, 1.3
    n3 = (1.0, 3.0)
    n4 = (1.0, 6.0)
    n5 = (1.0, 9.0)
    n6 = (1.0, 12.0)

    add_box(ax, n3, nw, nh, "N3\n(1,256,80,80)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, n4, nw, nh, "N4\n(1,256,40,40)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, n5, nw, nh, "N5\n(1,256,20,20)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, n6, nw, nh, "N6\n(1,256,10,10)", fc="#ECFEFF", ec="#0E7490")
    ax.text(1.0, 14.2, "Neck outputs", fontsize=10, color="#0E7490", fontweight="bold")

    # Per-level shared stem + branches
    sw, sh = 4.2, 1.1
    bw, bh = 5.1, 1.1

    s3 = (7.2, 3.1)
    s4 = (7.2, 6.1)
    s5 = (7.2, 9.1)
    s6 = (7.2, 12.1)

    for s in [s3, s4, s5, s6]:
        add_box(ax, s, sw, sh, "Stem Conv 3x3", fc="#F1F5F9", ec="#475569", fs=8)

    b3 = (13.2, 3.1)
    b4 = (13.2, 6.1)
    b5 = (13.2, 9.1)
    b6 = (13.2, 12.1)

    c3 = (19.0, 3.1)
    c4 = (19.0, 6.1)
    c5 = (19.0, 9.1)
    c6 = (19.0, 12.1)

    k3 = (24.8, 3.1)
    k4 = (24.8, 6.1)
    k5 = (24.8, 9.1)
    k6 = (24.8, 12.1)

    box_label = "Box branch\n1x1 -> 4\n(tx,ty,tw,th)"
    cls_label = "Class branch\n1x1 -> 4\n(logits)"
    coef_label = "Coeff branch\n1x1 -> 32\n(mask coeffs)"

    for p in [b3, b4, b5, b6]:
        add_box(ax, p, bw, bh, box_label, fc="#FFEDD5", ec="#9A3412", fs=7.7)
    for p in [c3, c4, c5, c6]:
        add_box(ax, p, bw, bh, cls_label, fc="#EDE9FE", ec="#6D28D9", fs=7.7)
    for p in [k3, k4, k5, k6]:
        add_box(ax, p, bw, bh, coef_label, fc="#FCE7F3", ec="#BE185D", fs=7.7)

    # Connections from neck -> stem -> branches
    for n, s, b, c, k in [
        (n3, s3, b3, c3, k3),
        (n4, s4, b4, c4, k4),
        (n5, s5, b5, c5, k5),
        (n6, s6, b6, c6, k6),
    ]:
        add_arrow(ax, cr(*n, nw, nh), cl(*s, sw, sh), color="#0369A1")
        add_arrow(ax, cr(*s, sw, sh), cl(*b, bw, bh), color="#9A3412")
        add_arrow(ax, cr(*s, sw, sh), cl(*c, bw, bh), color="#6D28D9")
        add_arrow(ax, cr(*s, sw, sh), cl(*k, bw, bh), color="#BE185D")

    # Per-level prediction tensors
    tw, th = 5.4, 1.2
    p3 = (31.0, 3.05)
    p4 = (31.0, 6.05)
    p5 = (31.0, 9.05)
    p6 = (31.0, 12.05)

    pred_label = "Pred level\nbox:(1,4,H,W)\ncls:(1,4,H,W)\ncoef:(1,32,H,W)"
    for p in [p3, p4, p5, p6]:
        add_box(ax, p, tw, th, pred_label, fc="#DCFCE7", ec="#166534", fs=7.3)

    for b, c, k, p in [(b3, c3, k3, p3), (b4, c4, k4, p4), (b5, c5, k5, p5), (b6, c6, k6, p6)]:
        add_arrow(ax, cr(*b, bw, bh), cl(*p, tw, th), color="#166534")
        add_arrow(ax, cr(*c, bw, bh), cl(*p, tw, th), color="#166534")
        add_arrow(ax, cr(*k, bw, bh), cl(*p, tw, th), color="#166534")

    # Combined decode and note: no objectness
    d = (13.2, 15.6)
    dw, dh = 10.6, 1.5
    add_box(
        ax,
        d,
        dw,
        dh,
        "Combine levels P3..P6 for decoding\nconfidence = max(sigmoid(class logits)); no separate objectness branch",
        fc="#FEF3C7",
        ec="#B45309",
        fs=8,
    )

    for p in [p3, p4, p5, p6]:
        add_arrow(ax, ct(*p, tw, th), cb(*d, dw, dh), color="#B45309")

    # ProtoNet path
    proto_in = (7.2, 0.8)
    pw, ph = 5.2, 1.2
    add_box(ax, proto_in, pw, ph, "ProtoNet input\nN3 (1,256,80,80)", fc="#FDF2F8", ec="#9D174D", fs=8)
    add_arrow(ax, cr(*n3, nw, nh), cl(*proto_in, pw, ph), color="#9D174D")

    proto = (13.7, 0.8)
    add_box(ax, proto, 6.0, 1.2, "ProtoNet\nprototypes: (1,32,128,128)", fc="#FDF2F8", ec="#9D174D", fs=8)
    add_arrow(ax, cr(*proto_in, pw, ph), cl(*proto, 6.0, 1.2), color="#9D174D")

    coef_pick = (21.0, 0.8)
    add_box(ax, coef_pick, 6.2, 1.2, "Select detection coeff\ncoef_k: (32,)", fc="#FCE7F3", ec="#BE185D", fs=8)
    # from any level coeff outputs conceptually
    add_arrow(ax, cb(*k3, bw, bh), ct(*coef_pick, 6.2, 1.2), color="#BE185D")

    mm = (28.0, 0.8)
    add_box(ax, mm, 6.6, 1.2, "Mask reconstruction\nM = sigmoid(sum_p coef_k[p]*Proto[p])", fc="#EEF2FF", ec="#4338CA", fs=7.8)
    add_arrow(ax, cr(*proto, 6.0, 1.2), cl(*mm, 6.6, 1.2), color="#4338CA")
    add_arrow(ax, cr(*coef_pick, 6.2, 1.2), cl(*mm, 6.6, 1.2), color="#4338CA")

    ax.text(13.2, 17.6, "Detection head branches (repeated independently at N3-N6)", fontsize=10, color="#111827", fontweight="bold")

    out_dir = Path("visualisations/thesis_head")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "head_architecture_impl.svg"
    png_path = out_dir / "head_architecture_impl.png"

    fig.savefig(svg_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
