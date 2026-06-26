from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def add_box(ax, xy, w, h, text, fc="#F7FAFC", ec="#1F2937", fs=9, lw=1.2):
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


def add_arrow(ax, p1, p2, color="#334155", style="-|>", lw=1.4, ms=10):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(arr)
    return arr


def center_right(x, y, w, h):
    return (x + w, y + h / 2)


def center_left(x, y, w, h):
    return (x, y + h / 2)


def center_top(x, y, w, h):
    return (x + w / 2, y + h)


def center_bottom(x, y, w, h):
    return (x + w / 2, y)


def main():
    fig, ax = plt.subplots(figsize=(16, 9), facecolor="white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 34)
    ax.set_ylim(0, 18)
    ax.axis("off")

    # Left: backbone features P3-P6
    bw, bh = 3.8, 1.3
    p3 = (1.0, 3.0)
    p4 = (1.0, 6.0)
    p5 = (1.0, 9.0)
    p6 = (1.0, 12.0)

    add_box(ax, p3, bw, bh, "P3\n(80x80, 128c)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, p4, bw, bh, "P4\n(40x40, 256c)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, p5, bw, bh, "P5\n(20x20, 512c)", fc="#ECFEFF", ec="#0E7490")
    add_box(ax, p6, bw, bh, "P6\n(10x10, 512c)", fc="#ECFEFF", ec="#0E7490")
    ax.text(1.0, 14.1, "Backbone outputs", fontsize=10, color="#0E7490", fontweight="bold")

    # Reduce 1x1 to neck out_channels (oc=256)
    rw, rh = 3.1, 1.0
    r3 = (6.0, 3.15)
    r4 = (6.0, 6.15)
    r5 = (6.0, 9.15)
    r6 = (6.0, 12.15)

    add_box(ax, r3, rw, rh, "Reduce 1x1\n-> 256c", fc="#F1F5F9", ec="#334155", fs=8)
    add_box(ax, r4, rw, rh, "Reduce 1x1\n-> 256c", fc="#F1F5F9", ec="#334155", fs=8)
    add_box(ax, r5, rw, rh, "Reduce 1x1\n-> 256c", fc="#F1F5F9", ec="#334155", fs=8)
    add_box(ax, r6, rw, rh, "Reduce 1x1\n-> 256c", fc="#F1F5F9", ec="#334155", fs=8)

    for src, dst in [(p3, r3), (p4, r4), (p5, r5), (p6, r6)]:
        add_arrow(ax, center_right(*src, bw, bh), center_left(*dst, rw, rh), color="#0369A1")

    # Top-down FPN path
    fw, fh = 4.3, 1.2
    f5 = (11.0, 9.0)
    f4 = (11.0, 6.0)
    f3 = (11.0, 3.0)

    add_box(ax, f5, fw, fh, "Concat(Upsample(P6r), P5r)\nC2f -> P5u", fc="#FEF9C3", ec="#A16207", fs=8)
    add_box(ax, f4, fw, fh, "Concat(Upsample(P5u), P4r)\nC2f -> P4u", fc="#FEF9C3", ec="#A16207", fs=8)
    add_box(ax, f3, fw, fh, "Concat(Upsample(P4u), P3r)\nC2f -> P3u", fc="#FEF9C3", ec="#A16207", fs=8)
    ax.text(11.0, 14.1, "Top-down FPN", fontsize=10, color="#A16207", fontweight="bold")

    # Connections into FPN blocks
    add_arrow(ax, center_right(*r6, rw, rh), center_top(*f5, fw, fh), color="#A16207")
    add_arrow(ax, center_right(*r5, rw, rh), center_left(*f5, fw, fh), color="#A16207")

    add_arrow(ax, center_bottom(*f5, fw, fh), center_top(*f4, fw, fh), color="#A16207")
    ax.text(13.5, 8.15, "Upsample x2", fontsize=8, color="#92400E", ha="center")
    add_arrow(ax, center_right(*r4, rw, rh), center_left(*f4, fw, fh), color="#A16207")

    add_arrow(ax, center_bottom(*f4, fw, fh), center_top(*f3, fw, fh), color="#A16207")
    ax.text(13.5, 5.15, "Upsample x2", fontsize=8, color="#92400E", ha="center")
    add_arrow(ax, center_right(*r3, rw, rh), center_left(*f3, fw, fh), color="#A16207")

    # Bottom-up PAN path
    pw, ph = 4.4, 1.2
    n4 = (18.2, 6.0)
    n5 = (18.2, 9.0)
    n6 = (18.2, 12.0)
    n3_out = (18.2, 3.0)

    add_box(ax, n3_out, pw, ph, "N3 = P3u", fc="#DCFCE7", ec="#166534", fs=8)
    add_box(ax, n4, pw, ph, "Concat(Down(P3u), P4u)\nC2f -> N4", fc="#DCFCE7", ec="#166534", fs=8)
    add_box(ax, n5, pw, ph, "Concat(Down(N4), P5u)\nC2f -> N5", fc="#DCFCE7", ec="#166534", fs=8)
    add_box(ax, n6, pw, ph, "Concat(Down(N5), P6r)\nC2f -> N6", fc="#DCFCE7", ec="#166534", fs=8)
    ax.text(18.2, 14.1, "Bottom-up PAN", fontsize=10, color="#166534", fontweight="bold")

    # FPN outputs to PAN
    add_arrow(ax, center_right(*f3, fw, fh), center_left(*n3_out, pw, ph), color="#166534")
    add_arrow(ax, center_bottom(*n3_out, pw, ph), center_top(*n4, pw, ph), color="#166534")
    ax.text(20.4, 5.2, "Downsample x2", fontsize=8, color="#14532D", ha="center")
    add_arrow(ax, center_right(*f4, fw, fh), center_left(*n4, pw, ph), color="#166534")

    add_arrow(ax, center_bottom(*n4, pw, ph), center_top(*n5, pw, ph), color="#166534")
    ax.text(20.4, 8.2, "Downsample x2", fontsize=8, color="#14532D", ha="center")
    add_arrow(ax, center_right(*f5, fw, fh), center_left(*n5, pw, ph), color="#166534")

    add_arrow(ax, center_bottom(*n5, pw, ph), center_top(*n6, pw, ph), color="#166534")
    ax.text(20.4, 11.2, "Downsample x2", fontsize=8, color="#14532D", ha="center")
    add_arrow(ax, center_right(*r6, rw, rh), center_left(*n6, pw, ph), color="#166534")

    # Outputs to head and protonet
    ow, oh = 5.8, 1.2
    head = (25.5, 8.0)
    proto = (25.5, 3.0)
    add_box(ax, head, ow, oh, "Detection Head\ninputs: [N3, N4, N5, N6]", fc="#EDE9FE", ec="#6D28D9", fs=8)
    add_box(ax, proto, ow, oh, "ProtoNet\ninput: N3", fc="#FCE7F3", ec="#BE185D", fs=8)

    add_arrow(ax, center_right(*n3_out, pw, ph), center_left(*head, ow, oh), color="#6D28D9")
    add_arrow(ax, center_right(*n4, pw, ph), center_left(*head, ow, oh), color="#6D28D9")
    add_arrow(ax, center_right(*n5, pw, ph), center_left(*head, ow, oh), color="#6D28D9")
    add_arrow(ax, center_right(*n6, pw, ph), center_left(*head, ow, oh), color="#6D28D9")
    add_arrow(ax, center_right(*n3_out, pw, ph), center_left(*proto, ow, oh), color="#BE185D")

    ax.text(
        0.5,
        17.2,
        "AccessNav Neck (FPNPAN) from implementation: reduce -> top-down FPN fusion -> bottom-up PAN aggregation",
        fontsize=12,
        fontweight="bold",
        color="#111827",
    )

    out_dir = Path("visualisations/thesis_neck")
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "neck_architecture_impl.svg"
    png_path = out_dir / "neck_architecture_impl.png"

    fig.savefig(svg_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved {svg_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
