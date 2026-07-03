"""Regenerate fig1_workflow.png as a polished icon-based process diagram.

Rounded pastel cards, circular icon badges, a colored divider under each
title, and arrow connectors -- matching the cleaner workflow design.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Arc, Circle, Ellipse, FancyArrowPatch,
                                FancyBboxPatch, Polygon, Rectangle)

OUT = Path(__file__).resolve().parents[1] / "elsevier_cas_manuscript" / "figs" / "fig1_workflow.png"

W, H = 2000.0, 720.0
plt.rcParams["font.family"] = "DejaVu Sans"

STEPS = [
    {"title": "Data ingestion", "body": "Citrine MPEA dataset\n1545 records\nproperties, phase,\nprocessing metadata",
     "fill": "#EEF2FC", "edge": "#9DB2E0", "ibg": "#D6E0F7", "ifg": "#2E3B6B", "icon": "database"},
    {"title": "Descriptor\nengineering", "body": "element fractions\nweighted atomic statistics\nentropy, size mismatch\nphase/process/test",
     "fill": "#ECF6EC", "edge": "#A6CFA6", "ibg": "#D6EBD6", "ifg": "#3B7A3B", "icon": "calc"},
    {"title": "Validation design", "body": "random vs alloy-family\ngrouped splits\n20 repeated seeds\nLOFO case study",
     "fill": "#FEF7E6", "edge": "#E4C877", "ibg": "#FAEAC0", "ifg": "#B9871E", "icon": "shuffle"},
    {"title": "Model training", "body": "Ridge, RF, ExtraTrees,\nHistGB, XGBoost,\nLightGBM, Voting\n2 descriptor variants",
     "fill": "#F2ECFB", "edge": "#C3AEE6", "ibg": "#E4D8F5", "ifg": "#6A4CA5", "icon": "monitor"},
    {"title": "XAI + conformal\nuncertainty", "body": "SHAP attribution\nsplit-conformal intervals\ncalibration curves",
     "fill": "#E7F6F6", "edge": "#93CFCF", "ibg": "#CFEBEB", "ifg": "#2E8080", "icon": "shield"},
    {"title": "Screening &\ndesign guidance", "body": "composition-only model\nconfidence-ranked\ncandidate alloys",
     "fill": "#FCEDED", "edge": "#E7A9A9", "ibg": "#F7D6D6", "ifg": "#C0504D", "icon": "target"},
]


def icon(ax, kind, cx, cy, s, col):
    lw = 2.6
    if kind == "database":
        w, h = 1.5 * s, 0.42 * s
        ax.add_patch(Rectangle((cx - w / 2, cy - 0.55 * s), w, 1.1 * s, facecolor=col, edgecolor="none", zorder=5))
        ax.add_patch(Ellipse((cx, cy - 0.55 * s), w, h, facecolor=col, edgecolor="none", zorder=5))
        ax.add_patch(Ellipse((cx, cy + 0.55 * s), w, h, facecolor=col, edgecolor="none", zorder=6))
        for dy in (0.18 * s, -0.18 * s):
            ax.add_patch(Arc((cx, cy + dy), w, h, theta1=200, theta2=340, edgecolor="white", lw=1.6, zorder=7))
    elif kind == "calc":
        w = 1.2 * s
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - 0.7 * s), w, 1.4 * s,
                     boxstyle="round,pad=0,rounding_size=6", facecolor=col, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((cx - 0.42 * w, cy + 0.28 * s), 0.84 * w, 0.28 * s, facecolor="white", edgecolor="none", zorder=6))
        for i in range(3):
            for j in range(3):
                ax.add_patch(Circle((cx - 0.28 * w + 0.28 * w * i, cy - 0.05 * s - 0.26 * s * j), 0.05 * s,
                             facecolor="white", edgecolor="none", zorder=6))
    elif kind == "shuffle":
        for sgn in (1, -1):
            a = FancyArrowPatch((cx - 0.7 * s, sgn * 0.42 * s + cy), (cx + 0.7 * s, -sgn * 0.42 * s + cy),
                                connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=13,
                                lw=lw, color=col, zorder=6)
            ax.add_patch(a)
    elif kind == "monitor":
        w, h = 1.5 * s, 0.95 * s
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - 0.25 * s), w, h,
                     boxstyle="round,pad=0,rounding_size=6", facecolor=col, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((cx - 0.06 * s, cy - 0.55 * s), 0.12 * s, 0.32 * s, facecolor=col, edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((cx - 0.35 * s, cy - 0.62 * s), 0.7 * s, 0.09 * s, facecolor=col, edgecolor="none", zorder=5))
        xs = [cx - 0.5 * s, cx - 0.17 * s, cx + 0.1 * s, cx + 0.5 * s]
        ys = [cy + 0.05 * s, cy + 0.28 * s, cy + 0.12 * s, cy + 0.42 * s]
        ax.plot(xs, ys, color="white", lw=2.0, zorder=7, solid_capstyle="round")
    elif kind == "shield":
        w, h = 1.1 * s, 1.3 * s
        pts = [(cx, cy + 0.65 * s), (cx + w / 2, cy + 0.38 * s), (cx + w / 2, cy - 0.2 * s),
               (cx, cy - 0.68 * s), (cx - w / 2, cy - 0.2 * s), (cx - w / 2, cy + 0.38 * s)]
        ax.add_patch(Polygon(pts, closed=True, facecolor=col, edgecolor="none", zorder=5))
        ax.plot([cx - 0.32 * s, cx - 0.08 * s, cx + 0.36 * s],
                [cy - 0.02 * s, cy - 0.26 * s, cy + 0.28 * s], color="white", lw=2.6,
                zorder=7, solid_capstyle="round", solid_joinstyle="round")
    elif kind == "target":
        for r, fc in [(0.72 * s, col), (0.5 * s, "white"), (0.3 * s, col)]:
            ax.add_patch(Circle((cx, cy), r, facecolor="none" if fc == col else fc,
                         edgecolor=col if fc == col else "none", lw=lw, zorder=6))
        ax.add_patch(Circle((cx, cy), 0.12 * s, facecolor=col, edgecolor="none", zorder=7))


def main():
    fig, ax = plt.subplots(figsize=(13.0, 13.0 * H / W))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    n = len(STEPS)
    bw, gap = 272.0, 42.0
    x0 = (W - (n * bw + (n - 1) * gap)) / 2
    by, bh = 70.0, 590.0
    for i, st in enumerate(STEPS):
        x = x0 + i * (bw + gap)
        cx = x + bw / 2
        ax.add_patch(FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0,rounding_size=26",
                     facecolor=st["fill"], edgecolor=st["edge"], linewidth=2.0, zorder=2))
        # icon badge
        ax.add_patch(Circle((cx, by + bh - 120), 62, facecolor=st["ibg"], edgecolor="none", zorder=3))
        icon(ax, st["icon"], cx, by + bh - 120, 46, st["ifg"])
        # title
        ax.text(cx, by + bh - 262, st["title"], ha="center", va="center", fontsize=11.3,
                fontweight="bold", color="#1F2937", linespacing=1.2, zorder=4)
        # divider
        ax.plot([cx - 62, cx + 62], [by + bh - 322, by + bh - 322], color=st["edge"], lw=2.0, zorder=4)
        ax.add_patch(Circle((cx, by + bh - 322), 3.8, facecolor=st["ifg"], edgecolor="none", zorder=5))
        # body
        ax.text(cx, by + bh - 352, st["body"], ha="center", va="top", fontsize=8.6,
                color="#374151", linespacing=1.5, zorder=4)
        # arrow to next (at icon-badge height, clear of the titles)
        if i < n - 1:
            axx = x + bw
            ax.add_patch(FancyArrowPatch((axx + 8, by + bh - 120), (axx + gap - 8, by + bh - 120),
                         arrowstyle="-|>", mutation_scale=18, lw=2.6, color="#333333", zorder=4))

    fig.savefig(OUT, dpi=400, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
