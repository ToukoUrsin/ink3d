#!/usr/bin/env python3
"""Draw dec31_summary_figure.png from results.json and the maps saved by benchmark.py."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
INK, MUTED, ACCENT, OUTLINE = "#1a1a19", "#6b6a66", "#2a78d6", "#ff9f1c"
ROWS = [
    (None, "Human ink label"),
    ("stos_256", "stos, official 3D model"),
    ("lift9_v11a_256", "Lift9 v11a, 9 um 3D model"),
    ("mesh_free", "This tool: no mesh"),
    ("mesh_same_cubes", "Same 2D reader on the published mesh"),
]
CROPS = {"PHerc1447": (0, 2499), "PHerc0841": (1600, 3200)}  # PHerc0841: the part of the strip with human labels


def draw_label(ax, ink, area, ok, voxel_um, cmap):
    """Human label with a 1 mm scale bar. Grey = not labelled."""
    ax.imshow(np.where(area, ink, np.where(ok, 0.4, np.nan)), cmap=cmap, vmin=0, vmax=1)
    bar = 1000 / voxel_um
    y = ok.shape[0] - 22
    ax.plot([25, 25 + bar], [y, y], color=OUTLINE, lw=5, solid_capstyle="butt")
    ax.text(25, y - 16, "1 mm", color=OUTLINE, fontsize=12)


def draw_map(ax, full, crop, ink, area, cmap):
    """Ink map with one contrast rule for every method: median to 99.5th percentile of the whole strip."""
    low, high = np.nanpercentile(full[full > 0], [50, 99.5])
    ax.imshow(full[:, crop], cmap=cmap, vmin=low, vmax=high)
    ax.contour(np.where(area, ink, 0), [0.5], colors=OUTLINE, linewidths=1.1)


def draw_scores(ax, scores):
    """AUC with 95% intervals, one method per row."""
    for i, (key, title) in enumerate(ROWS[1:]):
        entry, ours = scores[key], key == "mesh_free"
        color, weight = (ACCENT, "bold") if ours else (MUTED, "normal")
        ax.plot(entry["ci95"], [-i, -i], color=color, lw=2.5, solid_capstyle="round")
        ax.plot(entry["auc"], -i, "o", ms=10, color=color, mec="white", mew=2)
        ax.text(entry["ci95"][1] + 0.012, -i, f"{entry['auc']:.2f}", va="center", fontsize=12, fontweight=weight)
        ax.text(0.055, -i, title, va="center", fontsize=11.5, fontweight=weight)
    ax.axvline(0.5, color="#a9a8a3", lw=1)
    ax.text(0.497, 0.62, "chance", color=MUTED, ha="right", fontsize=11)
    ax.set(xlim=(0.05, 1.0), ylim=(-3.6, 1.0), xticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], yticks=[])
    ax.set_xlabel("AUC, inked vs blank papyrus, with 95% interval")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c9c8c3")
    ax.tick_params(colors=MUTED, length=0)


def main():
    """Two columns, one per scroll: label, four ink maps, scores."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE.parent / "dec31_summary_figure.png")
    args = p.parse_args()
    results = json.loads((HERE / "results.json").read_text())
    strips = json.loads((HERE / "strips.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK, "font.size": 12})
    fig = plt.figure(figsize=(19, 17), facecolor="white")
    grid = fig.add_gridspec(6, 2, width_ratios=[2499 / 605, 1600 / 522], height_ratios=[1] * 5 + [1.15])
    grid.update(hspace=0.2, wspace=0.04, left=0.02, right=0.985, top=0.925, bottom=0.05)
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#33415c")
    for col, (scroll, (x0, x1)) in enumerate(CROPS.items()):
        saved, crop = np.load(args.runs / scroll / "maps.npz"), slice(x0, x1)
        ok, area, ink = (saved[name][:, crop] for name in ("ok", "area", "ink"))
        for row, (key, title) in enumerate(ROWS):
            ax = fig.add_subplot(grid[row, col])
            ours = key == "mesh_free"
            if key is None:
                draw_label(ax, ink, area, ok, strips[scroll]["voxel_um"], cmap)
            else:
                draw_map(ax, saved[key], crop, ink, area, cmap)
            ax.set_title(title, loc="left", fontsize=13, fontweight="bold" if ours else "normal", pad=5)
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set(color=ACCENT if ours else "#c9c8c3", linewidth=3 if ours else 0.8)
        draw_scores(fig.add_subplot(grid[5, col]), results[scroll]["all"])

    cubes = {scroll: results[scroll]["cubes"] for scroll in CROPS}
    subtitle = (
        f"Left: PHerc1447, 8.64 um, {cubes['PHerc1447']} cubes.   "
        f"Right: PHerc0841, 9.37 um, labelled part of a {cubes['PHerc0841']}-cube strip.   "
        "No ink model shown was trained on either scroll. Orange: human label outline."
    )
    fig.text(0.02, 0.972, "3D ink from small CT crops, without a mesh", fontsize=21, fontweight="bold")
    fig.text(0.02, 0.95, subtitle, fontsize=13, color=MUTED)
    fig.savefig(args.out, dpi=100)
    print("wrote", args.out, args.out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
