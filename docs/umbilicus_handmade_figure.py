"""docs/umb_handmade_check.png: three axial CT slices in the reserved third of each of the six scrolls with the hand-made centre
(yellow circle, data/umb/handmade/) and our old estimate (cyan +, data/umb/estimated_core/), CT only, no ink.

  python docs/umbilicus_handmade_figure.py SLICES_DIR OUT.png      # SLICES_DIR/<scroll>.npz from bench/umb_core.py slices --n 3
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from umb_core import axis_at, load_points  # noqa: E402

SIX = ("PHerc0191", "PHerc0257", "PHerc0268", "PHerc1218", "PHerc1447", "PHerc1545")
fig, axs = plt.subplots(3, 6, figsize=(24, 12.6), constrained_layout=True)
for j, s in enumerate(SIX):
    d = np.load(Path(sys.argv[1]) / f"{s}.npz"); f = int(d["f"]); um = 8.64 if s in ("PHerc0268", "PHerc1218", "PHerc1447") else 9.362
    hand, core = (ROOT / "data" / "umb" / k / f"{s}.json" for k in ("handmade", "estimated_core"))
    last = load_points(hand)[:, 0].max()
    for i, z in enumerate(d["z"]):
        ax = axs[i, j]; img = d["img"][i].astype(np.float32); nz = img[img > 0]
        lo, hi = np.percentile(nz, [1, 99.5]) if len(nz) else (0, 255)
        ax.imshow(np.clip((img - lo) / max(hi - lo, 1), 0, 1)[::2, ::2], cmap="gray"); ax.axis("off")
        h, c = axis_at(hand, z) / f / 2, axis_at(core, z) / f / 2
        ax.plot(h[1], h[0], "o", mfc="none", color="#ffd400", ms=15, mew=3); ax.plot(c[1], c[0], "+", color="#00e5ff", ms=17, mew=3)
        ax.set_title(f"{s} z {z}{' (above the last point)' if z > last else ''}: {np.linalg.norm(h - c) * f * 2 * um / 1000:.1f} mm apart", fontsize=10)
fig.savefig(sys.argv[2], dpi=60)
