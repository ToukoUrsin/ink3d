"""ink3d.umbilicus --method core for the reserved scrolls without an official umbilicus, and its checks (REL6).

  python bench/umb_core.py estimate STACK.npy F URL LEVEL OUT.json [--step 256]
      --method core on a downloaded level stack (bench/umb_fetch.py; F = 2**LEVEL): the same function and the same JSON
      as python -m ink3d.umbilicus --volume URL --level LEVEL --method core (which reads the slices over the network)
  python bench/umb_core.py slices STACK.npy F Z_RESERVED SHAPE_Z OUT.npz [--n 6]
      the n axial slices of the hand check (spread over the reserved third z_reserved_exact..shape_z, centres of n equal
      parts), CT only, at the stack's level
  python bench/umb_core.py figure SLICES.npz LEGACY.json CORE.json OUT.png [--title T]
      the hand-check image: the slices with the legacy (red x) and core (cyan +) centres at each z
  python bench/umb_core.py reserved-agree STACK.npy F Z_RESERVED LEGACY.json CORE.json OUT.json
      recto-side agreement of legacy vs core on the coherent papyrus pixels of slices every 128 level-0 z in the reserved
      third (how much of the recto side the switch changes; bench/umb_calib.py's metric)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ink3d import umbilicus as U  # noqa: E402


def load_points(path):
    """(N, 3) zyx level-0 points of an umbilicus file, as ink3d.infer.load_umbilicus reads them (no torch needed here):
    official control_points (x, y, z; median of 5 along z) or {"points": ..., "order": "zyx"|"xyz"}."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict) and "control_points" in d:
        arr = np.array([[p["z"], p["y"], p["x"]] for p in d["control_points"] if p.get("inside", True)], np.float64)
        arr = arr[np.argsort(arr[:, 0])]
        if len(arr) >= 5:
            sm = arr.copy()
            for i in range(len(arr)):
                sm[i, 1:] = np.median(arr[max(0, i - 2): i + 3, 1:], 0)
            arr = sm
        return arr
    arr = np.asarray(d.get("points", d) if isinstance(d, dict) else d, np.float64)
    if isinstance(d, dict) and d.get("order", "zyx") == "xyz":
        arr = arr[:, ::-1]
    return arr


def axis_at(path, z):
    """(y, x) of an umbilicus file at level-0 z (ink3d.volume.umbilicus_xy_at: linear in z, held beyond the ends)."""
    u = load_points(path)
    u = u[np.argsort(u[:, 0])]
    return np.array([np.interp(z, u[:, 0], u[:, 1]), np.interp(z, u[:, 0], u[:, 2])])


def cmd_estimate(a):
    st = np.load(a.stack, mmap_mode="r")
    pts, rows = U.estimate_core(lambda k: np.asarray(st[k]), st.shape[0], a.f, step=a.step)
    rec = U.core_record(pts, rows, a.url, a.level, a.step)
    Path(a.out).write_text(json.dumps(rec))
    print(json.dumps({"out": a.out, "points": len(pts), "median_spread": rec["median_spread"],
                      "above_warn": len(rec["z_spread_above_warn"])}))


def slice_zs(z_res, shape_z, n):
    return [int(z_res + (shape_z - z_res) * (k + 0.5) / n) for k in range(n)]


def cmd_slices(a):
    st = np.load(a.stack, mmap_mode="r")
    zs = slice_zs(a.z_res, a.shape_z, a.n)
    imgs = np.stack([np.asarray(st[min(z // a.f, st.shape[0] - 1)]) for z in zs])
    np.savez_compressed(a.out, z=np.array(zs), f=a.f, img=imgs)
    print(json.dumps({"out": a.out, "z": zs, "shape": list(imgs.shape)}))


def cmd_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(a.slices)
    zs, f, imgs = d["z"], int(d["f"]), d["img"]
    n = len(zs); cols = 3; rows_ = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows_, cols, figsize=(5.2 * cols, 5.6 * rows_), constrained_layout=True)
    for i, ax in enumerate(np.ravel(axs)):
        ax.axis("off")
        if i >= n:
            continue
        img = imgs[i].astype(np.float32)
        nz = img[img > 0]
        lo, hi = (np.percentile(nz, [1, 99.5]) if len(nz) else (0, 255))
        ax.imshow(np.clip((img - lo) / max(hi - lo, 1), 0, 1), cmap="gray", interpolation="lanczos")
        leg = axis_at(a.legacy, zs[i]) / f; cor = axis_at(a.core, zs[i]) / f
        ax.plot(leg[1], leg[0], "x", color="#ff3030", ms=14, mew=3, label="legacy")
        ax.plot(cor[1], cor[0], "+", color="#00e5ff", ms=18, mew=3, label="core")
        dist = float(np.linalg.norm(leg - cor) * f)
        ax.set_title(f"z {zs[i]} (level-0 slice)\n|legacy - core| = {dist:.0f} level-0 voxels", fontsize=10)
        if i == 0:
            ax.legend(loc="lower right", fontsize=9, framealpha=0.7)
    fig.suptitle(a.title or "umbilicus hand check (CT only)", fontsize=12)
    fig.savefig(a.out, dpi=72)
    print(json.dumps({"out": a.out}))


def cmd_reserved_agree(a):
    import umb_calib as C
    st = np.load(a.stack, mmap_mode="r")
    D = st.shape[0] * a.f
    out = []
    for z in range(int(np.ceil(a.z_res / 128.0)) * 128, D, 128):
        r = C.eval_points(np.asarray(st[min(z // a.f, st.shape[0] - 1)]))
        if r is None:
            continue
        P, N = r
        leg = axis_at(a.legacy, z) / a.f; cor = axis_at(a.core, z) / a.f
        out.append([z, round(C.agree(P, N, leg, cor), 4), round(float(np.linalg.norm(leg - cor) * a.f), 1)])
    ag = np.array([r[1] for r in out]) if out else np.array([np.nan])
    rec = {"z_reserved_exact": a.z_res, "n_slices": len(out), "agree_mean": round(float(ag.mean()), 4),
           "agree_min": round(float(ag.min()), 4), "dist_median": round(float(np.median([r[2] for r in out])), 1) if out else None,
           "rows_z_agree_dist": out,
           "note": "recto-side agreement legacy vs core: fraction of coherent papyrus pixels (level-%d slices every 128 "
                   "level-0 z in the reserved third) whose recto side is the same with both axes; dist = |legacy - core| "
                   "in level-0 voxels" % int(np.log2(a.f))}
    Path(a.out).write_text(json.dumps(rec))
    print(json.dumps({k: v for k, v in rec.items() if k != "rows_z_agree_dist"}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("estimate"); p.add_argument("stack"); p.add_argument("f", type=int); p.add_argument("url")
    p.add_argument("level", type=int); p.add_argument("out"); p.add_argument("--step", type=int, default=256)
    p = sub.add_parser("slices"); p.add_argument("stack"); p.add_argument("f", type=int); p.add_argument("z_res", type=int)
    p.add_argument("shape_z", type=int); p.add_argument("out"); p.add_argument("--n", type=int, default=6)
    p = sub.add_parser("figure"); p.add_argument("slices"); p.add_argument("legacy"); p.add_argument("core"); p.add_argument("out")
    p.add_argument("--title", default="")
    p = sub.add_parser("reserved-agree"); p.add_argument("stack"); p.add_argument("f", type=int); p.add_argument("z_res", type=int)
    p.add_argument("legacy"); p.add_argument("core"); p.add_argument("out")
    a = ap.parse_args(argv)
    {"estimate": cmd_estimate, "slices": cmd_slices, "figure": cmd_figure, "reserved-agree": cmd_reserved_agree}[a.cmd](a)


if __name__ == "__main__":
    main()
