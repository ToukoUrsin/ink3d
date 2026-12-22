"""Calibration of the CT-only umbilicus estimators against official umbilici (z below the reserved third only; branch lu,
REL6: variants legacy (fn cur, ink3d.umbilicus default) and core (fn core, --method core)).
Data: DIR/<scroll>_l3.npy (bench/umb_fetch.py, level 3, z < z_reserved_from) + DIR/<scroll>_official.json (control_points).
Metrics per scroll, on eval slices every 128 level-0 z inside the official z range:
  dist   = |estimate - official| (level-0 voxels, y/x plane)
  agree  = fraction of coherent papyrus pixels whose recto side (sign of normal . (axis - p)) is the same for the estimate and
           the official umbilicus (what the bridge's normal orientation would get right).
  python bench/umb_calib.py DIR --scrolls PHerc0125,... --variants cur,cen_fill --out calib.json [--procs 8]"""
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d import umbilicus as U  # noqa: E402

F = 8   # level 3


def official(path):
    d = json.loads(Path(path).read_text())
    if "control_points" in d:
        arr = np.array([[p["z"], p["y"], p["x"]] for p in d["control_points"] if p.get("inside", True)], np.float64)
        arr = arr[np.argsort(arr[:, 0])]
        sm = arr.copy()
        for i in range(len(arr)):
            sm[i, 1:] = np.median(arr[max(0, i - 2): i + 3, 1:], 0)
        return sm
    return np.asarray(d["points"], np.float64)


def at(u, z):
    u = u[np.argsort(u[:, 0])]
    return np.array([np.interp(z, u[:, 0], u[:, 1]), np.interp(z, u[:, 0], u[:, 2])])


def tensor(img, sigma_d=1.0, sigma_i=4.0):
    f = ndimage.gaussian_filter(img.astype(np.float32), sigma_d)
    gy, gx = np.gradient(f)
    jyy = ndimage.gaussian_filter(gy * gy, sigma_i); jxx = ndimage.gaussian_filter(gx * gx, sigma_i); jxy = ndimage.gaussian_filter(gx * gy, sigma_i)
    disc = np.sqrt(((jyy - jxx) / 2) ** 2 + jxy ** 2); tr = jyy + jxx
    coh = 2 * disc / np.maximum(tr, 1e-6)
    theta = 0.5 * np.arctan2(2 * jxy, jyy - jxx)
    return coh, np.cos(theta), np.sin(theta)


def eval_points(img, n=20000, min_coh=0.5):
    """Coherent papyrus pixels (level-3 px) + in-plane normals, the population the agreement metric runs on."""
    if (img > 0).mean() < 0.02:
        return None
    coh, ny, nx = tensor(img)
    m = (coh > min_coh) & (img > np.percentile(img[img > 0], 30))
    ys, xs = np.nonzero(m)
    if len(ys) < 200:
        return None
    sel = np.random.default_rng(1).choice(len(ys), size=min(len(ys), n), replace=False)
    return np.stack([ys[sel], xs[sel]], 1).astype(np.float64), np.stack([ny[ys[sel], xs[sel]], nx[ys[sel], xs[sel]]], 1)


def agree(P, N, c_est, c_off):
    se = np.sign(((c_est - P) * N).sum(1)); so = np.sign(((c_off - P) * N).sum(1))
    return float((se == so).mean())


# ---------------------------------------------------------------- estimators: stack (level 3) -> points (k, 3) zyx level-0
def est_cur(stack, step=256, F=8, **kw):
    pts = []; prev = None
    for z in range(0, stack.shape[0], max(1, step // F)):
        img = np.asarray(stack[z])
        if (img > 0).mean() < 0.02:
            continue
        r = U.slice_axis(img, init=prev)
        if r is None:
            continue
        c, spread = r; prev = c
        pts.append([z * F, c[0] * F, c[1] * F, spread * F])
    P = np.array(pts); sm = P.copy()
    for i in range(len(P)):
        lo, hi = max(0, i - 2), min(len(P), i + 3)
        sm[i, 1:3] = np.median(P[lo:hi, 1:3], 0)
    return sm[:, :3], P


def est_core(stack, step=256, F=8, **kw):
    """ink3d.umbilicus --method core (U.estimate_core) on the stack."""
    pts, rows = U.estimate_core(lambda k: np.asarray(stack[k]), stack.shape[0], F, step=step, with_spread=False, **kw)
    return pts, rows


def run_scroll(args):
    scroll, d, variants = args
    stack = np.load(f"{d}/{scroll}_l3.npy", mmap_mode="r")
    off = official(f"{d}/{scroll}_official.json")
    F = int(Path(f"{d}/{scroll}_f.txt").read_text()) if Path(f"{d}/{scroll}_f.txt").exists() else 8
    zlo, zhi = off[:, 0].min(), min(off[:, 0].max(), stack.shape[0] * F - F)
    zs = np.arange(np.ceil(zlo / (16 * F)) * 16 * F, zhi, 16 * F)
    E = {}
    for z in zs:
        r = eval_points(np.asarray(stack[int(z // F)]))
        if r is not None:
            E[float(z)] = r
    out = {}
    for name, spec in variants.items():
        t = time.time()
        fn = est_cur if spec.get("fn", "core") == "cur" else est_core
        kw = {k: v for k, v in spec.items() if k != "fn"}
        kw["step"] = kw.get("step", 256) * F // 8; kw["F"] = F
        try:
            pts, raw = fn(stack, **kw)
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": repr(e)}; continue
        dist, ag, rows = [], [], []
        for z, (P, N) in E.items():
            ce = at(pts, z) / F; co = at(off, z) / F
            dist.append(float(np.linalg.norm(ce - co) * F)); ag.append(agree(P, N, ce, co))
            rows.append([z, round(dist[-1], 1), round(ag[-1], 4)])
        dist = np.array(dist); ag = np.array(ag)
        out[name] = {"agree_mean": round(float(ag.mean()), 4), "agree_p10": round(float(np.percentile(ag, 10)), 4), "agree_min": round(float(ag.min()), 4),
                     "frac_slices_agree_lt_0.9": round(float((ag < 0.9).mean()), 3),
                     "dist_median": round(float(np.median(dist)), 1), "dist_p90": round(float(np.percentile(dist, 90)), 1), "n_eval": len(ag),
                     "secs": round(time.time() - t, 1), "rows": rows, "points": np.round(np.asarray(pts), 1).tolist()}
    return scroll, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--scrolls", required=True); ap.add_argument("--variants", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    variants = json.loads(Path(a.variants).read_text()) if Path(a.variants).exists() else json.loads(a.variants)
    scrolls = a.scrolls.split(",")
    res = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for s, o in ex.map(run_scroll, [(s, a.dir, variants) for s in scrolls]):
            res[s] = o
            print(s, {k: (v.get("agree_mean"), v.get("agree_p10"), v.get("dist_median")) for k, v in o.items()}, flush=True)
    summ = {}
    for name in variants:
        ags = [res[s][name]["agree_mean"] for s in scrolls if "agree_mean" in res[s].get(name, {})]
        p10 = [res[s][name]["agree_p10"] for s in scrolls if "agree_p10" in res[s].get(name, {})]
        summ[name] = {"agree_mean": round(float(np.mean(ags)), 4) if ags else None, "agree_worst_scroll": round(float(np.min(ags)), 4) if ags else None,
                      "p10_mean": round(float(np.mean(p10)), 4) if p10 else None}
    print("SUMMARY", json.dumps(summ), flush=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "variants": variants, "scrolls": res}))


if __name__ == "__main__":
    main()