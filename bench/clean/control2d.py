"""2D positive control for the second benchmark: do the clean-set labels show ink to a 2D reader read ON THE LABEL MESH?

A 17-layer stack is rendered along the label mesh (384 x 384 render-px window centred on each 104-px tile) at
P + c*n + sign*l*n, l = -8..8, for centre shifts c and both normal signs, and read by the base reader-v3 flat reader and,
when its weights are present (image build arg WITH_ARGUS=1), argus-v3 (villa normalize_flat_patch, no TTA); mean2 = mean
of the two readers' probabilities (only with both). This uses the mesh, so it is a control, not a mesh-free method.

  python bench/clean/control2d.py prep    POINTS_DIR PREP_DIR [--cache CACHE]     # CPU: windows of mesh points + normals
  python bench/clean/control2d.py run     PREP_DIR RUN_DIR [--weights-dir W]       # GPU: reader probabilities per point
  python bench/clean/control2d.py analyze RUN_DIR POINTS_DIR OUT_JSON [--umbilicus-846 U.json]   # CPU: AUC tables
POINTS_DIR holds the point sets of build_1447_tiles.py / build_846a.py (PHerc*_*.npz).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, bilinear, hf1447_mesh, mesh846  # noqa: E402
from ink3d import tifxyz  # noqa: E402

WIN = 384
SHIFTS = (-6, -4, -2, 0, 2, 4, 6)


def prep(points_dir, out_dir, cache):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); summary = {}
    for f in sorted(Path(points_dir).glob("PHerc*_*.npz")):
        z = np.load(f); meta = json.loads(bytes(z["meta"]))
        if meta["scroll"] == "PHerc1447":
            xyz, n, _ = hf1447_mesh(meta["segment"], cache)
            to_grid = lambda r, c: (r * 0.25, c * 0.25)  # noqa: E731
        else:
            xyz, _, _, to_grid = mesh846(meta["segment"], cache)
            coef = meta.get("normal_coef") or float(re.match(r"n = ([+-]1)\*", meta["normal"]).group(1))
            n = coef * tifxyz.normals_xyz(xyz)
        T = meta.get("tile", 104); Ps, Ns, oks, w0s, chk = [], [], [], [], []
        for k, (ty, tx, _) in enumerate(meta["tiles_render_yx"]):
            wy0 = ty + T // 2 - WIN // 2; wx0 = tx + T // 2 - WIN // 2
            rr, cc = np.meshgrid(np.arange(wy0, wy0 + WIN, dtype=np.float64), np.arange(wx0, wx0 + WIN, dtype=np.float64), indexing="ij")
            gy, gx = to_grid(rr, cc)
            P = bilinear(xyz, gy, gx)[..., ::-1]; N = bilinear(n, gy, gx)[..., ::-1]
            N = N / np.linalg.norm(N, axis=-1, keepdims=True)
            ok = np.isfinite(P).all(-1) & np.isfinite(N).all(-1)
            m = z["tile"] == k; ly, lx = z["grid_yx"][m, 0] - wy0, z["grid_yx"][m, 1] - wx0
            chk.append({"tile": k, "max_abs_dzyx": round(float(np.abs(P[ly, lx] - z["zyx"][m]).max()), 4),
                        "min_dot_n": round(float((N[ly, lx] * z["n"][m]).sum(-1).min()), 4), "win_ok_frac": round(float(ok.mean()), 4)})
            Ps.append(np.where(ok[..., None], P, 0).astype(np.float32)); Ns.append(np.where(ok[..., None], N, 0).astype(np.float32))
            oks.append(ok); w0s.append((wy0, wx0))
        extra = {"ref_v8in": z["ref_v8in"]} if "ref_v8in" in z.files else {}
        np.savez_compressed(out / f.name, P=np.stack(Ps), N=np.stack(Ns), ok=np.stack(oks), win0=np.array(w0s, np.int32), ink=z["ink"],
                            tile=z["tile"], grid_yx=z["grid_yx"], volume=np.array(meta["volume"]), **extra)
        summary[f.stem] = chk
        print(f.stem, json.dumps(chk), flush=True)
    (out / "prep_check.json").write_text(json.dumps(summary, indent=1))


def run(prep_dir, out_dir, weights_dir, shifts=SHIFTS):
    import torch
    from ink3d.incrop import _reader_path, gb
    from ink3d.volume import Volume
    from vesuvius.ink_detection.inference.infer import logits_to_probabilities, normalize_flat_patch
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    g = gb(); dev = torch.device("cuda")
    # at the pinned revisions, sha256-checked (ink3d.teachers.REVISIONS / SHA256); argus-v3 only when the image has it
    import os
    from ink3d.teachers import weights_present
    os.environ.setdefault("INK3D_CACHE", str(weights_dir))
    readers = {rn: g.load_reader(_reader_path(rn, Path(weights_dir)))
               for rn in ("readerv3", "argusv3") if rn == "readerv3" or weights_present(rn, weights_dir)}
    print("readers", list(readers), flush=True)

    @torch.inference_mode()
    def read(r, stack):
        x = normalize_flat_patch(stack.permute(1, 2, 0).cpu().numpy().astype(np.float32), r.preprocessing)
        x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None, None].to(dev)
        with torch.autocast("cuda", dtype=r.amp_dtype or torch.float16):
            lo = r.model(x)
        return logits_to_probabilities(lo, image_hw=tuple(stack.shape[1:]))[0, 0].float()

    for f in sorted(Path(prep_dir).glob("PHerc*_*.npz")):
        t0 = time.time(); z = np.load(f); name = f.stem
        vol = Volume(str(z["volume"]), 0); res = {}
        for k in range(z["P"].shape[0]):
            P, N, ok = z["P"][k], z["N"][k], z["ok"][k]
            m = z["tile"] == k; gyx = z["grid_yx"][m]; wy0, wx0 = z["win0"][k]
            ly = torch.from_numpy((gyx[:, 0] - wy0).astype(np.int64)); lx = torch.from_numpy((gyx[:, 1] - wx0).astype(np.int64))
            reach = max(abs(s) for s in shifts) + 12
            lo = np.floor(P[ok].min(0) - reach).astype(int); hi = np.ceil(P[ok].max(0) + reach).astype(int)
            ct = torch.from_numpy(vol.read(*lo, *(hi - lo)).astype(np.float32)).to(dev)
            Pt = torch.from_numpy((P - lo).astype(np.float32)).to(dev); Nt = torch.from_numpy(N).to(dev); okt = torch.from_numpy(ok).to(dev).float()
            for sign in (1, -1):
                for c in shifts:
                    for rn, r in readers.items():
                        L = getattr(r, "input_depth", None) or 17
                        stack = torch.stack([g.sample(ct, Pt + float(c) * Nt + float(sign * l) * Nt) for l in np.arange(L) - L // 2]).round() * okt
                        pr = read(r, stack)
                        key = f"{rn}__s{sign:+d}__c{c:+g}"
                        res.setdefault(key, np.full(len(z["tile"]), np.nan, np.float32))[m] = pr[ly, lx].cpu().numpy()
            print(name, "tile", k, f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(out / f"{name}.probs.npz", **res, ink=z["ink"], tile=z["tile"])
    print("ALLDONE", flush=True)


def analyze(run_dir, points_dir, out_json, umb846=None):
    sys.path.insert(0, str(ROOT))
    from bench.metrics import auc as _auc

    def auc(s, y):
        s = np.asarray(s, np.float64); y = np.asarray(y, bool); ok = np.isfinite(s)
        a = _auc(y[ok], s[ok])
        return None if a is None else round(a, 3)
    u = None
    if umb846:
        from ink3d.infer import load_umbilicus
        u = load_umbilicus(umb846)
    res = {}
    for f in sorted(Path(run_dir).glob("*.probs.npz")):
        name = f.name.replace(".probs.npz", ""); z = np.load(f); c = np.load(Path(points_dir) / f"{name}.npz")
        ink = z["ink"].astype(bool); tile = z["tile"]; T = int(tile.max()) + 1
        row = {"ink_frac": round(float(ink.mean()), 3), "configs": {}}
        for k in [k for k in z.files if "__s" in k]:
            p = z[k]
            row["configs"][k.replace("__", "|")] = {"seg": auc(p, ink), "tiles": [auc(p[tile == t], ink[tile == t]) for t in range(T)]}
        for s in ("s+1", "s-1"):
            if f"argusv3__{s}__c+0" not in z.files:          # run without argus-v3 (default image): no mean2
                continue
            p = (z[f"readerv3__{s}__c+0"] + z[f"argusv3__{s}__c+0"]) / 2
            row["configs"][f"mean2|{s}|c+0"] = {"seg": auc(p, ink), "tiles": [auc(p[tile == t], ink[tile == t]) for t in range(T)]}
        if "ref_v8in" in c.files:
            p = c["ref_v8in"]; row["ref_v8in"] = {"seg": auc(p, ink), "tiles": [auc(p[tile == t], ink[tile == t]) for t in range(T)]}
        if u is not None and "0846A" in name:
            P = c["zyx"].astype(np.float64); n = c["n"].astype(np.float64)
            uy = np.interp(P[:, 0], u[:, 0], u[:, 1]); ux = np.interp(P[:, 0], u[:, 0], u[:, 2])
            d = n[:, 1] * (uy - P[:, 1]) + n[:, 2] * (ux - P[:, 2])
            row["n_towards_umbilicus_frac"] = [round(float((d[tile == t] > 0).mean()), 3) for t in range(T)]
        res[name] = row
    summary = {k: {key: r["configs"][key]["seg"] for key in ("readerv3|s+1|c+0", "argusv3|s+1|c+0", "mean2|s+1|c+0") if key in r["configs"]}
               for k, r in res.items()}
    Path(out_json).write_text(json.dumps({"control_2d": summary, "detail": res}, indent=1))
    for k, v in summary.items():
        print(k, v, "v8in", res[k].get("ref_v8in", {}).get("seg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep"); p.add_argument("points"); p.add_argument("out"); p.add_argument("--cache", default="cache_clean")
    p = sub.add_parser("run"); p.add_argument("prep"); p.add_argument("out"); p.add_argument("--weights-dir", default="/root/weights")
    p = sub.add_parser("analyze"); p.add_argument("run"); p.add_argument("points"); p.add_argument("out"); p.add_argument("--umbilicus-846", default="")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.points, a.out, a.cache)
    elif a.cmd == "run":
        run(a.prep, a.out, a.weights_dir)
    else:
        analyze(a.run, a.points, a.out, a.umbilicus_846 or None)
