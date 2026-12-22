"""Markdown tables from the outputs of bench/run_ablation.sh.

  python bench/ablation_table.py OUT > OUT/ablation.md

OUT/abl/abl_*.json (bench0841, one #2877 segment each): per config the mean over the 3 segments of point AUC, +-4
(max over offsets -4..+4), mean+-3 and bleed (far_near_ink), from the bench's own blending order and, where present,
infer.py's order (--voxel-order, _vox). OUT/profile_stages.json: seconds per stage. OUT/seamless.json: --seamless cost.
OUT/render_w00/stats.json: the column render.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("A_stock", "incrop-3d-ink as published: its surface pass (w27), its read_ink with reader-v3, its slab -1..2"),
    ("B_ours_rv3", "A's sheets, our batched read (reader-v3, no context, no TTA), slab -1..2"),
    ("C_draft", "B with argus-v3 instead of reader-v3 (= --mode draft)"),
    ("C2_draft_w27b", "C with batched surface windows (w27b, as the entry); informational"),
    ("D_ctx", "+ reader context on the whole height field (ctx -1), w27b"),
    ("quality_v21", "+ dihedral TTA x8 (= --mode quality_v21)"),
    ("quality", "+ recto slab -4..3 (= --mode quality, now alt_argus; the entry until 20.12.2026, now --mode entry = this with reader-v3)"),
    ("fast", "quality without TTA (= --mode fast)"),
]
METRICS = (("point", "point"), ("max4", "±4"), ("mean3", "mean±3"), ("far_near_ink", "bleed"))


def f(x, d=3):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def main(out):
    out = Path(out)
    runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(out / "abl" / "abl_*.json")))]
    segs = {s: r for run in runs for s, r in run.get("segments", {}).items()}
    lines = []
    if segs:
        names = [n for n, _ in STEPS if any(f"{n}_metrics" in r for r in segs.values())]
        names += sorted({k[:-8] for r in segs.values() for k in r if k.endswith("_metrics") and not k.endswith("_vox_metrics")} - set(names) - {n + "_vox" for n in names})
        desc = dict(STEPS)
        lines += [f"## #2877 ablation (PHerc0841, {len(segs)} segments, mean over segments)", "",
                  "AUC at the #2877 label points, bench0841 --blend-stride 128 (infer.py --seamless crops and weights), offsets "
                  "-12..12. point = on the label mesh; ±4 = max over offsets -4..+4 along the mesh normal; mean±3 = mean over "
                  "-3..+3; bleed = mean ink-point max at |offset| 8..12 / at |offset| <= 2 (lower is better). 'infer order' = "
                  "the same crops scored in infer.py's interpolation order (blend voxels, uint8, interpolate; --voxel-order).", "",
                  "| config | what changes | point | ±4 | mean±3 | bleed | point (infer order) | ±4 (infer order) |",
                  "|---|---|---|---|---|---|---|---|"]
        means = {}
        for n in names:
            mm = {k: np.mean([r[f"{n}_metrics"][k] for r in segs.values() if r.get(f"{n}_metrics", {}).get(k) is not None] or [np.nan]) for k, _ in METRICS}
            mv = {k: np.mean([r[f"{n}_vox_metrics"][k] for r in segs.values() if r.get(f"{n}_vox_metrics", {}).get(k) is not None] or [np.nan]) for k in ("point", "max4")}
            means[n] = (mm, mv)
            lines.append(f"| {n} | {desc.get(n, '')} | " + " | ".join(f(mm[k]) for k, _ in METRICS) + f" | {f(mv['point'])} | {f(mv['max4'])} |")
        refs = sorted({k for r in segs.values() for k in r if k.startswith("ref_")})
        for k in refs:
            v = [r[k] for r in segs.values() if r.get(k) is not None]
            if v:
                lines.append(f"| mesh: {k[4:]} | official 2D map on the hand-made mesh (needs the mesh) | {f(float(np.mean(v)))} | - | - | - | - | - |")
        lines += ["", "Per segment (point / ±4):", "", "| config | " + " | ".join(s[:22] for s in segs) + " |", "|---|" + "---|" * len(segs)]
        for n in names:
            lines.append(f"| {n} | " + " | ".join(f"{f(r.get(f'{n}_metrics', {}).get('point'))} / {f(r.get(f'{n}_metrics', {}).get('max4'))}" for r in segs.values()) + " |")
        steps = [n for n, _ in STEPS if n in means and n not in ("C2_draft_w27b", "fast")]
        if len(steps) > 1:
            lines += ["", "Step by step (change of the mean; point / ±4 / bleed):", ""]
            for a_, b_ in zip(steps, steps[1:]):
                (ma, _), (mb, _) = means[a_], means[b_]
                lines.append(f"- {a_} -> {b_}: point {mb['point'] - ma['point']:+.3f}, ±4 {mb['max4'] - ma['max4']:+.3f}, "
                             f"bleed {mb['far_near_ink'] - ma['far_near_ink']:+.3f}")
            if "A_stock" in means and "quality" in means:
                (ma, _), (mb, _) = means["A_stock"], means["quality"]
                lines.append(f"- A_stock -> quality (all): point {mb['point'] - ma['point']:+.3f}, ±4 {mb['max4'] - ma['max4']:+.3f}, "
                             f"bleed {mb['far_near_ink'] - ma['far_near_ink']:+.3f}")
        exp = ROOT / "bench" / "expect_table.json"
        ent = json.loads(exp.read_text()).get("entry_mode", "entry") if exp.exists() else None
        if ent in names:                                  # the entry's config is in this ablation run: compare it
            e = json.loads(exp.read_text())
            lines += ["", f"Reproducibility: this run's {ent} row (the entry) against bench/expect_table.json:", "",
                      "| segment | bench point / ±4 (expected) | this run | infer.py point / ±4 (expected) | this run, infer order |",
                      "|---|---|---|---|---|"]
            for s, r in segs.items():
                eb, ei = e.get("bench_entry", {}).get(s, {}), e.get("infer_entry", {}).get(s, {})
                m, mv = r.get(f"{ent}_metrics", {}), r.get(f"{ent}_vox_metrics", {})
                lines.append(f"| {s[:22]} | {f(eb.get('point'), 4)} / {f(eb.get('max4'), 4)} | {f(m.get('point'), 4)} / {f(m.get('max4'), 4)} | "
                             f"{f(ei.get('point'), 4)} / {f(ei.get('max4'), 4)} | {f(mv.get('point'), 4)} / {f(mv.get('max4'), 4)} |")
    p = out / "profile_stages.json"
    if p.exists():
        d = json.loads(p.read_text())
        lines += ["", f"## Seconds per crop by stage ({d.get('gpu')}, {next(iter(d['summary'].values()))['crops'] if d['summary'] else 0} real #2877 crops, mean)", "",
                  "| mode | fetch (S3) | surface | sheets | read | of which CPU normalise | splat | total GPU stages | read with GPU normaliser | max abs diff of ink, GPU vs CPU normaliser |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for m, s in d["summary"].items():
            lines.append(f"| {m} | {f(s['fetch'], 2)} | {f(s['surface'], 2)} | {f(s['sheets'], 2)} | {f(s['read'], 2)} | {f(s['norm_cost'], 2)} | "
                         f"{f(s['splat'], 2)} | {f(s['total_gpu_stages'], 2)} | {f(s['read_gpu_norm'], 2)} | {f(s['gpu_norm_max_abs_diff_ink'], 4)} |")
    p = out / "seamless.json"
    if p.exists():
        s = json.loads(p.read_text())
        D, S = s.get("default", {}), s.get("seamless", {})
        lines += ["", "## --seamless cost (infer.py --mode quality, --block 1024, PHerc0841 bbox " + " ".join(map(str, s["bbox"])) + ")", "",
                  "| variant | crops | inference s | s per crop |", "|---|---|---|---|",
                  f"| default | {D.get('crops')} | {D.get('infer_s')} | {D.get('s_per_crop')} |",
                  f"| --seamless | {S.get('crops')} | {S.get('infer_s')} | {S.get('s_per_crop')} |", "",
                  f"Factor on this bbox: {s.get('factor_wall_this_bbox')} (crops x{s.get('factor_crops_this_bbox')}); the bbox is smaller "
                  "than one block, so the seamless run computes every crop that touches it. Whole-volume factor at --block 1024 "
                  f"((10/8)^3 crops x measured s/crop ratio): {s.get('factor_whole_volume_block1024')}. Default vs --seamless voxels "
                  f"that differ: {s.get('voxels_differ_frac')} of the bbox, {s.get('voxels_differ_frac_inner')} >= 128 voxels inside it; "
                  f"max difference {s.get('max_abs_diff_uint8')}/255."]
    p = out / "render_w00" / "stats.json"
    if p.exists():
        s = json.loads(p.read_text())
        lines += ["", "## Column render (#2877 w00, whole segment, --ds 2, quality)", "",
                  f"{s.get('crops')} crops, {f(s.get('sec_per_crop'), 2)} s per crop (bench running on the same GPU), {s.get('points')} canvas pixels, "
                  f"covered {f(s.get('covered'))}. Pearson with the official reader-v3 map: on the mesh {f(s.get('pearson_point'))}, "
                  f"max over -4..4 {f(s.get('pearson_max'))}."]
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
