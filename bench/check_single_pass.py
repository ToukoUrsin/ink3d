"""GPU checks of the single pass and of --near-points against a full --seamless block-schedule run of the same bbox
(REL6 job 1b; docs/single_pass_check.json and the near-points lines of docs/gpu_tests.txt).

  python bench/check_single_pass.py --region Z0 Y0 X0 Z1 Y1 X1 --ref REF.zarr --ref-log REF.log --sp SP.zarr --sp-log SP.log \
      [--near NEAR_SP.zarr --near-log L --near-blocks NEAR_BLOCKS.zarr --near-blocks-log L --points PTS.npz --radius 13] --out J.json

REF = infer.py --seamless --no-single-pass (the block schedule, the reference); SP = infer.py (single pass, the default);
NEAR_* = the same with --near-points (single pass / block schedule). Compared voxel by voxel inside the region (uint8 ink
and coverage). Near-points values are compared on the voxels the near-points rule covers fully: the union of the boxes
[floor(p - r), ceil(p + r)] around the points (ink3d.infer.crops_near_points). Crop counts and timings from the logs."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.infer import open_output  # noqa: E402


def load(path, reg):
    ink, cov, attrs = open_output(path)
    sl = tuple(slice(reg[i], reg[i + 3]) for i in range(3))
    return np.asarray(ink[sl]), np.asarray(cov[sl]) if cov is not None else None, attrs.get("ink3d", {})


def log_stats(path):
    """crops computed, skipped, wall seconds and schedule from an infer.py log (one process)."""
    crops = skipped = notnear = 0; sec = None; sched = None
    for line in Path(path).read_text().splitlines():
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if d.get("start"):
            sched = "single pass" if d.get("single_pass") else "blocks"
        if "block" in d and "crops" in d:
            crops += d["crops"]; skipped += d.get("skipped_empty", 0); notnear += d.get("not_near_points", 0)
        if d.get("done"):
            sec = d.get("sec")
            if d.get("single_pass"):
                crops, skipped, notnear = d["crops"], d["skipped_empty"], d["not_near_points"]
    return {"schedule": sched, "crops": crops, "skipped_empty": skipped, "not_near_points": notnear, "sec": sec,
            "sec_per_crop": round(sec / crops, 3) if sec and crops else None}


def diff(a, b, mask=None):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    if mask is not None:
        d = d[mask]
    n = int(d.size)
    return {"voxels": n, "max_abs_diff_uint8": int(d.max()) if n else None, "max_abs_diff": round(float(d.max()) / 255, 6) if n else None,
            "voxels_differ": int((d > 0).sum()), "frac_differ": round(float((d > 0).mean()), 8) if n else None,
            "mean_abs_diff_uint8": round(float(d.mean()), 6) if n else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", type=int, nargs=6, required=True)
    ap.add_argument("--ref", required=True); ap.add_argument("--ref-log", required=True)
    ap.add_argument("--sp", required=True); ap.add_argument("--sp-log", required=True)
    ap.add_argument("--near"); ap.add_argument("--near-log"); ap.add_argument("--near-blocks"); ap.add_argument("--near-blocks-log")
    ap.add_argument("--points"); ap.add_argument("--radius", type=float, default=13.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg = a.region
    ri, rc, rattr = load(a.ref, reg); si, sc, sattr = load(a.sp, reg)
    res = {"region_zyx": reg, "ref": {"zarr_ink3d": rattr, **log_stats(a.ref_log)}, "single_pass": {"zarr_ink3d": sattr, **log_stats(a.sp_log)}}
    res["single_pass_vs_ref"] = {"ink": diff(si, ri), "coverage": diff(sc, rc) if sc is not None and rc is not None else None,
                                 "ref_ink_nonzero_frac": round(float((ri > 0).mean()), 4), "ref_coverage_frac": round(float((rc > 0).mean()), 4)}
    res["crops_ratio_ref_over_single_pass"] = round(res["ref"]["crops"] / max(res["single_pass"]["crops"], 1), 4)
    if a.near:
        p = np.load(a.points)["zyx"].astype(np.float64)
        lo = np.floor(p - a.radius).astype(int); hi = np.ceil(p + a.radius).astype(int) + 1
        r0 = np.array(reg[:3]); r1 = np.array(reg[3:])
        lo = np.maximum(lo, r0) - r0; hi = np.minimum(hi, r1) - r0
        ok = (hi > lo).all(1)
        mask = np.zeros(ri.shape, bool)
        for l, h in zip(lo[ok], hi[ok]):
            mask[l[0]:h[0], l[1]:h[1], l[2]:h[2]] = True
        ni, nc, nattr = load(a.near, reg)
        res["near_points"] = {"points_in_region": int(ok.sum()), "radius": a.radius, "covered_voxels": int(mask.sum()),
                              "single_pass": {"zarr_ink3d": nattr, **log_stats(a.near_log)},
                              "vs_full_ref_at_points": {"ink": diff(ni, ri, mask), "coverage": diff(nc, rc, mask)}}
        if a.near_blocks:
            bi, bc, battr = load(a.near_blocks, reg)
            res["near_points"]["blocks"] = {"zarr_ink3d": battr, **log_stats(a.near_blocks_log)}
            res["near_points"]["blocks_vs_full_ref_at_points"] = {"ink": diff(bi, ri, mask), "coverage": diff(bc, rc, mask)}
            res["near_points"]["single_pass_vs_blocks_everywhere"] = {"ink": diff(ni, bi), "coverage": diff(nc, bc)}
    tol = 1
    res["verdict"] = {"single_pass_within_1_255": res["single_pass_vs_ref"]["ink"]["max_abs_diff_uint8"] <= tol,
                      "single_pass_bit_identical": res["single_pass_vs_ref"]["ink"]["voxels_differ"] == 0}
    if a.near:
        res["verdict"]["near_points_within_1_255_at_points"] = res["near_points"]["vs_full_ref_at_points"]["ink"]["max_abs_diff_uint8"] <= tol
        res["verdict"]["near_points_bit_identical_at_points"] = res["near_points"]["vs_full_ref_at_points"]["ink"]["voxels_differ"] == 0
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"verdict": res["verdict"], "sp_vs_ref": res["single_pass_vs_ref"]["ink"],
                      "crops": [res["ref"]["crops"], res["single_pass"]["crops"]],
                      "near": res.get("near_points", {}).get("vs_full_ref_at_points")}))


if __name__ == "__main__":
    main()
