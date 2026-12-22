#!/bin/bash
# Ablation against the base the entry builds on (Grudgeboy/incrop-3d-ink), per-stage profile, --seamless cost and a
# whole-segment column render, in one GPU job inside the ink3d image:
#   docker run --rm --gpus all -v $PWD/out:/out --entrypoint bash ink3d bench/run_ablation.sh
# Writes into /out (OUT): abl/ (bench0841 json + npz per config), fig2877_fast.png + fig2877_tiles.json,
# profile_stages.json, seam/ (infer.py default vs --seamless on one PHerc0841 bbox), render_w00/ (column images),
# ablation.md (bench/ablation_table.py), progress (step log with wall times).
#
# 0. the repro tests (GPU rule test in quality mode on real crops, weights read offline at the pinned revisions)
# 1. #2877 bench (3 segments, one process each), --blend-stride 128 (infer.py --seamless blending), offsets -12..12,
#    --voxel-order (adds infer.py's interpolation order as _vox keys), configs bench/cfg_ablation.json:
#      A_stock        unmodified incrop-3d-ink: its surface pass (w27), its read_ink with reader-v3, its slab -1..2
#      B_ours_rv3     same sheets, our batched read (read_fast) with reader-v3, no context, no TTA, default slab
#      C_draft        reader argus-v3 instead of reader-v3 (= infer.py --mode draft)
#      C2_draft_w27b  C with the batched surface windows (w27b) the entry uses (informational: w27 vs w27b)
#      D_ctx          + reader context on the whole height field (ctx -1)
#      quality_v21    + dihedral TTA x8 (= infer.py --mode quality_v21)
#      quality        + recto slab -4..3 (= infer.py --mode quality, now named alt_argus; the entry until 20.12.2026, now --mode entry = this with reader-v3)
#      fast           quality without TTA (= infer.py --mode fast)
#    The column render (step 4) runs on the GPU at the same time; the bench's own seconds are therefore not timings.
# 2. bench/profile_stages.py: seconds per stage on 12 real #2877 crops, quality and fast (GPU otherwise idle)
# 3. infer.py --mode quality on the 512x768x768 PHerc0841 bbox (13696 2304 2432 14208 3072 3200) at --block 1024,
#    default and --seamless, one after another (GPU otherwise idle): wall time, crops, seconds per crop, and the
#    voxel difference between the two outputs (seam/seamless.json)
# 4. bench/render_seg.py --mode quality on the whole #2877 w00 segment (9.366 um mesh, --ds 2, stride 192, offsets
#    -4..4): official reader-v3 map | ours on the same canvas (render_w00/column_*.png)
# 5. bench/ablation_table.py -> ablation.md
set -o pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/out}; W=${WEIGHTS:-/root/weights}
mkdir -p $OUT/abl $OUT/seam
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $OUT/progress; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee $OUT/gpu.txt
SEGS="20260220213127-w00 20260220214732-auto_grown_20260220144552896 20260221022814-auto_grown_20260220174252405"
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr

log "0 tests start"
INK3D_REQUIRE_GPU=1 python -m pytest -q tests/test_rules.py tests/test_smoke.py tests/test_infer.py > $OUT/tests.txt 2>&1 \
  && log "0 tests passed: $(tail -n 1 $OUT/tests.txt)" || log "0 tests FAILED: $(tail -n 1 $OUT/tests.txt)"

log "1 bench start (+ render in parallel)"
t0=$(date +%s); i=0; PIDS=""
for SEG in $SEGS; do
  BENCH_OFFSETS=-12,12 python bench/bench0841.py --bridge incrop --incrop-readers argusv3,readerv3 --umbilicus bench/umb0841.json \
     --weights-dir $W --cache $OUT/abl/cache0841 --configs bench/cfg_ablation.json --blend-stride 128 --voxel-order \
     --segments $SEG --out $OUT/abl/abl_$i.json > $OUT/abl/abl_$i.log 2>&1 &
  PIDS="$PIDS $!"; i=$((i+1))
done
render() {
  python bench/render_seg.py --sample PHerc0841 --volid 20250821151531 --um 9.366 --segment 20260220213127-w00 --ds 2 \
     --stride 192 --offsets=-4,4 --umbilicus bench/umb0841.json --weights-dir $W --mode quality --out $OUT/render_w00 \
     > $OUT/render_w00.log 2>&1
}
tr=$(date +%s); render & RPID=$!
BFAIL=0; for P in $PIDS; do wait $P || BFAIL=1; done
log "1 bench done wall_s=$(( $(date +%s) - t0 )) fail=$BFAIL"
python bench/fig2877.py $OUT/abl fast > $OUT/fig2877.log 2>&1 && cp $OUT/abl/fig2877_fast.png $OUT/abl/fig2877_tiles.json $OUT/ \
  || log "fig2877 FAILED"
RFAIL=0; wait $RPID || RFAIL=1
log "4 render done wall_s=$(( $(date +%s) - tr )) fail=$RFAIL"

log "2 profile start"
t0=$(date +%s)
python bench/profile_stages.py --weights-dir $W --n 12 --out $OUT/profile_stages.json > $OUT/profile_stages.log 2>&1 || log "profile FAILED"
log "2 profile done wall_s=$(( $(date +%s) - t0 ))"

log "3 seamless cost start"
BBOX="13696 2304 2432 14208 3072 3200"
for V in default seamless; do
  S=""; [ $V = seamless ] && S="--seamless"
  t0=$(date +%s)
  python -m ink3d.infer --weights-dir $W --volume $VOL --umbilicus bench/umb0841.json --mode quality $S \
     --block 1024 --bbox $BBOX --out $OUT/seam/$V.zarr > $OUT/seam/$V.log 2>&1 || log "infer $V FAILED"
  echo "{\"variant\": \"$V\", \"wall_s\": $(( $(date +%s) - t0 ))}" > $OUT/seam/$V.time.json
  log "3 infer $V done wall_s=$(( $(date +%s) - t0 ))"
done
python - $OUT/seam "$BBOX" <<'EOF' > $OUT/seam/compare.log 2>&1 || log "seamless compare FAILED"
import json, sys
from pathlib import Path
import numpy as np, zarr
d = Path(sys.argv[1]); z0, y0, x0, z1, y1, x1 = map(int, sys.argv[2].split())
res = {"bbox": [z0, y0, x0, z1, y1, x1], "block": 1024, "mode": "quality"}
arrs = {}
for v in ("default", "seamless"):
    t = json.loads((d / f"{v}.time.json").read_text())
    done = [json.loads(l) for l in open(d / f"{v}.log") if l.startswith("{") and '"done"' in l]
    blocks = [json.loads(l) for l in open(d / f"{v}.log") if l.startswith('{"block"')]
    crops = done[-1]["crops"] if done else sum(b["crops"] for b in blocks)
    skipped = sum(b.get("skipped_empty", 0) for b in blocks)
    infer_s = done[-1]["sec"] if done else None
    res[v] = {"wall_s": t["wall_s"], "infer_s": infer_s, "crops": crops, "skipped_empty": skipped,
              "s_per_crop": round(infer_s / crops, 3) if infer_s and crops else None}
    from ink3d.infer import open_output
    arrs[v] = np.asarray(open_output(d / f"{v}.zarr")[0][z0:z1, y0:y1, x0:x1])
a, b = (arrs[k].astype(np.int16) for k in ("default", "seamless"))
diff = np.abs(a - b)
m = 128
inner = (slice(m, -m),) * 3
res["voxels_differ_frac"] = round(float((diff > 0).mean()), 4)
res["voxels_differ_frac_inner"] = round(float((diff[inner] > 0).mean()), 4)
res["max_abs_diff_uint8"] = int(diff.max()); res["mean_abs_diff_uint8_nonzero"] = round(float(diff[(a > 0) | (b > 0)].mean()), 3)
D, S = res["default"], res["seamless"]
if D["infer_s"] and S["infer_s"]:
    res["factor_wall_this_bbox"] = round(S["infer_s"] / D["infer_s"], 3)
    res["factor_crops_this_bbox"] = round(S["crops"] / D["crops"], 3)
    # whole volume at --block 1024 (crop 256, step 128): per axis (1024 + 256) / 128 = 10 crops instead of 8
    res["factor_whole_volume_block1024"] = round((10 / 8) ** 3 * S["s_per_crop"] / D["s_per_crop"], 3)
res["note"] = ("factor_wall_this_bbox: --seamless / default inference seconds on this bbox, which is smaller than one "
               "1024 block, so every crop that touches the bbox is computed (more than in a whole-volume run); "
               "factor_whole_volume_block1024 = (10/8)^3 crop ratio of a whole-volume run at --block 1024 times the measured "
               "seconds-per-crop ratio. voxels_differ_*: default vs --seamless output, inner = >= 128 voxels from the bbox faces.")
(d / "seamless.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
EOF
cp $OUT/seam/seamless.json $OUT/ 2>/dev/null

if [ $RFAIL = 1 ]; then
  log "4 render retry (GPU alone)"; t0=$(date +%s); render || log "render FAILED again"
  log "4 render retry done wall_s=$(( $(date +%s) - t0 ))"
fi

log "5 table"
python bench/ablation_table.py $OUT > $OUT/ablation.md 2> $OUT/ablation_table.log || log "table FAILED"
cat $OUT/ablation.md
log "all done"
