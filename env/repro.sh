#!/bin/bash
# Container entry point (docker run --rm --gpus all -v $PWD/out:/out ink3d [COMMAND]):
#   (none)   0. code hash of the image's code (bench/code_hash.py) -> /out/code_hash.txt (+ per-file list /out/code_files.txt);
#               recompute it on a checkout to tie this run's outputs to that code
#            1. tests: tests/test_rules.py, test_smoke.py, test_infer.py (the GPU rule test must run: INK3D_REQUIRE_GPU=1).
#               dev/student/test_student.py (the abandoned student/unroll path, not part of the entry) is not run here.
#               Then env/run_reserved.sh all --dry-run (the 13 reserved-region commands, checked without computing:
#               manifest vs ink3d/reserved.json, 128-aligned z, umbilicus files, crop size <= 2.5 mm) -> /out/reserved_dry_run.txt
#            2. #2877 benchmark (bench/bench0841.py, configs of bench/cfg_entry.json: entry = THE ENTRY (reader-v3), blended
#               exactly as infer.py --seamless, offsets -12..12). alt_argus (the same with argus-v3, which is not named on
#               the prize page; report only) runs only when the image has argus-v3 (docker build --build-arg WITH_ARGUS=1);
#               the default image does not, and the run says so.
#            3. infer.py --mode entry (the entry) --seamless on the #2877 tile bboxes (bench/tiles2877_bbox.json, rounded
#               outward to multiples of 128), scored at the label points by bench/score_zarr.py. The voxel spacing comes
#               from the volume (its name, 9.366 um); no --spacing-um. By default with --near-points: infer.py computes only the crops whose
#               box comes within 13 voxels of a label point (617 crops instead of about 10x that for the whole bboxes),
#               to keep the check to about 1.5 h. Within that radius every voxel gets every crop that covers it, so the
#               values at the scored points (offsets -12..12) are identical to a full --seamless run of the bbox
#               (tests/test_infer.py checks this); the rest of the zarr is incomplete and is not scored.
#               INFER_FULL=1 runs the whole bboxes instead (full --seamless blocks; slower, same scores).
#            4. bench/check_table.py: checks the entry's values (mode entry), bench and infer.py, point and +-4 per segment
#               (12 values) against bench/expect_table.json; argus-v3 (alt_argus) is printed when present, never checked; full table ->
#               /out/table.txt, /out/metrics.json. A failed reserved dry run (step 1b) makes the verdict REPRO FAIL. PASS means this run reproduces the runs named in expect_table.json
#               "source" (by run name and code hash) within tol; it is a reproducibility check, not a proof of correctness.
#   infer .. python -m ink3d.infer ... (defaults = the entry: --mode entry, --seamless; see ink3d/infer.py)
#   clean    second benchmark (PHerc1447 / PHerc0846A) rebuilt from public sources and scored: bench/clean/run_clean.sh
#   reserved SCROLL|all [--workers N] [--worker i] [--dry-run] [--out DIR] ...: the entry on the reserved regions
#            (env/run_reserved.sh, data/reserved_manifest.json; inside the image it runs infer.py directly)
#   test     every test, including the abandoned student path's (dev/student)
set -o pipefail
OUT=${OUT:-/out}; mkdir -p $OUT
case "${1:-}" in
  infer) shift; exec python -m ink3d.infer --weights-dir /root/weights "$@" ;;
  clean) shift; exec bash bench/clean/run_clean.sh "$@" ;;
  reserved) shift; exec bash env/run_reserved.sh "$@" ;;
  test) exec python -m pytest -q tests dev/student ;;
esac
SEGS="20260220213127-w00 20260220214732-auto_grown_20260220144552896 20260221022814-auto_grown_20260220174252405"
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
python bench/code_hash.py --out $OUT/code_hash.txt --list $OUT/code_files.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee $OUT/gpu.txt
INK3D_REQUIRE_GPU=1 python -m pytest -q tests/test_rules.py tests/test_smoke.py tests/test_infer.py 2>&1 | tee $OUT/tests.txt | tail -n 5 \
  || { echo "TESTS FAILED"; exit 1; }
# 1b. the reserved-region commands, dry run (no compute; checks the manifest, alignment, umbilicus files, crop size)
#     A failed dry run fails the reproduction: bench/check_table.py reads $OUT/reserved_dry_run.txt and its verdict is
#     REPRO FAIL unless the file ends with "DRY RUN OK" (the run still goes on, so the other values are reported).
bash env/run_reserved.sh all --dry-run --runner docker > $OUT/reserved_dry_run.txt 2>&1 \
  && tail -n 2 $OUT/reserved_dry_run.txt || echo "RESERVED DRY RUN FAILED (see $OUT/reserved_dry_run.txt): the verdict will be REPRO FAIL"
# 2. bench (3 segments in parallel on one GPU); the argus-v3 alternative only when the image has argus-v3
if python -m ink3d.teachers has argusv3 /root/weights >/dev/null 2>&1; then
  CFG=bench/cfg_entry.json; READERS=readerv3,argusv3
  echo "argus-v3 present (image built with WITH_ARGUS=1): bench config alt_argus runs too (report only, not checked)"
else
  CFG=$OUT/cfg_entry_run.json; READERS=readerv3
  python -c "import json, sys; json.dump([c for c in json.load(open('bench/cfg_entry.json')) if c['name'] == 'entry'], open(sys.argv[1], 'w'), indent=1)" $CFG
  echo "argus-v3 not in this image (default build): bench config alt_argus is skipped (report only; docker build --build-arg WITH_ARGUS=1 adds it)"
fi
t0=$(date +%s); i=0; PIDS=""
for SEG in $SEGS; do
  BENCH_OFFSETS=-12,12 python bench/bench0841.py --bridge incrop --incrop-readers $READERS --umbilicus bench/umb0841.json \
     --weights-dir /root/weights --cache $OUT/cache0841 --configs $CFG --blend-stride 128 --segments $SEG \
     --out $OUT/b2877_$i.json > $OUT/b2877_$i.log 2>&1 &
  PIDS="$PIDS $!"; i=$((i+1))
done
wait $PIDS
echo "bench wall_s=$(( $(date +%s) - t0 ))" | tee $OUT/timing.txt
# 3. infer.py (the entry: --mode entry --seamless) on the #2877 tiles (one zarr per segment, one after another: three seamless 1024³ blocks do not fit one GPU together), then score the zarrs
t0=$(date +%s); INFER_FAIL=0
python bench/score_zarr.py --segments2877 --cache $OUT/cache0841 --dump-points $OUT/pts2877 > $OUT/pts2877.log 2>&1
for SEG in $SEGS; do
  BBOX=$(python -c "import json; b = json.load(open('bench/tiles2877_bbox.json'))['segments']['$SEG']['bbox']; print(*[v // 128 * 128 for v in b[:3]], *[-(-v // 128) * 128 for v in b[3:]])")
  NEAR="--near-points $OUT/pts2877/points_$SEG.npz"; [ "${INFER_FULL:-0}" = 1 ] && NEAR=""
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m ink3d.infer --weights-dir /root/weights --volume $VOL \
     --umbilicus bench/umb0841.json --mode entry --seamless --block 1024 --bbox $BBOX $NEAR \
     --out $OUT/infer2877/$SEG.zarr > $OUT/infer2877_$SEG.log 2>&1 || { echo "INFER FAILED on $SEG (see $OUT/infer2877_$SEG.log)"; INFER_FAIL=1; }
done
python bench/score_zarr.py --segments2877 --cache $OUT/cache0841 --zarr-dir $OUT/infer2877 --out $OUT/infer2877.json \
  --save-profiles > $OUT/infer2877_score.log 2>&1 || echo "SCORING infer.py OUTPUT FAILED (see $OUT/infer2877_score.log)"
echo "infer wall_s=$(( $(date +%s) - t0 ))" | tee -a $OUT/timing.txt
[ $INFER_FAIL = 0 ] || { echo "REPRO FAIL (infer.py)"; exit 1; }
# 4. figures and the check
python bench/fig2877.py $OUT entry
python bench/check_table.py $OUT | tee $OUT/table.txt
