#!/bin/bash
# Second benchmark (confirmation set), rebuilt from public sources and scored, in one command inside the ink3d image:
#   docker run --rm --gpus all -v $PWD/out:/out ink3d clean        (results in /out/clean)
# 0. code hash of the image's code (bench/code_hash.py) -> /out/code_hash.txt and OUT/code_hash.txt (+ code_files.txt)
# 1. point sets: PHerc1447 w058/w060 tiles (build_1447_tiles.py) and 600x2400-px windows (bench/prep1447.py) from the HF
#    YoussefMoNader refined labels; PHerc0846A 7 sheets (build_846a.py) from the HercUeNet hand labels
# 2. PHerc0846A umbilicus estimated from the scan (python -m ink3d.umbilicus); PHerc1447 uses data/umb/estimated/PHerc1447.json
# 3. bench0841.py --points, configs bench/cfg_clean.json (entry = THE ENTRY = infer.py --mode entry (reader-v3);
#    A_stock = incrop-3d-ink as published (report only, not checked); and ONLY when the image has argus-v3 (docker build
#    --build-arg WITH_ARGUS=1; the default image does not): alt_argus = infer.py --mode alt_argus (the entry with argus-v3,
#    not named on the prize page), alt_argus_fast = without the TTA x8, alt_argus_v21 = with the previous slab, info_*
#    slabs of alt_argus, all report only), blended stride 128 as infer.py --seamless, offsets -12..12
# 4. 2D positive control on the same tiles (control2d.py prep / run / analyze; reader-v3, + argus-v3 when present)
# 5. OUT/second_benchmark.json in the format of docs/second_benchmark.json (summarize.py)
# 6. check against bench/clean/expect_clean.json (checked: the entry, point and max4 per set, and the 2D control's
#    reader-v3 column per set, tolerance 0.01; the argus-v3 rows are report only, compared when present; stock_incrop
#    printed as report only): prints CLEAN PASS or CLEAN FAIL (exit 1), table in OUT/check_clean.txt
#  CLEAN_GPUS="0 1 2 3" (optional, two or more CUDA devices): step 3 runs one bench process per point set (13), spread
#  round-robin over these devices, instead of three processes on the first GPU. Every point set is scored on its own
#  in either case (bench0841 --points handles each file independently), so the numbers are the same; it only waits less.
set -eo pipefail
cd "$(dirname "$0")/../.."
read -r -a GPUS <<< "${CLEAN_GPUS:-}"
OUT=${OUT:-/out}/clean; CACHE=${CACHE:-$OUT/cache}; W=${WEIGHTS:-/root/weights}
mkdir -p $OUT/pts $OUT/bench
python bench/code_hash.py --out $OUT/code_hash.txt --list $OUT/code_files.txt
cp $OUT/code_hash.txt $OUT/../code_hash.txt
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
V1447=$S3/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
V846=$S3/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a $OUT/progress; }
if python -m ink3d.teachers has argusv3 $W >/dev/null 2>&1; then
  CFG=bench/cfg_clean.json; READERS=readerv3,argusv3
  log "argus-v3 present (image built with WITH_ARGUS=1): the alt_argus* rows run too (report only, not checked)"
else
  CFG=$OUT/cfg_clean_run.json; READERS=readerv3
  python -c "import json, sys; c = [x for x in json.load(open('bench/cfg_clean.json')) if x.get('stock') or x.get('reader') == 'readerv3']; json.dump(c, open(sys.argv[1], 'w'), indent=1); print('configs', [x['name'] for x in c])" $CFG
  log "argus-v3 not in this image (default build): the alt_argus* rows are skipped (report only; docker build --build-arg WITH_ARGUS=1 adds them); configs $(python -c "import json, sys; print(','.join(x['name'] for x in json.load(open(sys.argv[1]))))" $CFG)"
fi
log "points"
python bench/clean/build_1447_tiles.py $OUT/pts --cache $CACHE > $OUT/build_1447.log 2>&1
python bench/clean/build_846a.py $OUT/pts --cache $CACHE > $OUT/build_846a.log 2>&1
python bench/prep1447.py $OUT/pts > $OUT/prep1447.log 2>&1
log "umbilicus PHerc0846A"
python -m ink3d.umbilicus --volume $V846 --out $OUT/umb_PHerc0846A.json > $OUT/umb846.log 2>&1
log "bench"
B="bench/bench0841.py --bridge incrop --incrop-readers $READERS --weights-dir $W --configs $CFG --blend-stride 128"
export BENCH_OFFSETS=-12,12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ ${#GPUS[@]} -ge 2 ]; then
  i=0; PIDS=""
  for f in $OUT/pts/points_w05*_*.npz $OUT/pts/points_w06*_*.npz $OUT/pts/PHerc1447_w058.npz $OUT/pts/PHerc1447_w060.npz $OUT/pts/PHerc0846A_*.npz; do
    case $(basename $f) in PHerc0846A_*) U=$OUT/umb_PHerc0846A.json; V=$V846 ;; *) U=data/umb/estimated/PHerc1447.json; V=$V1447 ;; esac
    n=$(basename $f .npz)
    CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} python $B --umbilicus $U --volume $V --points $f --out $OUT/bench/s_$n.json \
      > $OUT/bench/s_$n.log 2>&1 &
    PIDS="$PIDS $!"; i=$((i + 1))
  done
  BF=0; for P in $PIDS; do wait $P || BF=1; done
  [ $BF = 0 ] || { log "bench FAILED"; exit 1; }
else
python $B --umbilicus data/umb/estimated/PHerc1447.json --volume $V1447 --points $OUT/pts/PHerc1447_w058.npz $OUT/pts/PHerc1447_w060.npz \
  --out $OUT/bench/c1447.json > $OUT/bench/c1447.log 2>&1 &
P1=$!
python $B --umbilicus data/umb/estimated/PHerc1447.json --volume $V1447 --points $OUT/pts/points_w05*_*.npz $OUT/pts/points_w06*_*.npz \
  --out $OUT/bench/w1447.json > $OUT/bench/w1447.log 2>&1 &
P2=$!
python $B --umbilicus $OUT/umb_PHerc0846A.json --volume $V846 --points $OUT/pts/PHerc0846A_*.npz \
  --out $OUT/bench/c846a.json > $OUT/bench/c846a.log 2>&1 &
P3=$!
wait $P1 && wait $P2 && wait $P3
fi
log "2D control"
python bench/clean/control2d.py prep $OUT/pts $OUT/c2d_prep --cache $CACHE > $OUT/c2d_prep.log 2>&1
python bench/clean/control2d.py run $OUT/c2d_prep $OUT/c2d_run --weights-dir $W > $OUT/c2d_run.log 2>&1
python bench/clean/control2d.py analyze $OUT/c2d_run $OUT/pts $OUT/control2d.json --umbilicus-846 $OUT/umb_PHerc0846A.json \
  > $OUT/c2d_analyze.log 2>&1
log "summary"
python bench/clean/summarize.py $OUT/second_benchmark.json --bench-dir $OUT/bench --control2d $OUT/control2d.json | tee $OUT/summary.txt
log "check"
RC=0; python bench/clean/check_clean.py $OUT/second_benchmark.json | tee $OUT/check_clean.txt || RC=1
log "done"
exit $RC
