#!/bin/bash
# #2877 scores of infer.py --mode quality_rv3 (reader-v3) next to --mode quality (argus-v3), report only. Written for the R3
# release, where quality was the entry and quality_rv3 the fallback; since 20.12.2026 quality_rv3 is the entry and
# env/repro.sh scores both itself (bench/cfg_entry.json), so this script is not needed for the entry.
#   bash bench/run_fallback_2877.sh OUT REPRO_OUT        (in the image: --entrypoint bash ink3d bench/run_fallback_2877.sh /o /r)
# bench0841.py exactly as env/repro.sh step 2 (3 segments in parallel on one GPU, blended stride 128 as infer.py --seamless,
# offsets -12..12), configs bench/cfg_fallback.json, reader reader-v3; then bench/fallback_rv3.py against the entry's npz of
# the repro run in REPRO_OUT (config quality) -> OUT/fallback_rv3_2877.json. REPRO_OUT/cache0841 is reused when present.
set -eo pipefail
cd "$(dirname "$0")/.."
OUT=$1; R=$2; W=${WEIGHTS:-/root/weights}; CACHE=${CACHE:-$R/cache0841}
mkdir -p "$OUT"
SEGS="20260220213127-w00 20260220214732-auto_grown_20260220144552896 20260221022814-auto_grown_20260220174252405"
t0=$(date +%s); i=0; PIDS=""
for SEG in $SEGS; do
  BENCH_OFFSETS=-12,12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python bench/bench0841.py --bridge incrop --incrop-readers readerv3 \
     --umbilicus bench/umb0841.json --weights-dir $W --cache $CACHE --configs bench/cfg_fallback.json --blend-stride 128 --segments $SEG \
     --out $OUT/b2877_rv3_$i.json > $OUT/b2877_rv3_$i.log 2>&1 &
  PIDS="$PIDS $!"; i=$((i+1))
done
F=0; for P in $PIDS; do wait $P || F=1; done
echo "fallback bench wall_s=$(( $(date +%s) - t0 ))" | tee $OUT/fallback_timing.txt
[ $F = 0 ] || { echo "fallback bench FAILED"; exit 1; }
python bench/fallback_rv3.py $OUT/fallback_rv3_2877.json --dir $OUT --entry-dir $R --config quality_rv3 --entry quality \
  --note "#2877: 3 segments (PR #2877 tiles), bench0841 runs of bench/run_fallback_2877.sh; entry npz from env/repro.sh."
