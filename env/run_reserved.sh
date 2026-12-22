#!/bin/bash
# The entry on the 13 reserved regions of the 3D Ink Prize, one command per scroll, from data/reserved_manifest.json
# (bench/reserved_manifest.py: volume URL, umbilicus file, 128-aligned --zroi, crop count, L40S-hour estimate).
#
#   bash env/run_reserved.sh SCROLL|all [--workers N] [--worker i] [--gpus "0 1 .."] [--dry-run] [--out DIR]
#                            [--runner docker|direct] [--image NAME] [--no-remote-check] [-- EXTRA_INFER_ARGS]
#   docker run --rm --gpus all -v $PWD/out:/out ink3d reserved SCROLL|all ...     (the same, inside the image)
#
# What it runs, per scroll: infer.py with the entry's defaults (--mode entry --seamless, single pass: every crop of the grid
# computed once) on the volume's whole cross-section for z in [floor(z_reserved_exact / 128) * 128, shape_z), as
# --worker i --workers N, always with --resume (a killed or interrupted worker is restarted with the same command: it
# continues after its last checkpoint; a finished one only retries the merge of the chunk layers it shares). The
# output is OUT/<scroll>.zarr (OME-Zarr, arrays ink and coverage; ink3d/infer.py), logs OUT/logs/<scroll>_w<i>.log.
# The first slices_below_reserved (< 128) slices of the output lie below the reserved start (128 alignment) and are not
# reserved. SCROLL = all runs the scrolls one after another.
#   --workers N  split each scroll into N workers (disjoint ranges of crop rows; the only safe way to share one output)
#   --worker i   run only worker i of N here (e.g. one per machine, all writing to the same shared OUT directory: the
#                single pass merges the chunk layers two workers share there); default: all N
#                workers on this machine, worker k on GPU k mod (number of GPUs)
#   --gpus "..." the GPU ids to use (default: all that nvidia-smi lists; with none visible, one per worker: 0..N-1)
#   --dry-run    check and print only: the manifest against ink3d/reserved.json, 128-aligned z, umbilicus files, crop size,
#                the volumes' level-0 shapes (network; --no-remote-check skips that), then every command with crops and
#                L40S-hour estimates. No GPU, no docker and no weights needed; runs on any machine with python3.
#   --runner     docker (default on a host): prints / runs "docker run ... ink3d infer ..." (DOCKER="sudo docker" to use
#                sudo); direct (default inside the image): "python -m ink3d.infer ..." in this tree.
#   --out DIR    output directory (default ./reserved_out on a host, /out/reserved in the image)
#   -- ARGS      passed on to infer.py (e.g. -- --acc-ram-gb 8 on a host with less RAM; same value for every worker)
# Umbilicus: official files where the organisers published one, else the CT-only estimate of python -m ink3d.umbilicus
# --method core (data/umb/estimated_core/, marked "estimated_core"; a WARNING with its fit spread is printed for each);
# replace the estimate by an official file when one exists (data/umb/official/<scroll>.json, then python3
# bench/reserved_manifest.py build). Cost: ~1,350 L40S-hours for all 13 with the single pass (see the dry run; the block
# schedule --no-single-pass needs x1.95); split with --workers / --worker. Resources per worker: one GPU (one crop at a
# time), --acc-ram-gb of RAM (default 16) and scratch disk under OUT/<scroll>.zarr/ink3d_sp (ink3d/infer.py, "Single pass").
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
PY=$(command -v python3 || command -v python) || { echo "env/run_reserved.sh needs python3"; exit 2; }
usage() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
TARGET=""; WORKERS=1; WORKER=""; DRY=0; OUT=""; RUNNER=""; GPUS=""; IMAGE=${IMAGE:-ink3d}; REMOTE=--remote; EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --workers) WORKERS=$2; shift 2 ;;
    --worker) WORKER=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --out) OUT=$2; shift 2 ;;
    --runner) RUNNER=$2; shift 2 ;;
    --image) IMAGE=$2; shift 2 ;;
    --no-remote-check) REMOTE=""; shift ;;
    -h|--help) usage ;;
    --) shift; EXTRA=("$@"); break ;;
    -*) echo "unknown option $1"; usage ;;
    *) [ -z "$TARGET" ] || usage; TARGET=$1; shift ;;
  esac
done
[ -n "$TARGET" ] || usage
case $WORKERS in ''|*[!0-9]*) echo "--workers must be a positive integer"; exit 2 ;; esac
[ "$WORKERS" -ge 1 ] || { echo "--workers must be >= 1"; exit 2; }
if [ -n "$WORKER" ]; then
  case $WORKER in *[!0-9]*) echo "--worker must be an integer"; exit 2 ;; esac
  [ "$WORKER" -lt "$WORKERS" ] || { echo "--worker $WORKER: must be below --workers $WORKERS"; exit 2; }
  MINE=$WORKER
else
  MINE=$(seq 0 $((WORKERS - 1)) | tr '\n' ' ')
fi
MINE=${MINE% }
if [ -z "$RUNNER" ]; then if [ -f /.dockerenv ]; then RUNNER=direct; else RUNNER=docker; fi; fi
case $RUNNER in docker|direct) ;; *) echo "--runner docker|direct"; exit 2 ;; esac
if [ -z "$OUT" ]; then if [ -f /.dockerenv ]; then OUT=/out/reserved; else OUT=$PWD/reserved_out; fi; fi
case $OUT in /*) ;; *) OUT=$PWD/$OUT ;; esac
GNOTE=""
if [ -z "$GPUS" ]; then
  GPUS=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ')
  if [ -z "${GPUS// /}" ]; then          # no GPU visible here (e.g. a dry run on a CPU machine): one GPU per worker assumed
    GPUS=$(seq 0 $((WORKERS - 1)) | tr '\n' ' '); GNOTE=" (no GPU visible here: one GPU per worker assumed)"
  fi
fi
GPUS=${GPUS% }
read -r -a GPU_ARR <<< "$GPUS"
DOCKER=${DOCKER:-docker}
XA=""; [ ${#EXTRA[@]} -gt 0 ] && XA=" ${EXTRA[*]}"
cd "$HERE"

DR=""; [ $DRY = 1 ] && DR=", DRY RUN (nothing is computed)"
echo "# env/run_reserved.sh $TARGET: runner $RUNNER, --workers $WORKERS, this machine runs worker(s) $MINE, GPUs $GPUS$GNOTE, out $OUT$DR"
echo "# manifest data/reserved_manifest.json (sha256 $(sha256sum data/reserved_manifest.json | cut -c1-16)...); infer.py defaults = the entry: --mode entry --seamless (single pass)"
PLAN=$("$PY" bench/reserved_manifest.py plan "$TARGET" $REMOTE); PRC=$?
echo "$PLAN" | grep -v '^ROW' | sed 's/^/# /'
if [ $PRC != 0 ]; then echo "RESERVED CHECK FAILED: see the CHECK FAIL lines above; nothing was run"; exit 1; fi

cmd_for() {  # $1 scroll $2 volume $3 umbilicus $4 z0 $5 z1 $6 worker $7 gpu
  local args="--volume $2 --umbilicus $3 --zroi $4 $5 --worker $6 --workers $WORKERS --resume"
  if [ $RUNNER = docker ]; then
    echo "$DOCKER run --rm --name ink3d_$1_w$6 --gpus device=$7 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $OUT:/out $IMAGE infer $args --out /out/$1.zarr$XA"
  else
    echo "CUDA_VISIBLE_DEVICES=$7 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m ink3d.infer --weights-dir ${WEIGHTS:-/root/weights} $args --out $OUT/$1.zarr$XA"
  fi
}

N=0; TOTC=0; FAIL=0; NEST=0
while IFS=$'\t' read -r tag s vol umb z0 z1 crops hours kind below spread nhigh nsl; do
  [ "$tag" = ROW ] || continue
  N=$((N + 1)); TOTC=$((TOTC + crops))
  per=$("$PY" -c "print(f'{$hours / $WORKERS:.1f}')")
  echo
  echo "== $s: $kind umbilicus $umb; --zroi $z0 $z1 ($((z1 - z0)) slices; reserved from z $((z0 + below)), the first $below below it are not reserved); $crops crops; ~$hours L40S-h (~$per h per worker with $WORKERS)"
  if [ "$kind" != official ]; then
    NEST=$((NEST + 1))
    echo "   WARNING: $s has no official umbilicus: the recto side comes from a CT-only estimate ($umb, python -m ink3d.umbilicus --method core); median fit spread over this z range $spread level-0 voxels, $nhigh of $nsl slices above 700 (docs/umbilicus_core_reserved.json, hand check docs/umb_check_$s.png). Use an official umbilicus file if one exists (data/umb/official/$s.json, then python3 bench/reserved_manifest.py build)."
  fi
  echo "   volume $vol"
  PIDS=(); k=0
  for i in $MINE; do
    g=${GPU_ARR[$((k % ${#GPU_ARR[@]}))]}; k=$((k + 1))
    c=$(cmd_for "$s" "$vol" "$umb" "$z0" "$z1" "$i" "$g")
    echo "   $c"
    if [ $DRY = 0 ]; then
      mkdir -p "$OUT/logs"
      echo "[$(date -u +%FT%TZ)] start $s worker $i gpu $g: $c" >> "$OUT/logs/run_reserved.log"
      bash -c "$c" > "$OUT/logs/${s}_w$i.log" 2>&1 &
      PIDS+=($!)
    fi
  done
  if [ $DRY = 0 ]; then
    [ $k -le ${#GPU_ARR[@]} ] || echo "   WARNING: $k workers on ${#GPU_ARR[@]} GPU(s): some share a GPU (each worker runs one crop at a time on its GPU)"
    j=0
    for p in "${PIDS[@]}"; do
      wait $p; rc=$?
      w=$(echo $MINE | cut -d' ' -f$((j + 1))); j=$((j + 1))
      echo "[$(date -u +%FT%TZ)] end $s worker $w rc=$rc" >> "$OUT/logs/run_reserved.log"
      tail -n 1 "$OUT/logs/${s}_w$w.log" | cut -c1-300 | sed "s/^/   worker $w rc=$rc: /"
      [ $rc = 0 ] || { FAIL=1; echo "   worker $w of $s FAILED (rc=$rc, $OUT/logs/${s}_w$w.log): rerun the same command (--resume continues after its last checkpoint)"; }
    done
  fi
done <<< "$PLAN"

TOTH=$("$PY" -c "print(f'{$TOTC * 6.19 / 3600:,.0f}')")
PERW=$("$PY" -c "print(f'{$TOTC * 6.19 / 3600 / $WORKERS:,.0f}')")
echo
echo "TOTAL $N scroll(s), $TOTC crops, ~$TOTH L40S-hours (single pass: each crop of the grid once, x 6.19 s; ~$PERW h per worker with $WORKERS)"
[ $NEST = 0 ] || echo "WARNING: $NEST scroll(s) run with a CT-only umbilicus estimate (estimated_core; see the WARNING lines above)"
if [ $DRY = 1 ]; then echo "DRY RUN OK: $N scroll(s) checked, commands above (nothing computed)"; exit 0; fi
if [ $FAIL = 0 ]; then echo "RESERVED RUN DONE: $N scroll(s), outputs in $OUT"; else echo "RESERVED RUN: some workers failed (see above)"; exit 1; fi
