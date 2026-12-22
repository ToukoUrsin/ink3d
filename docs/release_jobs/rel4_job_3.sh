#!/bin/bash
# host side (vlaunch copies code.tgz, COMMIT, CODEHASH and this script into ~/job)
set -x
J=$HOME/job; O=$J/out
mkdir -p $O; cd $J
# the build context is exactly git archive of COMMIT (nothing added: the image's code hash must equal CODEHASH)
rm -rf src && mkdir src && tar xzf code.tgz -C src
START=$(date -u +%FT%TZ)
TOKEN=$(curl -s -X PUT http://169.254.169.254/latest/api/token -H "X-aws-ec2-metadata-token-ttl-seconds: 600")
ITYPE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-type)
LIFE=$(curl -s -H "X-aws-ec2-metadata-token: $TOKEN" http://169.254.169.254/latest/meta-data/instance-life-cycle)
t0=$(date +%s)
sudo docker build -t ink3d src > $O/build.log 2>&1; B=$?
BUILD_S=$(( $(date +%s) - t0 ))
echo "build exit=$B s=$BUILD_S" | tee $O/build_time.txt
[ $B = 0 ] || exit 1
nvidia-smi | tee $O/nvidia-smi.txt
IMG=$(sudo docker image inspect ink3d --format '{{.Id}}')
MLIST=$(grep -o "exporting manifest list sha256:[0-9a-f]*" $O/build.log | tail -1 | awk '{print $NF}')
GPU=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | head -1)
NGPU=$(nvidia-smi -L | wc -l)
# the code hash of the code inside the image (no .git there: tree walk), against the one computed on the box from COMMIT
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/code_hash.py --out /o/code_hash_image.txt --list /o/code_files_image.txt
CH=$(head -1 $O/code_hash_image.txt)
if [ "$CH" = "$(cat CODEHASH)" ]; then echo "code hash OK $CH" | tee -a $O/build_time.txt; else echo "CODE HASH MISMATCH image $CH expected $(cat CODEHASH)" | tee -a $O/build_time.txt; fi
runinfo() {  # $1 = run name, $2 = note
  python3 - "$1" "$2" <<EOF
import json, sys
json.dump({"run": sys.argv[1], "start_utc": "$START", "end_utc": "$(date -u +%FT%TZ)", "machine": "$ITYPE ($LIFE)",
           "gpu": "$NGPU x $GPU", "commit": "$(cat COMMIT)", "code_hash": "$CH", "image_id": "$IMG", "image_manifest_list": "$MLIST",
           "note": sys.argv[2]}, open("$O/run_info.json", "w"), indent=1)
EOF
}
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr

# ---- REL4 job 3 (release run of commit R4' = R4 + the infer.py values of job 1 in bench/expect_table.json), 4 L40S, fresh
# machine: GPU 0 = the one-command repro (must print REPRO PASS 12/12), then on its outputs overlap2877, negative control,
# bootstrap (#2877 + ablation steps); GPUs 1-3 meanwhile = infer.py (defaults = the entry: --mode quality_rv3 --seamless)
# over the whole #2877 w00 segment bbox as a balanced queue of single-block runs (largest first; same output as one run:
# --seamless does not depend on the block split), then bench/render_seg.py --from-zarr -> fig_0841_w00_infer; provenance.
NAME=${RUN_NAME:-ves-rel4-3}
mkdir -p $J/repro $J/abl $O/repro $O/w00 $J/w00zarr
tar xzf abl.tgz -C $J/abl
t1=$(date +%s)
sudo docker run --rm --gpus '"device=0"' -v $J/repro:/out ink3d > $O/repro.log 2>&1 &
RPID=$!
# w00 mesh points (--ds 4) -> bbox (128-aligned) and the --near-points set (radius 10 covers the --ds 2 render points +- 4 + 1)
sudo docker run --rm -v $O:/out --entrypoint python ink3d bench/render_seg.py --sample PHerc0841 --volid 20250821151531 --um 9.366 \
  --segment 20260220213127-w00 --ds 4 --umbilicus bench/umb0841.json --dump-points /out/w00/pts_ds4.npz --out /out/w00 > $O/w00/points.log 2>&1
BBOX=$(python3 -c "import json; print(*json.load(open('$O/w00/pts_ds4.json'))['bbox'])")
echo "w00 bbox $BBOX" | tee $O/w00/timing.txt
Q=$O/w00/queue.txt
sudo docker run --rm -v $O:/out -v $J/src/docs/release_jobs:/j --entrypoint python ink3d /j/plan_w00.py $BBOX /out/w00/pts_ds4.npz /out/w00/queue.txt | tee $O/w00/plan.json
cp $Q $O/w00/queue_initial.txt
pop() { flock $Q.lock sh -c "head -n 1 $Q; sed -i 1d $Q"; }
runner() {
  g=$1
  while true; do
    b=$(pop); [ -z "$b" ] && break
    echo "[$(date -u +%T)] gpu $g start block $b" >> $O/w00/queue.log
    sudo docker run --rm --gpus device=$g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $O:/out -v $J/w00zarr:/z ink3d infer \
      --volume $VOL --umbilicus bench/umb0841.json --bbox $b --near-points /out/w00/pts_ds4.npz --near-radius 10 \
      --out /z/w00.zarr >> $O/w00/queue_gpu$g.log 2>&1 || echo "FAIL gpu $g block $b" >> $O/w00/queue_fail.txt
    echo "[$(date -u +%T)] gpu $g done block $b" >> $O/w00/queue.log
  done
}
tw=$(date +%s)
runner 1 & R1=$!; sleep 20
runner 2 & R2=$!; sleep 20
runner 3 & R3=$!
wait $R1 $R2 $R3
WF=0; [ -s $O/w00/queue_fail.txt ] && WF=1
grep -h '"done": true' $O/w00/queue_gpu*.log > $O/w00/done_lines.txt
echo "w00 infer fail=$WF blocks_done=$(wc -l < $O/w00/done_lines.txt) crops=$(python3 -c "import json; print(sum(json.loads(l)['crops'] for l in open('$O/w00/done_lines.txt')))") s=$(( $(date +%s) - tw ))" | tee -a $O/w00/timing.txt
du -sh $J/w00zarr/w00.zarr | tee -a $O/w00/timing.txt
t2=$(date +%s)
sudo docker run --rm -v $O:/out -v $J/w00zarr:/z --entrypoint python ink3d bench/render_seg.py --sample PHerc0841 --volid 20250821151531 \
  --um 9.366 --segment 20260220213127-w00 --ds 2 --offsets=-4,4 --umbilicus bench/umb0841.json --from-zarr /z/w00.zarr \
  --out /out/w00/render > $O/w00/render.log 2>&1 || echo "render FAILED"
echo "w00 render s=$(( $(date +%s) - t2 ))" | tee -a $O/w00/timing.txt
tail -n 5 $O/w00/render.log
runinfo "$NAME: infer.py (defaults: --mode quality_rv3 --seamless) on the whole #2877 w00 segment bbox (GPUs 1-3) + bench/render_seg.py --from-zarr" \
  "bbox $BBOX, --near-points of the mesh (ds 4, radius 10); single-block infer.py runs (--bbox = one 1024 block) from a queue, largest first (docs/release_jobs/plan_w00.py), on GPUs 1-3 into one zarr (same output as one run: seamless does not depend on the block split); env/repro.sh ran on GPU 0 meanwhile"
cp $O/run_info.json $O/run_info_w00.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_w00.json --out $O/provenance_w00.json --map \
  docs/fig_0841_w00_infer.png=w00/render/column_infer.png docs/fig_0841_w00_infer_stats.json=w00/render/stats.json
wait $RPID; R=$?
REPRO_S=$(( $(date +%s) - t1 ))
echo "repro exit=$R s=$REPRO_S" | tee -a $O/build_time.txt
tail -n 30 $O/repro.log
(cd $J/repro && tar cf - --exclude=./cache0841 --exclude=./infer2877 .) | (cd $O/repro && tar xf -)
BENCH_S=$(sed -n 's/^bench wall_s=//p' $J/repro/timing.txt); INFER_S=$(sed -n 's/^infer wall_s=//p' $J/repro/timing.txt)
VERDICT=$(grep -E '^REPRO (PASS|FAIL)|^REPRO INCOMPLETE' $J/repro/table.txt | tail -1 | cut -c1-40)
NCHK=$(sed -n 's/^checked \([0-9]*\) of \([0-9]*\) values.*/\1 of \2/p' $J/repro/table.txt)
RCH=$(head -1 $J/repro/code_hash.txt)
{ echo "docker build: $BUILD_S s"
  echo "repro: $REPRO_S s (bench $BENCH_S s, infer.py path $INFER_S s; tests and figures the rest)"
  echo "host: AWS $ITYPE ($LIFE, 4x L40S, the repro alone on GPU 0 (docker --gpus device=0), the other three GPUs ran the w00 infer.py queue meanwhile), fresh machine, $(date -u +%d.%m.%Y), run $NAME, code hash $(echo $RCH | cut -c1-12) (--mode quality_rv3; $VERDICT, $NCHK checked against bench/expect_table.json)"
} > $O/repro_timing.txt
cat $O/repro_timing.txt
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/overlap2877.py /r docs/third_party/atlas-mini-h-allowed_windows.json \
  --cache /r/cache0841 --json /o/overlap2877.json > $O/overlap2877.log 2>&1 || echo "overlap2877 FAILED"
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/negative_control.py /r --out /o/negative_control.json \
  > $O/negative_control.log 2>&1 || echo "negative_control FAILED"
sudo docker run --rm -v $J/repro:/r -v $J/abl:/a -v $O:/o --entrypoint python ink3d bench/bootstrap.py --b2877 /r --ablation /a --out /o/bootstrap_A.json \
  > $O/bootstrap_A.log 2>&1 || echo "bootstrap FAILED"
runinfo "$NAME: docker build + env/repro.sh (the entry, quality_rv3) on GPU 0 + overlap2877 + negative_control + bootstrap (#2877)" \
  "repro.sh on GPU 0 (the w00 infer.py queue on GPUs 1-3 meanwhile); overlap2877 / negative_control / bootstrap after it (CPU) on its outputs; ablation npz from run ves-h2-abl"
cp $O/run_info.json $O/run_info_repro.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_repro.json --code-hash $J/repro/code_hash.txt --out $O/provenance_repro.json --map \
  docs/metrics_2877.json=repro/metrics.json docs/repro_table.txt=repro/table.txt docs/repro_timing.txt=repro_timing.txt \
  docs/fig2877.png=repro/fig2877_quality_rv3.png docs/fig2877_tiles.json=repro/fig2877_tiles.json \
  docs/negative_control.json=negative_control.json docs/bootstrap.json=bootstrap_A.json docs/overlap2877.json=overlap2877.json
echo "repro=$R verdict=$VERDICT w00fail=$WF"
case "$VERDICT" in "REPRO PASS"*) [ $WF = 0 ];; *) exit 2;; esac
