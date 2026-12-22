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
# ---- REL5 job 3 (release run of commit R5), 4 L40S, fresh machine: the entry (infer.py defaults: --mode entry --seamless
# --block 1024) on the whole PHerc0211 cross-section z 8704-9216 (every y/x, no --near-points; not reserved: the reserved
# third starts at z 12944), 4 processes --worker i --workers 4 (one per GPU) into one zarr; worker 0 killed after ~30 min
# (docker kill = SIGKILL) and restarted with --resume; report (docs/release_jobs/full_slab_0211_report.py) + axial figure
# at z 8960 (bench/fig_volume.py). Meanwhile on GPU 0 (next to worker 0): the GPU tests (pytest tests,
# INK3D_REQUIRE_GPU=1: the GPU tests must run) -> docs/gpu_tests.txt. Same as REL3 job 3 (then --mode quality, argus-v3).
NAME=${RUN_NAME:-ves-rel5-3}
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr
Z0=8704; Z1=9216; S=$O/slab; Z=$J/slabz
mkdir -p $S $Z
runw() {  # $1 = gpu, $2 = tag, $3.. = extra args
  g=$1; tag=$2; shift 2
  s=$(date +%s)
  sudo docker run --rm --name $tag --gpus device=$g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $Z:/z ink3d infer \
    --volume $VOL --umbilicus data/umb/official/PHerc0211.json --zroi $Z0 $Z1 --worker $g --workers 4 --out /z/slab.zarr "$@" \
    > $S/$tag.log 2>&1
  rc=$?
  echo "$tag rc=$rc start=$s end=$(date +%s)" >> $S/times.txt
}
runw 0 w0 & P0=$!
sleep 30
runw 1 w1 & P1=$!
runw 2 w2 & P2=$!
runw 3 w3 & P3=$!
# GPU tests on GPU 0 next to worker 0
tg=$(date +%s)
sudo docker run --rm --gpus device=0 -e INK3D_REQUIRE_GPU=1 --entrypoint python ink3d -m pytest -q tests > $O/gpu_tests.log 2>&1; GT=$?
{ echo "pytest tests with INK3D_REQUIRE_GPU=1 (GPU tests must run, not skip), in the image of run $NAME, on GPU 0 of $ITYPE ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)), next to slab worker 0; exit $GT, $(( $(date +%s) - tg )) s"
  cat $O/gpu_tests.log; } > $O/gpu_tests.txt
tail -n 3 $O/gpu_tests.txt
# kill worker 0 at ~30 min after its start (if it is still running), snapshot its done markers + their chunks, restart it with --resume
sleep $(( 1800 - ( $(date +%s) - tg ) - 30 > 0 ? 1800 - ( $(date +%s) - tg ) - 30 : 0 ))
if sudo docker ps --format '{{.Names}}' | grep -qx w0; then
  date -u +%FT%TZ > $S/kill_time.txt
  sudo docker kill w0
  wait $P0
  sudo python3 src/docs/release_jobs/full_slab_0211_report.py snapshot $Z/slab.zarr 0 4 $Z0 $Z1 $S/kill_snapshot.json 1024 || echo "snapshot FAILED"
  python3 -c "import json; d=json.load(open('$S/kill_snapshot.json')); print('w0 markers at kill', len(d['marker_blocks']), 'chunks', len(d['chunk_sha256']))"
  runw 0 w0r --resume & P0=$!
else
  echo "worker 0 already finished before the kill time: no resume test" | tee $S/kill_time.txt
fi
wait $P0 $P1 $P2 $P3
cat $S/times.txt
du -sb $Z/slab.zarr | tee $S/du.txt; du -sh $Z/slab.zarr | tee -a $S/du.txt
sudo python3 src/docs/release_jobs/full_slab_0211_report.py report $S $Z/slab.zarr $O/full_slab_0211.json > $S/report.log 2>&1 || echo "report FAILED"
tail -n 40 $S/report.log
for t in w0 w0r w1 w2 w3; do [ -f $S/$t.log ] && { echo "==== $t.log ($(grep "^$t " $S/times.txt))"; cat $S/$t.log; }; done > $O/full_slab_0211_logs.txt
# figure: axial slice z 8960, CT at level 2 (x4 coarser) with ink > 0.5 (ink every 4th voxel), whole cross-section
SH=$(sudo docker run --rm -v $Z:/z --entrypoint python ink3d -c "import zarr; print(*zarr.open_group('/z/slab.zarr', mode='r')['ink'].shape)")
read D H W <<< "$SH"
sudo docker run --rm -v $Z:/z -v $O:/o --entrypoint python ink3d bench/fig_volume.py $VOL /z/slab.zarr $Z0 0 0 $Z1 $H $W /o/fig_0211_slab.png \
  --axial-only --z 8960 --level 2 --title "PHerc0211 " > $O/fig_0211.log 2>&1 || echo "fig FAILED"
cat $O/fig_0211.log
runinfo "$NAME: infer.py (defaults: --mode entry --seamless --block 1024) on the whole PHerc0211 cross-section z $Z0-$Z1, --worker i --workers 4 on 4 GPUs, worker 0 killed after ~30 min and restarted with --resume; + bench/fig_volume.py z 8960; GPU tests (pytest tests, INK3D_REQUIRE_GPU=1) on GPU 0 meanwhile" \
  "report by docs/release_jobs/full_slab_0211_report.py (from the job dir, = the committed file)"
cp $O/run_info.json $O/run_info_slab.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_slab.json --out $O/provenance_slab.json --map \
  docs/full_slab_0211.json=full_slab_0211.json docs/full_slab_0211_logs.txt=full_slab_0211_logs.txt docs/fig_0211_slab.png=fig_0211_slab.png \
  docs/gpu_tests.txt=gpu_tests.txt
python3 -c "import json; r=json.load(open('$O/full_slab_0211.json')); print('resume pass', r['resume_test']['pass'], 'blocks', r['blocks'], 'crops', r['crops'], 'wall_h', r['wall_h'], 'mode', r['zarr_ink3d_attrs'])"
echo "gpu_tests=$GT"
grep -q '"pass": true' $O/full_slab_0211.json && [ $GT = 0 ]
