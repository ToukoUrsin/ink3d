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
# ---- REL7 job 3: PHerc1447 point sets of the second benchmark (labelled, below the reserved third) read with the hand-made
# umbilicus instead of our legacy estimate; everything else as bench/clean/run_clean.sh (points, configs, blending).
NAME=${RUN_NAME:-ves-rel7-3}
V=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
mkdir -p $O/auc/pts
D="sudo docker run --rm --gpus all -v $O/auc:/out -w /opt/ink3d -e BENCH_OFFSETS=-12,12 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python ink3d"
$D bench/clean/build_1447_tiles.py /out/pts --cache /out/cache > $O/auc/build_1447.log 2>&1
$D bench/prep1447.py /out/pts > $O/auc/prep1447.log 2>&1
$D -c "import json; json.dump([c for c in json.load(open('bench/cfg_clean.json')) if c['name'] == 'entry'], open('/out/cfg.json', 'w'))"
B="bench/bench0841.py --bridge incrop --incrop-readers readerv3 --weights-dir /root/weights --configs /out/cfg.json --blend-stride 128 --volume $V --umbilicus data/umb/handmade/PHerc1447.json"
$D $B --points /out/pts/PHerc1447_w058.npz /out/pts/PHerc1447_w060.npz --out /out/tiles.json > $O/auc/tiles.log 2>&1 &
$D $B --points /out/pts/points_w060_1.npz /out/pts/points_w060_0.npz --out /out/w060.json > $O/auc/w060.log 2>&1 &
$D $B --points /out/pts/points_w058_1.npz /out/pts/points_w058_0.npz --out /out/w058.json > $O/auc/w058.log 2>&1 &
wait
runinfo "$NAME: docker build (default) + bench/bench0841.py on the PHerc1447 point sets of ink3d clean with --umbilicus data/umb/handmade/PHerc1447.json (the clean run uses data/umb/estimated/PHerc1447.json)" "one L40S"
tail -n 2 $O/auc/tiles.log $O/auc/w060.log $O/auc/w058.log
echo AUCDONE
