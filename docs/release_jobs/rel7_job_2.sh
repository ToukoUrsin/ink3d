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
# ---- REL7 job 2: env/run_reserved.sh on a thin slab of each of the six reserved scrolls with the hand-made umbilicus, the same
# box with our old estimate, and the label-free recto check (docs/umbilicus_side_check.py).
NAME=${RUN_NAME:-ves-rel7-2}
mkdir -p $O/slab $J/z
PYI="sudo docker run --rm -v $J:/j -v $O:/o -w /opt/ink3d --entrypoint python ink3d"
$PYI /j/box.py > $O/slab/boxes.tsv; cat $O/slab/boxes.tsv
S0=$(date +%s)
while read -r s vol z0 y0 x0 z1 y1 x1; do
  t=$(date +%s)
  sudo docker run --rm --gpus all -v $J/z:/out ink3d reserved $s --out /out/new -- --bbox $z0 $y0 $x0 $z1 $y1 $x1 > $O/slab/new_$s.txt 2>&1 < /dev/null
  echo "new $s rc=$? s=$(( $(date +%s) - t ))" | tee -a $O/slab/timing.txt
  t=$(date +%s)
  sudo docker run --rm --gpus all -v $J/z:/out ink3d infer --volume $vol --umbilicus data/umb/estimated_core/$s.json \
    --bbox $z0 $y0 $x0 $z1 $y1 $x1 --out /out/old/$s.zarr > $O/slab/old_$s.txt 2>&1 < /dev/null
  echo "old $s rc=$? s=$(( $(date +%s) - t ))" | tee -a $O/slab/timing.txt
  $PYI /j/slabcmp.py $s >> $O/slab/compare.jsonl 2>> $O/slab/compare.err
  tail -1 $O/slab/compare.jsonl
  cp $J/z/new/logs/* $O/slab/ 2>/dev/null
done < $O/slab/boxes.tsv
echo "slabs s=$(( $(date +%s) - S0 ))" | tee -a $O/slab/timing.txt
runinfo "$NAME: docker build (default) + env/run_reserved.sh SCROLL -- --bbox (thin slab) for the six scrolls with a hand-made umbilicus, the same boxes with data/umb/estimated_core/, and docs/umbilicus_side_check.py" "one L40S"
echo SLABSDONE
