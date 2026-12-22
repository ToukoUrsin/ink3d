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
# ---- REL5 job 2 (release run of commit R5), one L40S, fresh machine: ink3d clean (bench/clean/run_clean.sh, default
# single-GPU path) in the default image (no argus-v3): checked = the entry per set + the 2D control's reader-v3 column
# (35 values); the argus-v3 rows are absent (report only); A_stock = incrop-3d-ink as published, report only. Then on its
# outputs overlap_second.py and the bootstrap (second benchmark); provenance.
NAME=${RUN_NAME:-ves-rel5-2}
mkdir -p $O/clean $J/cw
sudo docker run --rm --entrypoint python ink3d -m ink3d.teachers has argusv3 | tee $O/argus_in_image.txt
t2=$(date +%s); C0=$(date -u +%FT%TZ)
sudo docker run --rm --gpus all -v $J/cw:/out ink3d clean > $O/clean.log 2>&1; C=$?
CLEAN_S=$(( $(date +%s) - t2 ))
echo "clean exit=$C s=$CLEAN_S" | tee -a $O/build_time.txt
(cd $J/cw/clean && tar cf - --exclude=./cache .) | (cd $O/clean && tar xf -)
tail -n 30 $O/clean/check_clean.txt
CV=$(grep -E '^CLEAN (PASS|FAIL)' $O/clean/check_clean.txt | tail -1)
NCV=$(sed -n 's/^checked \([0-9]*\) values.*/\1/p' $O/clean/check_clean.txt)
CCH=$(head -1 $J/cw/clean/code_hash.txt)
{ echo "docker build: $BUILD_S s (default build: WITH_ARGUS=0, no argus-v3 in the image)"
  echo "ink3d clean (bench/clean/run_clean.sh, default single-GPU path, alone on the GPU): $CLEAN_S s ($C0 .. $(date -u +%FT%TZ)); step times (UTC):"
  sed 's/^/  /' $O/clean/progress
  echo "host: AWS $ITYPE ($LIFE, 1x L40S, 16 vCPU), fresh machine, $(date -u +%d.%m.%Y), run $NAME, code hash $(echo $CCH | cut -c1-12) ($CV, $NCV values checked against bench/clean/expect_clean.json; argus-v3 rows absent, report only)"
} > $O/clean_timing.txt
cat $O/clean_timing.txt
W=docs/third_party/atlas-mini-h-allowed_windows.json
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/overlap_second.py /o/clean $W /o/overlap_second_benchmark.json \
  --also alt_argus A_stock > $O/overlap_second.log 2>&1 || echo "overlap_second FAILED"
tail -n 2 $O/overlap_second.log
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/bootstrap.py --clean /o/clean/bench --clean-points /o/clean/pts \
  --out /o/bootstrap_B.json > $O/bootstrap_B.log 2>&1 || echo "bootstrap FAILED"
runinfo "$NAME: docker build (default, no argus-v3) + docker run ... ink3d clean (bench/clean/run_clean.sh, default single-GPU path; the entry and the control's reader-v3 column checked, argus-v3 rows absent, A_stock report only) + overlap_second.py + bootstrap" "clean alone on the GPU"
cp $O/run_info.json $O/run_info_clean.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_clean.json --code-hash $J/cw/clean/code_hash.txt --out $O/provenance_clean.json --map \
  docs/second_benchmark.json=clean/second_benchmark.json docs/second_benchmark_summary.txt=clean/summary.txt \
  docs/control2d.json=clean/control2d.json docs/clean_check.txt=clean/check_clean.txt docs/clean_timing.txt=clean_timing.txt \
  docs/bootstrap.json=bootstrap_B.json docs/overlap_second_benchmark.json=overlap_second_benchmark.json
echo "clean=$C"
exit $C
