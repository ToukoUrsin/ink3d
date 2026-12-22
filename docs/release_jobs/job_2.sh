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

# ---- REL3 job 2 (release run of commit R3), one L40S: the PHerc1447 w058 render + figure (bench/render_1447_w058.sh), then
# ink3d clean (bench/clean/run_clean.sh, default single-GPU path; quality_rv3 included as report only), then on its outputs
# overlap_second.py, the fallback comparison (bench/fallback_rv3.py) and the bootstrap (second benchmark); provenance.
NAME=${RUN_NAME:-ves-rel3-2}
mkdir -p $O/clean $O/r1447 $J/cw $J/m
tar xzf w058.tgz -C $J/m
t1=$(date +%s)
sudo docker run --rm --gpus all -v $O:/out -v $J/m:/m --entrypoint bash ink3d bench/render_1447_w058.sh /m/w058 /out/r1447 > $O/r1447.log 2>&1
echo "w058 render+compose exit=$? s=$(( $(date +%s) - t1 ))" | tee -a $O/build_time.txt
tail -n 3 $O/r1447.log
runinfo "$NAME: bench/render_1447_w058.sh (bench/render_seg.py --mode quality on the PHerc1447 w058 label mesh, window 2700 3900 1000 3800, --ds 2, + bench/compose_fig_1447.py)" \
  "first on the machine, alone on the GPU"
cp $O/run_info.json $O/run_info_render.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_render.json --out $O/provenance_render.json --map \
  docs/fig_1447_w058.png=r1447/fig_1447_w058.png docs/fig_1447_w058_stats.json=r1447/fig_1447_w058_stats.json
t2=$(date +%s)
sudo docker run --rm --gpus all -v $J/cw:/out ink3d clean > $O/clean.log 2>&1; C=$?
echo "clean exit=$C s=$(( $(date +%s) - t2 ))" | tee -a $O/build_time.txt
(cd $J/cw/clean && tar cf - --exclude=./cache .) | (cd $O/clean && tar xf -)
tail -n 12 $O/clean/check_clean.txt
W=docs/third_party/atlas-mini-h-allowed_windows.json
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/overlap_second.py /o/clean $W /o/overlap_second_benchmark.json --config l3c \
  --also quality_rv3 > $O/overlap_second.log 2>&1 || echo "overlap_second FAILED"
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/fallback_rv3.py /o/fallback_rv3_second.json --dir /o/clean/bench \
  --config quality_rv3 --entry l3c --note "Second benchmark: point sets of bench/clean/run_clean.sh (PHerc1447 tiles and windows, PHerc0846A sheets)." \
  > $O/fallback_second.log 2>&1 || echo "fallback_rv3 FAILED"
sudo docker run --rm -v $O:/o --entrypoint python ink3d bench/bootstrap.py --clean /o/clean/bench --clean-points /o/clean/pts \
  --out /o/bootstrap_B.json > $O/bootstrap_B.log 2>&1 || echo "bootstrap FAILED"
runinfo "$NAME: docker run ... ink3d clean (bench/clean/run_clean.sh, default single-GPU path; quality_rv3 report only) + overlap_second.py + fallback_rv3.py + bootstrap" "clean after the w058 render"
cp $O/run_info.json $O/run_info_clean.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_clean.json --code-hash $J/cw/clean/code_hash.txt --out $O/provenance_clean.json --map \
  docs/second_benchmark.json=clean/second_benchmark.json docs/second_benchmark_summary.txt=clean/summary.txt \
  docs/control2d.json=clean/control2d.json docs/bootstrap.json=bootstrap_B.json \
  docs/overlap_second_benchmark.json=overlap_second_benchmark.json docs/fallback_rv3_second.json=fallback_rv3_second.json
echo "clean=$C"
exit $C
