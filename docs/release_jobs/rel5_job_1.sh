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
# ---- REL5 job 1 (release run of commit R5: modes renamed (entry = the default, alt_argus* = argus-v3), argus-v3 not in the
# default image (build arg WITH_ARGUS=0), student code in dev/student, env/run_reserved.sh), one L40S, fresh machine:
# the one-command repro (must print REPRO PASS 12/12 with the entry values of bench/expect_table.json; the argus-v3 bench
# rows are absent: the image has no argus-v3), then on its outputs overlap2877, negative control, bootstrap (#2877, with the
# ablation npz), fig2877 (made by the repro); and env/run_reserved.sh all --dry-run inside the image (no GPU).
NAME=${RUN_NAME:-ves-rel5-1}
mkdir -p $J/repro $J/abl $O/repro
tar xzf abl.tgz -C $J/abl
sudo docker run --rm --entrypoint python ink3d -m ink3d.teachers has argusv3 | tee $O/argus_in_image.txt
sudo docker image inspect ink3d --format '{{.Size}}' | awk '{printf "image size %.2f GB\n", $1/1e9}' | tee -a $O/build_time.txt
# the reserved-region commands, dry run inside the image (no --gpus: nothing is computed)
sudo docker run --rm ink3d reserved all --dry-run --runner docker --workers 4 > $O/reserved_dry_run.txt 2>&1; DR=$?
echo "reserved dry run exit=$DR" | tee -a $O/build_time.txt
tail -n 3 $O/reserved_dry_run.txt
t1=$(date +%s)
sudo docker run --rm --gpus all -v $J/repro:/out ink3d > $O/repro.log 2>&1; R=$?
REPRO_S=$(( $(date +%s) - t1 ))
echo "repro exit=$R s=$REPRO_S" | tee -a $O/build_time.txt
tail -n 30 $O/repro.log
(cd $J/repro && tar cf - --exclude=./cache0841 --exclude=./infer2877 .) | (cd $O/repro && tar xf -)
BENCH_S=$(sed -n 's/^bench wall_s=//p' $J/repro/timing.txt); INFER_S=$(sed -n 's/^infer wall_s=//p' $J/repro/timing.txt)
VERDICT=$(grep -E '^REPRO (PASS|FAIL)|^REPRO INCOMPLETE' $J/repro/table.txt | tail -1 | cut -c1-40)
NCHK=$(sed -n 's/^checked \([0-9]*\) of \([0-9]*\) values.*/\1 of \2/p' $J/repro/table.txt)
RCH=$(head -1 $J/repro/code_hash.txt)
{ echo "docker build: $BUILD_S s (default build: WITH_ARGUS=0, no argus-v3 in the image)"
  echo "repro: $REPRO_S s (bench $BENCH_S s, infer.py path $INFER_S s; tests, the reserved dry run and figures the rest)"
  echo "host: AWS $ITYPE ($LIFE, 1x L40S, 16 vCPU), fresh machine, $(date -u +%d.%m.%Y), run $NAME, code hash $(echo $RCH | cut -c1-12) (--mode entry; $VERDICT, $NCHK checked against bench/expect_table.json)"
} > $O/repro_timing.txt
cat $O/repro_timing.txt
case "$VERDICT" in "REPRO PASS"*) ;; *) echo "REPRO NOT PASS: stopping"; exit 2;; esac
# CPU, on the repro outputs: overlap2877, negative control, bootstrap (#2877 + ablation steps; script defaults = the entry)
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/overlap2877.py /r docs/third_party/atlas-mini-h-allowed_windows.json \
  --cache /r/cache0841 --json /o/overlap2877.json > $O/overlap2877.log 2>&1 || echo "overlap2877 FAILED"
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/negative_control.py /r --out /o/negative_control.json \
  > $O/negative_control.log 2>&1 || echo "negative_control FAILED"
sudo docker run --rm -v $J/repro:/r -v $J/abl:/a -v $O:/o --entrypoint python ink3d bench/bootstrap.py --b2877 /r --ablation /a --out /o/bootstrap_A.json \
  > $O/bootstrap_A.log 2>&1 || echo "bootstrap FAILED"
tail -n 12 $O/bootstrap_A.log
runinfo "$NAME: docker build (default, no argus-v3) + env/repro.sh (the entry, --mode entry) + overlap2877 + negative_control + bootstrap (#2877) + env/run_reserved.sh all --dry-run in the image" \
  "repro.sh alone on the GPU; overlap2877 / negative_control / bootstrap after it (CPU) on its outputs; ablation npz from run ves-h2-abl; reserved dry run before the repro (docker run ... ink3d reserved all --dry-run --runner docker --workers 4, no GPU)"
cp $O/run_info.json $O/run_info_repro.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_repro.json --code-hash $J/repro/code_hash.txt --out $O/provenance_repro.json --map \
  docs/metrics_2877.json=repro/metrics.json docs/repro_table.txt=repro/table.txt docs/repro_timing.txt=repro_timing.txt \
  docs/fig2877.png=repro/fig2877_entry.png docs/fig2877_tiles.json=repro/fig2877_tiles.json \
  docs/negative_control.json=negative_control.json docs/bootstrap.json=bootstrap_A.json docs/overlap2877.json=overlap2877.json \
  docs/reserved_dry_run.txt=reserved_dry_run.txt
echo "repro=$R verdict=$VERDICT dryrun=$DR"
[ $DR = 0 ]
