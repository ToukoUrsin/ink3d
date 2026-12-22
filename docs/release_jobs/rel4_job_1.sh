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

# ---- REL4 job 1 (first release run of commit R4: the entry = --mode quality_rv3), one L40S: the one-command repro (its
# infer.py values are null in bench/expect_table.json, so REPRO INCOMPLETE is expected; the bench values must be OK), then on
# its outputs overlap2877, negative control, bootstrap (#2877, with the ablation npz), and infer.py (defaults = the entry)
# on the PHerc0841 bbox + fig_volume. The infer.py values of this run fill bench/expect_table.json (commit R4'), which job 3
# checks on a new machine.
NAME=${RUN_NAME:-ves-rel4-1}
BB="13696 2304 2432 14208 3072 3200"
mkdir -p $J/repro $J/abl $J/vol $O/repro
tar xzf abl.tgz -C $J/abl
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
{ echo "docker build: $BUILD_S s"
  echo "repro: $REPRO_S s (bench $BENCH_S s, infer.py path $INFER_S s; tests and figures the rest)"
  echo "host: AWS $ITYPE ($LIFE, 1x L40S, 16 vCPU), fresh machine, $(date -u +%d.%m.%Y), run $NAME, code hash $(echo $RCH | cut -c1-12) (--mode quality_rv3; $VERDICT, $NCHK checked against bench/expect_table.json)"
} > $O/repro_timing.txt
cat $O/repro_timing.txt
case "$VERDICT" in "REPRO PASS"*|"REPRO INCOMPLETE"*) ;; *) echo "REPRO FAILED: stopping"; exit 2;; esac
# CPU, on the repro outputs: overlap2877, negative control, bootstrap (#2877 + ablation steps; script defaults = the entry)
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/overlap2877.py /r docs/third_party/atlas-mini-h-allowed_windows.json \
  --cache /r/cache0841 --json /o/overlap2877.json > $O/overlap2877.log 2>&1 || echo "overlap2877 FAILED"
sudo docker run --rm -v $J/repro:/r -v $O:/o --entrypoint python ink3d bench/negative_control.py /r --out /o/negative_control.json \
  > $O/negative_control.log 2>&1 || echo "negative_control FAILED"
sudo docker run --rm -v $J/repro:/r -v $J/abl:/a -v $O:/o --entrypoint python ink3d bench/bootstrap.py --b2877 /r --ablation /a --out /o/bootstrap_A.json \
  > $O/bootstrap_A.log 2>&1 || echo "bootstrap FAILED"
runinfo "$NAME: docker build + env/repro.sh (the entry, quality_rv3; infer values not yet expected) + overlap2877 + negative_control + bootstrap (#2877)" \
  "repro.sh alone on the GPU; overlap2877 / negative_control / bootstrap after it (CPU) on its outputs; ablation npz from run ves-h2-abl"
cp $O/run_info.json $O/run_info_repro.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_repro.json --code-hash $J/repro/code_hash.txt --out $O/provenance_repro.json --map \
  docs/metrics_2877.json=repro/metrics.json docs/repro_table.txt=repro/table.txt docs/repro_timing.txt=repro_timing.txt \
  docs/fig2877.png=repro/fig2877_quality_rv3.png docs/fig2877_tiles.json=repro/fig2877_tiles.json \
  docs/negative_control.json=negative_control.json docs/bootstrap.json=bootstrap_A.json docs/overlap2877.json=overlap2877.json
# infer.py with its defaults (the entry: --mode quality_rv3, --seamless) on the PHerc0841 bbox, then the figure
t2=$(date +%s)
sudo docker run --rm --gpus all -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $J/vol:/v ink3d infer --volume $VOL \
  --umbilicus bench/umb0841.json --bbox $BB --out /v/vol.zarr > $O/vol.log 2>&1; VI=$?
echo "vol infer exit=$VI s=$(( $(date +%s) - t2 ))" | tee -a $O/build_time.txt
sudo docker run --rm -v $J/vol:/v -v $O:/o --entrypoint python ink3d bench/fig_volume.py $VOL /v/vol.zarr $BB /o/fig_volume.png \
  > $O/fig_volume.log 2>&1 || echo "fig_volume FAILED"
cat $O/fig_volume.log
du -sh $J/vol/vol.zarr | tee -a $O/build_time.txt
sudo docker run --rm -v $J/vol:/v --entrypoint python ink3d -c "import zarr; print(dict(zarr.open_group('/v/vol.zarr', mode='r').attrs['ink3d']))" | tee $O/vol_attrs.txt
runinfo "$NAME: infer.py (defaults: --mode quality_rv3 --seamless) on PHerc0841 bbox $BB + bench/fig_volume.py (ink > 0.5), after the repro on the same machine and image" "vol after repro"
cp $O/run_info.json $O/run_info_vol.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_vol.json --out $O/provenance_vol.json --map docs/fig_volume.png=fig_volume.png
echo "repro=$R verdict=$VERDICT vol=$VI"
[ $VI = 0 ]
