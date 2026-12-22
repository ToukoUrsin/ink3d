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
# ---- REL6 job 3 (release run of commit R6), 4 L40S, fresh machine (after job 1):
#   GPU 0: ink3d clean (bench/clean/run_clean.sh, default single-GPU path; docker --gpus device=0): must print CLEAN PASS
#          (the entry per set + the 2D control's reader-v3 column; argus-v3 rows absent in the default image)
#   GPUs 1-3 meanwhile: the whole #2877 w00 segment through infer.py with its defaults (--mode entry --seamless, single
#          pass) as --worker i --workers 3 into one zarr (one process per GPU; the merge of the boundary chunk layers by
#          whichever finishes last), --near-points of the w00 mesh (bench/render_seg.py --dump-points --ds 4, radius 10, as
#          REL4), then bench/render_seg.py --from-zarr -> fig_0841_w00_infer (caption: --mode entry --seamless (single
#          pass), in-sample segment) + stats.
NAME=${RUN_NAME:-ves-rel6-3}
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
mkdir -p $O/clean $J/cw $O/w00 $J/w00zarr
sudo docker run --rm --entrypoint python ink3d -m ink3d.teachers has argusv3 | tee $O/argus_in_image.txt
t2=$(date +%s); C0=$(date -u +%FT%TZ)
( sudo docker run --rm --gpus device=0 -v $J/cw:/out ink3d clean > $O/clean.log 2>&1; echo "clean exit=$? s=$(( $(date +%s) - t2 ))" > $O/clean_exit.txt ) &
CPID=$!
# w00: mesh points (--ds 4) -> bbox (128-aligned) and the --near-points set
sudo docker run --rm -v $O:/out --entrypoint python ink3d bench/render_seg.py --sample PHerc0841 --volid 20250821151531 --um 9.366 \
  --segment 20260220213127-w00 --ds 4 --umbilicus bench/umb0841.json --dump-points /out/w00/pts_ds4.npz --out /out/w00 > $O/w00/points.log 2>&1
BBOX=$(python3 -c "import json; print(*json.load(open('$O/w00/pts_ds4.json'))['bbox'])")
echo "w00 bbox $BBOX" | tee $O/w00/timing.txt
tw=$(date +%s); WP=()
for g in 1 2 3; do
  w=$((g - 1))
  ( s=$(date +%s); sudo docker run --rm --name w00_w$w --gpus device=$g -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $O:/out -v $J/w00zarr:/z ink3d infer \
      --volume $VOL --umbilicus bench/umb0841.json --bbox $BBOX --near-points /out/w00/pts_ds4.npz --near-radius 10 \
      --worker $w --workers 3 --out /z/w00.zarr > $O/w00/w$w.log 2>&1; echo "w$w gpu $g rc=$? start=$s end=$(date +%s)" >> $O/w00/times.txt ) &
  WP+=($!); sleep 5
done
wait "${WP[@]}"
cat $O/w00/times.txt
WF=0; [ $(grep -c "rc=0" $O/w00/times.txt) = 3 ] || WF=1
grep -h '"done": true' $O/w00/w*.log > $O/w00/done_lines.txt
echo "w00 infer fail=$WF crops=$(python3 -c "import json; print(sum(json.loads(l)['crops'] for l in open('$O/w00/done_lines.txt')))") s=$(( $(date +%s) - tw ))" | tee -a $O/w00/timing.txt
python3 -c "
import json
for l in open('$O/w00/done_lines.txt'):
    d = json.loads(l); print('worker', d['worker'], 'rows', d['row_range'], 'crops', d['crops'], 'not_near', d['not_near_points'], 'empty', d['skipped_empty'], 'sec', d['sec'], 'merge', d['merge'])
" | tee -a $O/w00/timing.txt
ls $J/w00zarr/w00.zarr/ink3d_sp/*/merge/ 2>/dev/null | tee -a $O/w00/timing.txt
du -sh $J/w00zarr/w00.zarr | tee -a $O/w00/timing.txt
t3=$(date +%s)
sudo docker run --rm -v $O:/out -v $J/w00zarr:/z --entrypoint python ink3d bench/render_seg.py --sample PHerc0841 --volid 20250821151531 \
  --um 9.366 --segment 20260220213127-w00 --ds 2 --offsets=-4,4 --umbilicus bench/umb0841.json --from-zarr /z/w00.zarr \
  --out /out/w00/render > $O/w00/render.log 2>&1 || echo "render FAILED"
echo "w00 render s=$(( $(date +%s) - t3 ))" | tee -a $O/w00/timing.txt
tail -n 3 $O/w00/render.log
runinfo "$NAME: infer.py (defaults: --mode entry --seamless, single pass) on the whole #2877 w00 segment bbox, --worker i --workers 3 on GPUs 1-3 + bench/render_seg.py --from-zarr" \
  "bbox $BBOX, --near-points of the mesh (ds 4, radius 10); ink3d clean ran on GPU 0 meanwhile"
cp $O/run_info.json $O/run_info_w00.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_w00.json --out $O/provenance_w00.json --map \
  docs/fig_0841_w00_infer.png=w00/render/column_infer.png docs/fig_0841_w00_infer_stats.json=w00/render/stats.json
wait $CPID
cat $O/clean_exit.txt | tee -a $O/build_time.txt
C=$(sed -n 's/^clean exit=\([0-9]*\).*/\1/p' $O/clean_exit.txt); CLEAN_S=$(sed -n 's/.* s=//p' $O/clean_exit.txt)
(cd $J/cw/clean && tar cf - --exclude=./cache .) | (cd $O/clean && tar xf -)
tail -n 30 $O/clean/check_clean.txt
CV=$(grep -E '^CLEAN (PASS|FAIL)' $O/clean/check_clean.txt | tail -1)
NCV=$(sed -n 's/^checked \([0-9]*\) values.*/\1/p' $O/clean/check_clean.txt)
CCH=$(head -1 $J/cw/clean/code_hash.txt)
{ echo "docker build: $BUILD_S s (default build: WITH_ARGUS=0, no argus-v3 in the image)"
  echo "ink3d clean (bench/clean/run_clean.sh, default single-GPU path, on GPU 0; the w00 infer.py run used GPUs 1-3 meanwhile): $CLEAN_S s ($C0 .. $(date -u +%FT%TZ)); step times (UTC):"
  sed 's/^/  /' $O/clean/progress
  echo "host: AWS $ITYPE ($LIFE, $NGPU x L40S), fresh machine, $(date -u +%d.%m.%Y), run $NAME, code hash $(echo $CCH | cut -c1-12) ($CV, $NCV values checked against bench/clean/expect_clean.json; argus-v3 rows absent, report only)"
} > $O/clean_timing.txt
cat $O/clean_timing.txt
runinfo "$NAME: docker build (default, no argus-v3) + docker run --gpus device=0 ... ink3d clean (bench/clean/run_clean.sh, default single-GPU path; the entry and the control's reader-v3 column checked, argus-v3 rows absent, A_stock report only)" "clean on GPU 0; the w00 infer.py run on GPUs 1-3 meanwhile"
cp $O/run_info.json $O/run_info_clean.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_clean.json --code-hash $J/cw/clean/code_hash.txt --out $O/provenance_clean.json --map \
  docs/second_benchmark.json=clean/second_benchmark.json docs/second_benchmark_summary.txt=clean/summary.txt \
  docs/control2d.json=clean/control2d.json docs/clean_check.txt=clean/check_clean.txt docs/clean_timing.txt=clean_timing.txt
echo "clean=$C w00fail=$WF"
[ "$C" = 0 ] && [ $WF = 0 ]
