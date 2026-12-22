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
# ---- REL6 job 1b (release run of commit R6), one L40S, fresh machine: the GPU checks of the single pass (A) and of
# --near-points (B) on a real #2877 bbox. Region: 640^3 voxels (128-aligned) around the centre of the first #2877 w00 label
# tile (bench/tiles2877_bbox.json), PHerc0841. Runs, one after another on the GPU, all --mode entry --seamless:
#   ref     the block schedule (--no-single-pass) at --block 384, so the region has block faces on every axis (the
#           reference; crops on block faces computed once per block they touch)
#   sp      the single pass (infer.py default): every crop of the grid once
#   near    the single pass with --near-points (the w00 mesh points, bench/render_seg.py --dump-points --ds 4, radius 13)
#   nearb   the block schedule (--block 384) with the same --near-points
# then bench/check_single_pass.py -> docs/single_pass_check.json; and the GPU tests (pytest tests, INK3D_REQUIRE_GPU=1)
# -> docs/gpu_tests.txt, with the near-points result appended.
NAME=${RUN_NAME:-ves-rel6-1b}
VOL=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
mkdir -p $O/ab $J/abz
tg=$(date +%s)
sudo docker run --rm --gpus device=0 -e INK3D_REQUIRE_GPU=1 --entrypoint python ink3d -m pytest -q tests > $O/gpu_tests.log 2>&1; GT=$?
GT_S=$(( $(date +%s) - tg ))
sudo docker run --rm -v $O:/out --entrypoint python ink3d bench/render_seg.py --sample PHerc0841 --volid 20250821151531 --um 9.366 \
  --segment 20260220213127-w00 --ds 4 --umbilicus bench/umb0841.json --dump-points /out/ab/pts_ds4.npz --out /out/ab/w00pts > $O/ab/points.log 2>&1
REG=$(python3 - <<'EOF'
import json
t = json.load(open("src/bench/tiles2877_bbox.json"))["segments"]["20260220213127-w00"]["tiles"][0]["centre"]
lo = [int((c - 320) // 128 * 128) for c in t]
print(*lo, *[v + 640 for v in lo])
EOF
)
echo "region $REG" | tee $O/ab/timing.txt
runab() {  # tag, extra args
  tag=$1; shift
  s=$(date +%s)
  sudo docker run --rm --gpus device=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v $J/abz:/z -v $O:/out ink3d infer \
    --volume $VOL --umbilicus bench/umb0841.json --bbox $REG --out /z/$tag.zarr "$@" > $O/ab/$tag.log 2>&1
  echo "$tag rc=$? s=$(( $(date +%s) - s ))" | tee -a $O/ab/timing.txt
}
runab ref --no-single-pass --block 384
runab sp
runab near --near-points /out/ab/pts_ds4.npz
runab nearb --no-single-pass --block 384 --near-points /out/ab/pts_ds4.npz
sudo docker run --rm -v $J/abz:/z -v $O:/out --entrypoint python ink3d bench/check_single_pass.py --region $REG \
  --ref /z/ref.zarr --ref-log /out/ab/ref.log --sp /z/sp.zarr --sp-log /out/ab/sp.log \
  --near /z/near.zarr --near-log /out/ab/near.log --near-blocks /z/nearb.zarr --near-blocks-log /out/ab/nearb.log \
  --points /out/ab/pts_ds4.npz --radius 13 --out /out/single_pass_check.json > $O/ab/check.log 2>&1; CK=$?
cat $O/ab/check.log
du -sb $J/abz/*.zarr | tee -a $O/ab/timing.txt
{ echo "pytest tests with INK3D_REQUIRE_GPU=1 (GPU tests must run, not skip), in the image of run $NAME, on GPU 0 of $ITYPE ($(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)); exit $GT, $GT_S s"
  cat $O/gpu_tests.log
  echo
  echo "--near-points on the GPU (run $NAME, same image; bench/check_single_pass.py, docs/single_pass_check.json): PHerc0841, bbox $REG"
  echo "(640^3, around the first #2877 w00 label tile), --mode entry. Full --seamless run of the bbox (block schedule, --block 384)"
  echo "against --near-points runs (the w00 mesh points at --ds 4, radius 13), compared on every voxel of the boxes the"
  echo "near-points rule covers fully (floor(p - 13) .. ceil(p + 13) around each point):"
  python3 -c "
import json; d = json.load(open('$O/single_pass_check.json')); n = d['near_points']
for k, lab in (('vs_full_ref_at_points', 'single pass --near-points'), ('blocks_vs_full_ref_at_points', 'block schedule --near-points')):
    v = n[k]['ink']; c = n[k]['coverage']
    print(f'  {lab}: {v[\"voxels\"]} voxels, max |diff| {v[\"max_abs_diff_uint8\"]}/255, {v[\"voxels_differ\"]} voxels differ; coverage {c[\"voxels_differ\"]} differ')
print('  crops: full', d['ref']['crops'], '(block schedule); near-points single pass', n['single_pass']['crops'], ', block schedule', n['blocks']['crops'])
print('  verdict:', json.dumps(d['verdict']))
"
} > $O/gpu_tests.txt
tail -n 8 $O/gpu_tests.txt
runinfo "$NAME: docker build (default) + pytest tests (INK3D_REQUIRE_GPU=1) + infer.py on a 640^3 #2877 bbox: block schedule (--no-single-pass --block 384) vs single pass, and --near-points (single pass and block schedule) vs the full run; bench/check_single_pass.py" \
  "one L40S, the runs one after another; region and logs in ab/"
cp $O/run_info.json $O/run_info_ab.json
python3 src/bench/provenance.py stamp --run-info $O/run_info_ab.json --out $O/provenance_ab.json --map \
  docs/single_pass_check.json=single_pass_check.json docs/gpu_tests.txt=gpu_tests.txt
echo "gpu_tests=$GT check=$CK"
[ $GT = 0 ] && [ $CK = 0 ]
