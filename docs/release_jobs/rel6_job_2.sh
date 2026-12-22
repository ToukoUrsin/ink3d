#!/bin/bash
# REL6 job 2 (CPU): ink3d.umbilicus --method core for the six reserved scrolls without an official umbilicus (level 3,
# step 256, as branch lu), per-slice spread, hand-check slices + images, legacy-vs-core recto agreement in the reserved
# third; core vs legacy against the 7 official umbilici below the reserved third (bench/umb_calib.py, LU's metric).
set -x
J=$HOME/job; O=$J/out; D=$HOME/data; mkdir -p $O $D $J/src $O/estimated_core $O/slices $O/figs $O/agree; cd $J
tar xzf code.tgz -C src
sudo apt-get install -y -qq python3-pip > /dev/null 2>&1
pip3 install -q --user --break-system-packages numpy==2.4.6 scipy==1.18.0 matplotlib zarr==3.4.2 numcodecs==0.16.6 fsspec==2026.6.0 aiohttp==3.14.5 requests==2.34.2 > $O/pip.log 2>&1 || pip3 install -q --user numpy scipy matplotlib zarr fsspec aiohttp requests >> $O/pip.log 2>&1
PY=python3
cd $J/src
$PY -c "import numpy, scipy, matplotlib, zarr; print(numpy.__version__, scipy.__version__, matplotlib.__version__, zarr.__version__)" | tee $O/versions.txt
t0=$(date +%s)
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr 3 99999 $D/PHerc0191_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr 3 99999 $D/PHerc0257_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr 3 99999 $D/PHerc0268_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr 3 99999 $D/PHerc1218_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr 3 99999 $D/PHerc1447_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr 3 99999 $D/PHerc1545_l3.npy >> $O/fetch.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr 3 13637 $D/PHerc0125_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr 3 12688 $D/PHerc0211_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr 3 9573 $D/PHerc0358_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0813/volumes/20250821151723-9.362um-1.2m-113keV-masked.zarr 3 11072 $D/PHerc0813_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0800/volumes/20250521135224-8.640um-1.2m-116keV-masked.zarr 3 15942 $D/PHerc0800_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0826/volumes/20250821151701-9.362um-1.2m-113keV-masked.zarr 3 11024 $D/PHerc0826_l3.npy >> $O/fetch_off.log 2>&1 &
$PY bench/umb_fetch.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1203/volumes/20250820131727-9.362um-1.2m-113keV-masked.zarr 3 12395 $D/PHerc1203_l3.npy >> $O/fetch_off.log 2>&1 &
wait
echo "fetch s=$(( $(date +%s) - t0 ))" | tee $O/timing.txt
ls -la $D | tee -a $O/fetch.log
run_six() {  # scroll url z_res shape_z
  s=$1
  $PY bench/umb_core.py estimate $D/${s}_l3.npy 8 $2 3 $O/estimated_core/$s.json > $O/estimated_core/$s.log 2>&1
  $PY bench/umb_core.py slices $D/${s}_l3.npy 8 $3 $4 $O/slices/$s.npz >> $O/estimated_core/$s.log 2>&1
  $PY bench/umb_core.py figure $O/slices/$s.npz data/umb/estimated/$s.json $O/estimated_core/$s.json $O/figs/umb_check_$s.png \
     --title "$s: 6 axial CT slices in the reserved third (level 3); red x = legacy, cyan + = core umbilicus" >> $O/estimated_core/$s.log 2>&1
  $PY bench/umb_core.py reserved-agree $D/${s}_l3.npy 8 $3 data/umb/estimated/$s.json $O/estimated_core/$s.json $O/agree/$s.json >> $O/estimated_core/$s.log 2>&1
  # equality with branch lu's estimator (estimate_points with its DEFAULT) on the same stack
  $PY - $D/${s}_l3.npy $O/estimated_core/$s.json $J <<'EOF' >> $O/lu_equal.txt 2>&1
import sys, json, numpy as np
sys.path.insert(0, sys.argv[3])
import umb_lu as L
st = np.load(sys.argv[1], mmap_mode="r")
pts, _ = L.estimate_points(lambda k: np.asarray(st[k]), st.shape[0], 8, step=256, **L.DEFAULT)
mine = np.array(json.load(open(sys.argv[2]))["points"])
print(sys.argv[1].split("/")[-1], "lu==core", bool(np.array_equal(np.round(pts, 1), mine)), "maxdiff", float(np.abs(np.round(pts, 1) - mine).max()))
EOF
}
t1=$(date +%s)
run_six PHerc0191 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0191/volumes/20250821151635-9.362um-1.2m-113keV-masked.zarr 12651 18977 &
run_six PHerc0257 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr 12581 18872 &
run_six PHerc0268 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr 9888 14833 &
run_six PHerc1218 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr 15498 23247 &
run_six PHerc1447 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr 16198 24297 &
run_six PHerc1545 https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr 13974 20961 &
wait
echo "six s=$(( $(date +%s) - t1 ))" | tee -a $O/timing.txt
cat $O/lu_equal.txt
# official 7: legacy vs core against the official files below the reserved third (LU's calibration metric)
for s in PHerc0125 PHerc0211 PHerc0358 PHerc0800 PHerc0813 PHerc0826 PHerc1203; do cp data/umb/official/$s.json $D/${s}_official.json; done
t2=$(date +%s)
$PY bench/umb_calib.py $D --scrolls PHerc0125,PHerc0211,PHerc0358,PHerc0800,PHerc0813,PHerc0826,PHerc1203 \
   --variants '{"legacy": {"fn": "cur"}, "core": {"fn": "core"}}' --out $O/calib_official.json --procs 7 > $O/calib_official.log 2>&1
echo "calib s=$(( $(date +%s) - t2 ))" | tee -a $O/timing.txt
tail -n 3 $O/calib_official.log
# the CLI itself (remote read of the level-3 volume) on one scroll = the stack-based file
t3=$(date +%s)
$PY -m ink3d.umbilicus --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr --level 3 --method core --out $O/cli_PHerc1545.json > $O/cli_PHerc1545.log 2>&1
$PY -c "import json; a=json.load(open('$O/cli_PHerc1545.json')); b=json.load(open('$O/estimated_core/PHerc1545.json')); print('cli==stack points', a['points']==b['points'], 'spread', a['spread']==b['spread'])" | tee $O/cli_check.txt
echo "cli s=$(( $(date +%s) - t3 ))" | tee -a $O/timing.txt
echo JOBDONE
