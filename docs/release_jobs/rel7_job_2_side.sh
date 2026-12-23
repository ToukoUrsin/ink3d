#!/bin/bash
# started on job 2's machine once the image exists: calibration points, then the recto check (GPU, small)
set -x
J=$HOME/job; O=$J/out; cd $J; mkdir -p $O/side
until sudo docker image inspect ink3d > /dev/null 2>&1; do sleep 10; done
D="sudo docker run --rm --gpus all -v $J:/j -v $O:/o -w /opt/ink3d --entrypoint python ink3d"
$D bench/prep1447.py /o/side/pts > $O/side/pts.log 2>&1
$D docs/umbilicus_side_check.py /o/side/smoke.json --scrolls PHerc1447 --windows 20 --calib /o/side/pts > $O/side/smoke.log 2>&1; tail -5 $O/side/smoke.log
$D docs/umbilicus_side_check.py /o/side/side_check.json --calib /o/side/pts > $O/side/side.log 2>&1
echo "side rc=$?"; cat $O/side/side.log | tail -12
echo SIDEDONE
