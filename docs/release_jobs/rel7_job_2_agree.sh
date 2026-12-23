#!/bin/bash
# CPU, on job 2's machine: how much of the papyrus in the reserved third changes its recto side between the hand-made axis and
# our old estimates (bench/umb_core.py reserved-agree, the first file in the place of "legacy"), and the CT check figure
set -x
J=$HOME/job; O=$J/out; cd $J; mkdir -p $O/agree $O/slices $J/l3
until sudo docker image inspect ink3d > /dev/null 2>&1; do sleep 10; done
D="sudo docker run --rm -v $J:/j -v $O:/o -v $J/umbilicus_handmade_figure.py:/opt/ink3d/docs/umbilicus_handmade_figure.py -w /opt/ink3d --entrypoint python ink3d"
S3=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
python3 -c "
import json
for s, r in json.load(open('src/data/reserved_manifest.json'))['scrolls'].items():
    if 'handmade' in r['umbilicus']: print(s, r['volume'], r['z_reserved_exact'], r['shape_zyx'][0])" > six.txt
while read -r s vol zr z1; do
  $D bench/umb_fetch.py $vol 3 99999 /j/l3/$s.npy < /dev/null
  $D bench/umb_core.py slices /j/l3/$s.npy 8 $zr $z1 /o/slices/$s.npz --n 3 < /dev/null
  $D bench/umb_core.py reserved-agree /j/l3/$s.npy 8 $zr data/umb/handmade/$s.json data/umb/estimated_core/$s.json /o/agree/${s}_core.json < /dev/null
  $D bench/umb_core.py reserved-agree /j/l3/$s.npy 8 $zr data/umb/handmade/$s.json data/umb/estimated/$s.json /o/agree/${s}_legacy.json < /dev/null
  sudo rm -f $J/l3/$s.npy
done < six.txt
$D docs/umbilicus_handmade_figure.py /o/slices /o/umb_handmade_check.png
echo AGREEDONE
