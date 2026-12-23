#!/bin/bash
# controls of the recto check: scrolls with an official umbilicus, below the reserved third
set -x
J=$HOME/job; O=$J/out; cd $J
until grep -q SIDEDONE s_side.sh.log; do sleep 10; done
sudo docker run --rm --gpus all -v $J:/j -v $O:/o -v $J/side2.py:/opt/ink3d/docs/umbilicus_side_check.py -w /opt/ink3d --entrypoint python ink3d docs/umbilicus_side_check.py /o/side/controls.json --scrolls "" --controls PHerc0125,PHerc0211,PHerc0358,PHerc0800,PHerc0813,PHerc0826,PHerc1203 > $O/side/controls.log 2>&1
echo CTLDONE
