#!/bin/bash
# docs/fig_1447_w058.png: the entry (--mode entry) on PHerc1447 w058, sampled on the label mesh, next to the human labels.
#   bash bench/render_1447_w058.sh W058_DIR OUT_DIR [WEIGHTS_DIR]
# W058_DIR holds the label mesh and labels of the HF YoussefMoNader refined labels of PHerc1447 w058 (CC BY-NC):
#   W058_DIR/tifxyz/{meta.json,x.tif,y.tif,z.tif} and W058_DIR/labels/{inklabels.png,mask.png} (inklabels.tif optional)
# In the image:  docker run --rm --gpus all -v SRC:/m -v $PWD/out:/out --entrypoint bash ink3d bench/render_1447_w058.sh /m/w058 /out/r1447
# 1. bench/render_seg.py: infer.py's crops and blending (stride 128, the entry's settings) over the label-mesh window rows
#    2700-3900, cols 1000-3800 at --ds 2, profile -4..+4 along the mesh normal -> OUT_DIR/render (bridge_max.png, render.npz)
# 2. bench/compose_fig_1447.py: labels on top, ours below, 1 mm scale bars -> OUT_DIR/fig_1447_w058.png (+ _stats.json)
set -eo pipefail
cd "$(dirname "$0")/.."
M=$1; OUT=$2; W=${3:-/root/weights}
mkdir -p "$OUT"
REF=""; [ -f "$M/labels/inklabels.tif" ] && REF="--local-ref $M/labels/inklabels.tif"   # optional (label panel of column_max.png)
python bench/render_seg.py --sample PHerc1447 --volid 20250521151220 --um 8.64 --segment w058 --local-mesh "$M/tifxyz" \
  $REF --window 2700 3900 1000 3800 --ds 2 --stride 128 --offsets=-4,4 \
  --umbilicus data/umb/estimated/PHerc1447.json --weights-dir "$W" --mode entry --out "$OUT/render"
python bench/compose_fig_1447.py "$OUT/render" "$M/labels" "$OUT/fig_1447_w058.png" --window 2700 3900 1000 3800 --ds 2 --um 8.64
