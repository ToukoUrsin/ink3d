# third_party/

- `incrop-3d-ink/`: unmodified copy of https://github.com/Grudgeboy/incrop-3d-ink at commit
  bbb3794533a2d9a26f2d633ce4a74b5e4f5bb0b5 (`git archive` of that commit), MIT licence (`incrop-3d-ink/LICENSE`).
  ink3d/incrop.py imports `incrop_3d_ink.py` from here (INCROP_DIR in the Dockerfile) for the in-crop surface, sheet
  splitting and splat; the Docker build runs its `fetch_weights.py` to download and check the weights.
