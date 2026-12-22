---
license: mit
library_name: safetensors
tags:
  - vesuvius-challenge
  - herculaneum
  - 3d-segmentation
---

# atlas-mini-h-allowed

A recto surface model for the CT scans of the Herculaneum scrolls. For every voxel of a 128³ CT block it predicts the recto surface band
and the surface normal.

It is the [atlas-mini-h](https://github.com/Qualzz/atlas-mini-h) recipe (DINOvol backbone with a small 3D U-Net decoder) retrained only on
data the 3D Ink Detection Prize allows: the patches of [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (revision `fabd0c5`)
outside the reserved regions, with no training or validation window touching a reserved slice. Code, training, inference and comparison:
https://github.com/AlexanderSychev2005/atlas-mini-h-allowed

`atlas-mini-h.safetensors`: 25.7M parameters, float32, 103 MB. The backbone (`scrollprize/g256_compassrope_qknorm_step_781000`) is downloaded
separately by the code. Trained for 40k steps (24k with the backbone frozen, then 16k with its last 4 blocks), best validation dice 0.876,
about 4 hours on one AMD MI300X.

## Results on 300 held-out cubes from 10 scrolls

| model | found | merge | split | air | dice |
|---|---|---|---|---|---|
| this model, 40k steps | 0.985 | 0.058 | 0.018 | 0.018 | 0.846 |
| same recipe, 20k steps | 0.985 | 0.070 | 0.019 | 0.020 | 0.841 |
| atlas-mini-h | 0.985 | 0.080 | 0.018 | 0.020 | 0.841 |

The reference is ATLAS, which favours models trained on it, and no confidence intervals were computed. The GitHub README has the full
comparison and notes.

## Use

```bash
git clone https://github.com/AlexanderSychev2005/atlas-mini-h-allowed && cd atlas-mini-h-allowed
bash surface/run.sh setup
bash surface/run.sh infer --scan <URL of a level-0 zarr array> --start Z Y X --size D H W --out region.zarr --weights atlas-mini-h.safetensors
```

License: MIT. The CT data behind ATLAS is CC BY-NC, and the DINOvol checkpoint states no license upstream.
