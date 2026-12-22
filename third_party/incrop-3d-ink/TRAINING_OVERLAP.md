# What each model was trained on

| Model | Trained on PHerc1447? | Trained on PHerc0841? | Evidence |
|---|---|---|---|
| reader-v3 (2D ink) | No | No | Training config stored in the checkpoint: 0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667, Paris 4 |
| stos (3D ink, baseline) | No | No | Its manifest: 1667, 0139, Paris 4, 0814, 0009B, 0500P2 |
| Lift9 v11a (3D ink, baseline) | No | No | Its README: both scrolls are evaluation only |
| **atlas-mini-h-allowed (surface)** | **Yes: 1,458 windows** | **Yes: 645 windows** | Its published window list |
| DINOvol backbone (no labels) | Probably | Probably | Both scans are in a public pretraining config. Not confirmed for this checkpoint |

The surface model learned papyrus surfaces, not ink. None of its 17,098 windows enters a reserved prize region.

## Scores without the overlapping cubes

A cube is dropped if it touches any surface-training window, including validation windows.

| | PHerc1447 | PHerc0841 |
|---|---|---|
| Cubes dropped | 31 of 148 | 15 of 219 |
| This tool | 0.79 [0.76, 0.83] | 0.86 [0.81, 0.90] |
| Published mesh, same cubes | 0.79 [0.75, 0.83] | 0.89 [0.86, 0.93] |
| Best public 3D model | 0.55 [0.51, 0.59] | 0.54 [0.48, 0.61] |
| This tool minus mesh | +0.006 [-0.015, 0.026] | **-0.038 [-0.086, -0.005]** |

The gain over the 3D models stays. On PHerc0841 the gap to the published mesh becomes clear.

## Labels
The PHerc1447 labels are described by their author as refined and used for fine-tuning an ink model, so they may favour model-like shapes. On PHerc0841 only the area marked as supervised is scored: 27% of the strip, three letters.
