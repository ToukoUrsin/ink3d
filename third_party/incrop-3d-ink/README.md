# incrop-3d-ink: 3D ink from small CT crops, without a mesh

Finds ink in 8-9.4 um scans of Herculaneum scrolls using nothing but a 256^3 crop of raw CT (2.2-2.4 mm). It predicts the papyrus surface inside the crop, separates the sheets, flattens each one, reads it with an existing 2D ink model, and writes the ink back in 3D.

**No mesh, no segmentation and no new training.** It joins public models that were not built to work together.

![Summary](dec31_summary_figure.png)

## Results

AUC for telling inked from blank papyrus (0.5 = chance). Every method gets the same 256^3 cubes, surface points and scoring. No ink model here was trained on either scroll.

| Method | PHerc1447 (8.64 um) | PHerc0841 (9.366 um) |
|---|---|---|
| stos, official 3D model (128 / 256 crop) | 0.51 / 0.48 | 0.56 / 0.58 |
| Lift9 v11a, 9 um 3D model (128 / 256 crop) | 0.52 / 0.54 | 0.53 / 0.56 |
| **This tool, no mesh** | **0.81** [0.78, 0.84] | **0.86** [0.82, 0.89] |
| Same 2D reader on the published mesh, same cubes | 0.81 [0.78, 0.84] | 0.88 [0.84, 0.92] |

Brackets are 95% intervals. Against the best public 3D result on each strip, the gain is +0.27 [0.23, 0.30] on PHerc1447 and +0.28 [0.21, 0.36] on PHerc0841.

stos was trained on 2.4 um scans, so 8-9 um input is outside its intended range. Lift9 v11a is a fine-tune made for this resolution.

## Limits

- **It does not produce readable text on its own yet.** In AI-assisted readings made before viewing the label shapes, with letter positions already known, one letter was read with confidence on PHerc1447 (of about five) and two on PHerc0841 (of three labelled). They were never next to each other.
- **It does not always match a published mesh.** Outside the surface model's training regions, PHerc0841 scores 0.038 lower than the mesh [0.005 to 0.086 lower].
- **Sheets are missed in damaged papyrus.** Coverage is 97% on PHerc1447 but 85% on PHerc0841.
- **It is slow:** about 10.9 s per cube on a laptop RTX 5070 Ti. Too slow for whole scrolls.
- **The evidence is small:** two strips on two scrolls, with eight labelled letters or so. The 2D reader sets the ceiling.
- The published mesh was used to choose which cubes to run and to score them, never inside the tool.

[TRAINING_OVERLAP.md](TRAINING_OVERLAP.md) lists what every model was trained on and the scores with overlapping regions removed.

## Install

Needs an NVIDIA GPU, [uv](https://docs.astral.sh/uv/) and [villa](https://github.com/ScrollPrize/villa). Our runs reserved about 4 GB of GPU memory. Tested on Linux under WSL2 with villa commit `f182f60`.

```bash
git clone https://github.com/ScrollPrize/villa
git -C villa checkout f182f60
git clone https://github.com/Grudgeboy/incrop-3d-ink
cd incrop-3d-ink
export VILLA_DIR="$PWD/../villa"
```

Then download the weights (about 0.5 GB):

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python fetch_weights.py
```

| File in `weights/` | Source | Licence |
|---|---|---|
| `reader-v3.pth` | [domenicor046/reader-v3](https://huggingface.co/domenicor046/reader-v3) | MIT |
| `atlas-mini-h.safetensors` | [AlexSychovUN/atlas-mini-h-allowed](https://huggingface.co/AlexSychovUN/atlas-mini-h-allowed) | MIT |
| `dinovol_teacher_backbone.pt` | [DINOvol checkpoint](https://huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000) | None stated |

Versions are pinned and checksums are verified. Only the 256 MB that is needed is read from the 2.6 GB DINOvol checkpoint, and no code stored in it is run.

## Use

```bash
uv run --project "$VILLA_DIR/vesuvius" --extra models python incrop_3d_ink.py \
    --volume /path/to/scan.zarr --voxel-um 9.366 \
    --origin 13568 2432 2304 --origin 13568 2432 2432 --out out/
```

| Output | Content |
|---|---|
| `out/ink.zarr` | OME-Zarr in scan coordinates, uint8. 0 = no sheet, 1-255 = ink probability |
| `out/umbilicus.json` | Estimated scroll centre and its quality checks |
| `out/cubes/` | One file per finished cube. A rerun skips them, so a crash loses at most one cube |

- **Scroll centre:** it only decides which side of each sheet is the recto. It is estimated from the predicted surfaces, so it needs cubes that see the scroll from different directions. For one or two cubes, pass `--umbilicus`.
- **Overlap:** space the cubes 128 voxels apart for smooth blending.
- **Reserved regions:** the tool refuses the top third of the 13 prize scans unless you pass `--allow-reserved`.
- **Missing data:** it warns when part of a cube is all zeros.

## How it works

1. **Surface:** [atlas-mini-h-allowed](https://github.com/AlexanderSychev2005/atlas-mini-h-allowed) predicts the recto surface and its direction in 27 overlapping windows.
2. **Centre:** lines along the predicted surface normals are intersected by least squares. On these strips at most 0.6% of mesh normals then pointed the wrong way.
3. **Sheets:** surface peaks are joined to neighbours only where the height fits the local slope. A sheet has one height per column, so touching sheets stay apart.
4. **Read:** 17 layers around each sheet go to [reader-v3](https://github.com/DomRusso2/reader-v3). Layers outside the cube are zero.
5. **Write back:** ink goes onto a thin slab on the recto side, so it does not bleed onto the next sheet.

All settings were fixed before any score was seen. Windows run one at a time: batching was about 13% faster but changed some ink values by up to 0.76.

## Reproduce

```bash
RUN="uv run --project $VILLA_DIR/vesuvius --extra models python"
$RUN benchmark/fetch_data.py --data data/     # public files, 2.5 GB
$RUN incrop_3d_ink.py --volume data/p1447/ct.zarr --volume-id 20250521151220 \
    --origins benchmark/origins_PHerc1447.json --out runs/PHerc1447
$RUN incrop_3d_ink.py --volume data/p0841/ct.zarr --volume-id 20250821151531 --voxel-um 9.366 \
    --origins benchmark/origins_PHerc0841.json --out runs/PHerc0841
$RUN benchmark/benchmark.py --data data/ --runs runs/ --villa "$VILLA_DIR"
$RUN benchmark/figure.py --runs runs/
```

The two runs take about 70 minutes on a laptop RTX 5070 Ti.

The PHerc1447 result was made with this tool. The PHerc0841 cubes came from the research version of the same code; three of them were recomputed with this script and agree to within 0.0000002.

## Credits and licence

This code is MIT (see [LICENSE](LICENSE)). It relies on villa, stos and DINOvol (Vesuvius Challenge), reader-v3 (Domenico Russo), atlas-mini-h (Samir Lerognon) and its allowed-data version (Alexander Sychev), Lift9 (Andre Burnt), and the [PHerc1447 surfaces and labels](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) by YoussefMoNader. Those labels are CC BY-NC 4.0: they are used for scoring and appear in the summary figure, which is therefore not covered by the MIT licence. No third-party weights or data are included here. The DINOvol checkpoint states no licence, and the CT scans have their own terms.
