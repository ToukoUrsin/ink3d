# ink3d: crop-local 3D ink detection by reading predicted sheets

Entry for the Vesuvius Challenge 3D Ink Detection Prize. Author: the copyright holder named in LICENSE (solo entry). Code and our own files: MIT (LICENSE).
Repository: this repository (made public, with its link on the submission form, before the deadline).

![PHerc0841 #2877 w00, whole segment: official reader-v3 2D map on the organisers' mesh | ours (mesh-free 3D, same reader) on the mesh | ours, max over ±4 voxels](docs/fig_0841_w00_infer.png)

## What it does
![pipeline](docs/fig_pipeline.png)

Per CT crop of 256³ voxels (2.4 mm at 9.36 µm):
1. **Surface.** An allowed surface model (atlas-mini-h-allowed) predicts the papyrus recto band and its normal inside the crop.
2. **Sheets.** The band is cut into single-valued height-field sheets (from Grudgeboy/incrop-3d-ink, MIT, vendored).
3. **Read.** A 17-layer stack along each sheet's normal, with the CT of the whole sheet extrapolated inside the crop as
   context, is read by **reader-v3**, a 2.5D ink model the prize page names as allowed, with test-time augmentation over
   8 symmetries.
4. **Write.** The ink goes into a slab from 4 voxels outward to 3 voxels inward of the recto. Overlapping crops are
   blended on a fixed global grid, so the output does not depend on how the volume is split; every crop of the grid is
   computed once (single pass, bit-identical on CPU to the older block schedule, APPENDIX.md).
Only the crop and the scroll's umbilicus (which side of a sheet is the recto) are used. We train no model. Output: an
OME-Zarr group with "ink" (uint8 probability) and "coverage". **Preferred evaluation: render the maximum of our output over the recto ±4 voxels (a 9-voxel slab).**

## Results
ROC AUC of our 3D output at human-labelled papyrus points (1.0 = every ink point ranks above every blank point, 0.5 =
chance). "recto" = the value on the labelled surface mesh; "±4" = the maximum within 4 voxels (37 µm) of it along the
normal. #2877 is the organisers' PHerc0841 benchmark (segments "w00", "…896", "…405"); "bench0841" is our scorer.

| benchmark | scored from | ours, recto | ours, ±4 | references |
|---|---|---|---|---|
| PHerc0841 #2877, 3 segments (our settings were chosen here) | infer.py output | **0.791** | 0.850 | reader-v3 in 2D on the organisers' mesh 0.867; incrop-3d-ink 0.687 / 0.808 (older code, docs/ablation.md); stos 0.550 / 0.546 (copied from villa PR #2877, whose reader-v3 figure on its points is 0.875) |
| PHerc1447 w058, 4 tiles | bench0841 | 0.785 | 0.803 | reader-v3 in 2D on the label mesh 0.827 |
| PHerc1447 w060, 4 tiles | bench0841 | 0.524 | 0.504 | reader-v3 in 2D on the label mesh 0.602 |
| PHerc1447, 4 larger windows | bench0841 | 0.786 | 0.815 | incrop-3d-ink 0.668 / 0.797 |
| PHerc0846A, 7 sheets (compressed papyrus) | bench0841 | 0.565 | 0.630 | reader-v3 in 2D on the label mesh 0.72; incrop-3d-ink 0.539 / 0.550 |
bench0841 uses the same crops and blending as infer.py but samples each crop before blending; on #2877 its recto AUC is
0.017 lower than infer.py's (0.774 vs 0.791) and its ±4 the same (0.849 vs 0.850). The 2D references read the label
mesh, so they are not mesh-free methods (docs/repro_table.txt, docs/control2d.json).
- **Neither benchmark is clean.** No model here was trained on the PHerc1447 or PHerc0846A ink labels, and the reader
  never saw any of the three; but the surface model saw geometry windows
  of all three scans (645 of PHerc0841, 1,458 of PHerc1447, 873 of PHerc0846A; one 846A sheet has no point outside their
  reach). Dropping the points they could influence: #2877 ±4 0.849 → 0.801 (recto 0.774 → 0.790; reader-v3 on the mesh
  0.867 → 0.883), PHerc1447 w058 ±4 0.803 → 0.702 (docs/overlap2877.json, docs/overlap_second_benchmark.json). The
  surface model's DINOvol backbone was probably also pretrained with an ink loss that included the #2877 labels (its
  stored config enables that loss and lists the scan; we cannot see the labels it used; TRAINING_DATA.md). And the second benchmark decided six choices about the entry (APPENDIX.md).
- 95 % intervals over the six #2877 tiles: recto 0.760–0.837, ±4 0.819–0.903 (docs/bootstrap.json); 6 correlated tiles
  from 3 segments, so optimistic. Our 12 #2877 values are checked by the one-command reproduction (REPRO PASS on a fresh
  machine, docs/repro_table.txt); the second benchmark by "ink3d clean" (CLEAN PASS, docs/clean_check.txt).

## What we add to incrop-3d-ink (docs/bootstrap.json; ours minus incrop-3d-ink as published, paired, 95 % intervals)
| set | recto | ±4 |
|---|---|---|
| #2877 (settings chosen here) | +0.110 (0.095 – 0.129) | +0.052 (0.031 – 0.072) |
| PHerc1447 windows | +0.118 (0.081 – 0.155) | +0.018 (−0.003 – 0.032) |
| PHerc1447 tiles | +0.071 (−0.034 – 0.175) | +0.034 (0.002 – 0.067) |
| PHerc0846A sheets | +0.026 (−0.009 – 0.066) | +0.080 (0.013 – 0.149) |
The changes are reader context over the whole extrapolated sheet and the recto slab −4..+3 (chosen on #2877). On the
second benchmark the gain holds in one metric per set and is within noise in the other. Beyond that the contribution is
engineering: a reproducible, rule-tested, whole-volume tool that resumes after interruption (run with the entry on a
whole PHerc0211 cross-section, one worker killed and resumed; APPENDIX.md), a ready run of the 13 reserved regions
(below), a second benchmark with a 2D positive control, and measurements of where the method fails.

## Limits (APPENDIX.md, "Limits")
- **No legible text.** Our renders show blurred letter shapes where 2D readers on a mesh show text (figure above;
  docs/fig_1447_w058.png). We show no output from a reserved region (none has public ink labels). During development we compared our output
  with 2D reader maps on a few reserved patches of PHerc0211 and PHerc1447, as the rules allow; coordinates in APPENDIX.md.
- **Compressed papyrus fails** (PHerc0846A near chance): predicted sheets miss the labelled sheet.
- **Bleed onto neighbouring sheets** (#2877 0.85, PHerc0846A above 1): at 80 % recall we mark 35 % of blank papyrus on the
  recto as ink against 17 % for reader-v3 in 2D on the mesh (docs/negative_control.json). The outward slab that raises the
  recto AUC also raises the bleed; a variant that stops the slab at the sheet's own papyrus (CT gate, ink3d/incrop.py)
  scored lower on #2877 in development and is not offered.
- **Umbilicus**: the recto side depends on it. The reserved runs use the official file for 7 scrolls (PHerc0125, 0211,
  0358, 0800, 0813, 0826, 1203) and our CT-only estimate (--method core, data/umb/estimated_core/) for the 6 without one
  (PHerc0191, 0257, 0268, 1218, 1447, 1545); the benchmarks keep the legacy estimate. Below the reserved thirds core agrees
  with the 7 official files on 0.955 of the papyrus (worst scroll 0.905; legacy 0.928 / 0.859;
  docs/umbilicus_core_vs_official.json). Inside the reserved thirds its fit spread is above the warning level on 4 of 26
  slices (PHerc0191) up to 22 of 27 (PHerc1545), and the two estimates give a different recto side on 1–15 % of the
  papyrus on average (docs/umbilicus_core_reserved.json). In the hand-check images (docs/umb_check_<scroll>.png) core is
  visibly better on PHerc1545, where legacy sits at the edge of the section on the lowest slices; on the crushed PHerc1447
  and PHerc1218 the two centres lie up to 709 and 588 voxels apart inside the papyrus, and the CT does not show which one
  is right. Hand-made axes by Aleksei Drobkov (MIT, github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) exist for all six;
  we found them after our runs. Core lies a median 2.57 mm from them (legacy 5.27 mm), 6.8 mm inside the reserved third of
  PHerc1447. **We recommend them over our estimate**; how to switch: docs/umbilicus_check.md, section 6.
- **Cost**: ~1,350 L40S-hours for all 13 reserved thirds (782,646 crops, each computed once, × 6.19 s;
  docs/reserved_dry_run.txt). Tested on NVIDIA L40S (46 GB) only: the reproduction, the second benchmark, the GPU tests
  (docs/gpu_tests.txt), a 4-GPU cross-section run and a whole #2877 segment on 3 GPUs.

## Rules (APPENDIX.md, "Rules")
- One crop of at most 2.5 mm per predictor call plus the umbilicus position; tested with a spy volume and, on the GPU with
  the real networks, by placing the same crop in different volumes (tests/test_rules.py).
- No mesh, segmentation or label at inference; the surface is predicted inside the crop (allowed: "intermediate
  quantities ... from the same crop"). Blending of overlapping crops is the allowed exception.
- Same code, weights and settings on every scroll. The readers and surface model are named on the prize page or trained
  only on its allowed data (TRAINING_DATA.md, with our check that the surface model's windows avoid the reserved regions).

## Reproduce
~~~
docker build -t ink3d .                                   # 20 min on a 16-vCPU host: villa C++ readers + pinned, checksummed weights
docker run --rm --gpus all -v $PWD/out:/out ink3d        # tests, #2877 bench and infer.py path, reserved dry run, 12 values checked: ~2 h on one L40S
docker run --rm --gpus all -e CLEAN_GPUS="0 1 2 3" -v $PWD/out:/out ink3d clean  # second benchmark rebuilt and checked: ~2.2 h on 4 L40S
docker run --rm --gpus all -v $PWD/out:/out ink3d infer --volume <zarr URL> \
    --umbilicus data/umb/official/PHerc0211.json --zroi Z0 Z1 --out /out/ink.zarr [--worker i --workers n] [--resume]
# Z0, Z1 multiples of 128; the voxel spacing comes from the volume's metadata or, for the open-data volumes, its name;
# --mode entry (reader-v3) and --seamless as a single pass (needs a local --out) are the defaults
~~~
The default run checks infer.py only at the crops that reach the label points (--near-points; identical values there on
CPU; on the GPU, against a full run of a 640³ #2877 box, 1 of 19.7 M voxels near the points differs, by 1/255,
docs/single_pass_check.json); INFER_FULL=1 runs the whole tile boxes. The default image holds only the entry's
weights; argus-v3, used only by the alternative modes alt_argus*, needs docker build --build-arg WITH_ARGUS=1.

### Running the reserved regions
~~~
bash env/run_reserved.sh all --dry-run       # checks and prints the 13 commands; nothing computed, no GPU or docker needed
docker run --rm --gpus all -v $PWD/out:/out ink3d reserved PHerc0211 --workers 4     # one scroll, workers 0-3 on 4 GPUs
bash env/run_reserved.sh PHerc0211 --workers 8 --worker 3 --out /shared/out           # worker 3 of 8 on this machine
~~~
data/reserved_manifest.json gives each scroll's level-0 volume URL, umbilicus file and --zroi: the reserved start rounded
down to a multiple of 128 (infer.py needs aligned bounds; the first 10–107 slices of each output lie below the reserved
start and are not reserved) to the end of the volume. Every command runs the entry's defaults with --resume, so a killed
worker is restarted with the same command and continues from its last checkpoint (every 600 s) without adding a crop
twice. The dry run, also part of the one-command reproduction, checks the manifest against ink3d/reserved.json, the alignment, the umbilicus files, the crop size and the
volumes' shapes: 13 scrolls, 782,646 crops, ~1,346 L40S-hours (docs/reserved_dry_run.txt); a failed dry run fails the
reproduction. Six scrolls have no official umbilicus and use our CT-only estimate (python -m ink3d.umbilicus --method core,
data/umb/estimated_core/; PHerc0191, 0257, 0268, 1218, 1447, 1545; the dry run prints a WARNING for each); replace it
with a hand-made axis (docs/umbilicus_check.md, section 6): data/umb/official/<scroll>.json, then python3 bench/reserved_manifest.py build.

## Credits
Grudgeboy/incrop-3d-ink (MIT) for the surface and sheet code; ScrollPrize villa (MIT); reader-v3 (Domenico Russo, MIT);
argus-v3 (MIT; alternative modes only); atlas-mini-h-allowed (MIT) and the ATLAS-15k dataset; DINOvol (Vesuvius Challenge); PHerc1447 labels and
v8-in (YoussefMoNader); the hand-made umbilici of PHerc0358, 0800, 0813 and 1203 (Aleksei Drobkov, MIT); PHerc0846A labels and meshes (Jeff and David Chen, HercUeNet).
