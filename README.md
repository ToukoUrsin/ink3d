# ink3d: mesh-free 3D ink detection for whole Herculaneum scroll volumes

![PHerc0841, a whole labelled segment: reader-v3 in 2D on the organisers' mesh | ink3d, no mesh, on the recto | ink3d, max over ±4 voxels](docs/fig_0841_w00_infer.png)

Runs ink detection on a raw CT volume at 8–9 µm, without a segmentation, and writes one OME-Zarr that any later mesh can
sample. **We show no legible text**: letter shapes are blurred where a 2D reader on a good mesh shows letters (figure).
Entry for the Vesuvius Challenge 3D Ink Detection Prize; the parts below are useful without it.

## What you can reuse
| part | what it does | evidence |
|---|---|---|
| Exact single-pass blending (ink3d/single_pass.py) | Overlapping crops are blended without seams and each crop is computed once, for any number of workers. Our earlier block schedule, which gives the same output, computed 1.95x as many crops on a whole volume (~2,628 → ~1,346 estimated L40S-hours for the 13 reserved regions) | bit-identical on CPU; on a GPU box of 640³ voxels 343 crops in 1,951 s against 729 in 4,132 s, 8 of 262 M voxels differ by 1/255 (docs/single_pass_check.json) |
| Resume | A killed worker restarts with --resume, loses at most the crops since its last checkpoint (every 10 minutes by default) and adds none twice | SIGKILL test on CPU (tests/test_infer.py); with the earlier block schedule also on a full 4-GPU cross-section of PHerc0211, 6,705 crops (docs/full_slab_0211.json) |
| Your own model | Any function from a crop to ink runs through both of the above | docs/examples/own_predictor.py, about a minute on a CPU, no downloads |
| One-command reproduction | docker run rebuilds the public benchmark and checks 12 values | REPRO PASS on a fresh machine (docs/repro_table.txt) |
| Second benchmark and error rates | Human labels of PHerc1447 and PHerc0846A at 9 µm with a 2D reference, and how much blank papyrus is called ink | docs/second_benchmark.md, docs/negative_control.json |
| CT-only umbilicus estimate (ink3d/umbilicus.py --method core) | A fallback when a scroll has no axis file. A hand-made axis is better where one exists | median 2.57 mm from hand-made axes on six scrolls it was not tuned on (our older estimate 5.27 mm); missed the 1.66 mm bar we set (docs/umbilicus_check.md, section 6) |

Against the public mesh-free method we build on, incrop-3d-ink, on the same points (ROC AUC on the recto / within ±4 voxels):

(#2877 is scored from infer.py output, the other two rows with bench/bench0841.py; intervals in WRITEUP.md.)

| scroll | ink3d | incrop-3d-ink | reader-v3 in 2D on the label mesh |
|---|---|---|---|
| PHerc0841 #2877 (our settings were chosen here) | 0.791 / 0.850 | 0.687 / 0.808 | 0.867 |
| PHerc1447, 4 windows | 0.786 / 0.815 | 0.668 / 0.797 | not measured |
| PHerc0846A, 7 sheets of compressed papyrus | 0.565 / 0.630 | 0.539 / 0.550 | 0.72 |

At 80 % of the ink found, ink3d also marks 35 % of the blank papyrus on the recto of #2877 as ink; reader-v3 on the mesh marks 17 %.
On one of the two PHerc1447 tile sets (w060) ink3d is at chance (0.524).

![PHerc1447 w058: human labels (top), ink3d without a mesh (bottom)](docs/fig_1447_w058.png)

## How it works
One CT crop (256³, ≤ 2.5 mm a side) plus the scroll's umbilicus in, an ink probability for every voxel out. Inside the
crop an allowed surface model finds the papyrus sheets, each sheet is read by reader-v3, a public 2.5D ink model the
prize page names as allowed, and the ink is written onto the recto side of the sheet. No mesh, segmentation or other data
is used at inference. We train no model.

- PHerc0841 #2877 benchmark (9.366 µm; our settings were chosen here), infer.py output: AUC 0.791 on the recto (the same
  reader read in 2D on the organisers' mesh: 0.867), 0.850 as the maximum over ±4 voxels. incrop-3d-ink, which we build
  on, scored the same way: 0.687 / 0.808.
- Second benchmark (human labels no model here was trained on, but it decided six choices about the entry: three by
  rules fixed in advance, three without, among them the switch from argus-v3 to reader-v3; APPENDIX.md), AUC on the
  recto: PHerc1447 w058 0.785, w060 0.524 (chance), larger 1447 windows 0.786; PHerc0846A 0.565 (the method fails on
  this compressed papyrus). No legible text is shown anywhere (WRITEUP, "Limits").
- Mode alt_argus runs the same pipeline with argus-v3 (not named on the prize page; only in an image built with
  --build-arg WITH_ARGUS=1). It is not the entry; its scores are close to the entry's (APPENDIX.md).
- Method, results, limits and the rule argument: **WRITEUP.md** (short) and **APPENDIX.md** (full). Models, their training data and the umbilicus
  files: **TRAINING_DATA.md**. Evidence for every number: **docs/**.

~~~
docker build -t ink3d .
docker run --rm --gpus all -v $PWD/out:/out ink3d          # tests + #2877 bench + infer.py path + reserved dry run, 12 values checked (REPRO PASS/FAIL; ~2 h on one L40S)
docker run --rm --gpus all -e CLEAN_GPUS="0 1 2 3" -v $PWD/out:/out ink3d clean    # second benchmark, rebuilt from public sources (~2.2 h on 4 L40S)
docker run --rm --gpus all -v $PWD/out:/out ink3d infer --volume <OME-Zarr URL or path> \
    --umbilicus data/umb/official/PHerc0211.json --zroi Z0 Z1 --out /out/ink.zarr [--worker i --workers n] [--resume]
docker run --rm --gpus all -v $PWD/out:/out ink3d reserved SCROLL|all [--workers n] [--worker i] [--dry-run]
~~~
The last command runs the entry (--mode entry, the default) on the 13 reserved regions from data/reserved_manifest.json
(volume URL, umbilicus file, z range from the reserved start rounded down to a multiple of 128, always --resume);
env/run_reserved.sh does the same from the host, and `bash env/run_reserved.sh all --dry-run` checks and prints every
command without a GPU (docs/reserved_dry_run.txt: 13 scrolls, ~1,346 L40S-hours; infer.py computes the seamless output in a
single pass, each crop of the grid once). See WRITEUP.md, "Running the reserved regions".

Umbilicus (the scroll's centre line; it decides which side of a sheet is the recto): the reserved runs use the organisers' file
where one exists (data/umb/official: PHerc0125, 0211, 0358, 0800, 0813, 0826, 1203) and otherwise a hand-made one by Aleksei
Drobkov (data/umb/handmade: PHerc0191, 0257, 0268, 1218, 1447, 1545; MIT,
github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici; not official files). On human-labelled meshes of PHerc1447 the
hand-made file gives the right side at 99 % of the points, and the ink AUC is as good as with our own estimate (0.788 / 0.821
against 0.786 / 0.815, recto / ±4). Inside the reserved regions there are no labels to check it. On PHerc0268 the author marks two
winding centres, but only below the reserved third; there our single centre is right for one of them. On PHerc0800 and perhaps PHerc1447
a short stretch inside the reserved third has more than one. The benchmarks keep our
older estimate (data/umb/estimated), so their numbers did not change. Details: docs/umbilicus_check.md, section 7.

Layout: ink3d/incrop.py (surface, sheets, reading, splat), ink3d/infer.py (whole-volume / z-range inference and crop
blending), ink3d/single_pass.py (the default single-pass schedule), ink3d/umbilicus.py (CT-only umbilicus estimate,
--method legacy|core), data/umb/ (official and hand-made umbilici, and our own estimates for comparison and the benchmarks), bench/ (the
#2877 benchmark, scoring of infer.py output, figures, overlap and reserved-region checks, crop counts), bench/clean/ (the
second benchmark and its 2D control), tests/ (rule-fit and inference tests; without a GPU: `sh run_tests.sh`, Python 3.12 or newer), env/run_reserved.sh and data/reserved_manifest.json (the reserved-region runs), dev/
(development scripts, not maintained; the native-3D student we tried lives in dev/student/ and is not used by infer.py).

Licence: MIT for our code (LICENSE); every third-party part with its owner and licence: **THIRD_PARTY.md**. Third-party code: Grudgeboy/incrop-3d-ink (vendored) and ScrollPrize villa, MIT.
Weights are fetched from their owners at pinned revisions under their own terms (TRAINING_DATA.md): reader-v3,
atlas-mini-h-allowed and argus-v3 (WITH_ARGUS=1 only) are MIT; the DINOvol backbone states no licence and is named as
allowed on the prize page.
Data: CT scans and the PHerc0841 labels are Vesuvius Challenge open data (CC BY-NC 4.0); the PHerc1447 labels
(YoussefMoNader) are CC BY-NC 4.0; the PHerc0846A labels and meshes (HercUeNet) are MIT. The figures in docs/ show such
data and carry its licence, not ours.
