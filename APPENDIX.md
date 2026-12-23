# ink3d — appendix: full results, evidence and limits

This is the long form of WRITEUP.md. Every number names its evidence file in docs/; docs/PROVENANCE.json says which run
made each file and with which code. Commit hashes in docs/ refer to our development history (the published repository is
a fresh history); the code is identified by its code hash (python bench/code_hash.py: sha256 over every tracked file
except docs/, *.md and LICENSE). This repository has code hash 3668c87e…0432
(3668c87e5ce563725d8b5836e4c489ee6c8900eea38c82dc3c97da88b28c0432).
**What changed on 22.12.2026** (code hash before: 6169e2fb…bc98): the six reserved scrolls without an official umbilicus now use
hand-made files (data/umb/handmade/) instead of our estimate, so bench/reserved_manifest.py, data/reserved_manifest.json,
env/run_reserved.sh, tests/test_smoke.py and a docstring in ink3d/umbilicus.py differ. The inference code, models and settings are the
same byte for byte. **Run again on this code**: the CPU tests (35 passed, 2 GPU tests skipped), the GPU tests of the
reproduction (35 passed, among them the crop-only test with the real networks), the 13-scroll dry run and the one-command reproduction
(ves-rel7-1: REPRO PASS 12/12, table and figure byte-identical to ves-rel6-1), env/run_reserved.sh on a slab of each of the six
scrolls (ves-rel7-2) and the PHerc1447 point sets with the hand-made file (ves-rel7-3).
**Not run again, still from code 6169e2fb** (nothing they use changed): the full GPU test file list with the single-pass comparison
(ves-rel6-1b), the whole w00 segment and its figure (ves-rel6-3) and "ink3d clean" (ves-rel6-3b).

**The entry is infer.py --mode entry** (the default; named quality_rv3 before 21.12.2026, same settings): sheets read by
**reader-v3**, which the prize page names as allowed. Mode alt_argus (formerly quality) is the same pipeline with
argus-v3 instead; it was the entry until 20.12.2026 and is now an alternative, available only in an image built with
--build-arg WITH_ARGUS=1. Release runs (the names under which docs/PROVENANCE.json records each job, with its machine,
image and code hash) of code 6169e2fb, in the default image without argus-v3: ves-rel6-1 (the reserved-region dry run in the
image, DRY RUN OK; the one-command reproduction, REPRO PASS 12/12; the #2877 figure), ves-rel6-1b (the GPU tests; the
single pass against the block schedule and --near-points against a full run on the GPU), ves-rel6-2 (CPU: the umbilicus
--method core files and their checks), ves-rel6-3 (the whole #2877 w00 segment through the single pass, figure) and
ves-rel6-3b ("ink3d clean", CLEAN PASS 35/35). Every value of the reproduction table and every clean check line is
identical to those of the previous release code (R5, code ebbd630a…; docs/PROVENANCE.json, "note_runs"), which differs
from it by the single pass, the umbilicus core method, the dry-run gate and relative provenance paths. Files from
earlier code are labelled where they are cited: from R5 (release runs ves-rel5-1/2/3, the same entry, block schedule)
docs/overlap2877.json, docs/negative_control.json, docs/bootstrap.json, docs/overlap_second_benchmark.json and the full
PHerc0211 cross-section (docs/full_slab_0211.*, docs/fig_0211_slab.png); the w058 figure (ves-rel4-2) and the volume
figure (ves-rel4-1, both code 2afae000…) were made with the entry's settings under its old name quality_rv3;
docs/fallback_rv3_*.json come from code bff4dca0…, whose entry was argus-v3 (in those two files "entry" means argus-v3 and
"fallback" means today's entry); docs/ablation.md, docs/profile_stages.json and the development diagnostics come from
earlier code on the argus-v3 path. The argus-v3 values on the second benchmark are the report-only expected values of
bench/clean/expect_clean.json, measured and reproduced by the earlier release runs named in its "source"; the default
image does not recompute them.

## The entry and its alternative: reader-v3 vs argus-v3
argus-v3 (MIT) is a weight average of fine-tunes of reader-v3 with the same architecture. It is not named on the prize
page, and the teachers behind its training labels are undocumented (TRAINING_DATA.md); reader-v3 is named there. Same
pipeline, same harness and point sets, point / ±4. Sources: the entry from this code's release runs (docs/repro_table.txt,
docs/second_benchmark.json); alt_argus on #2877 from the ablation run (earlier code, docs/ablation.md row "quality"), on
the second benchmark from the report-only expected values of bench/clean/expect_clean.json (means over the point sets):
| set | **entry (reader-v3)** | alt_argus (argus-v3) |
|---|---|---|
| #2877, bench0841 (3 segments) | **0.774 / 0.849** | 0.785 / 0.855 |
| #2877, infer.py output | **0.791 / 0.850** | 0.795 / 0.855 |
| PHerc1447 w058 tiles | **0.785 / 0.803** | 0.747 / 0.757 |
| PHerc1447 w060 tiles | **0.524 / 0.504** | 0.543 / 0.519 |
| PHerc1447 windows | **0.786 / 0.815** | 0.789 / 0.814 |
| PHerc0846A | **0.565 / 0.630** | 0.559 / 0.607 |

Paired bootstrap of entry − alt_argus on #2877 (the entry against the ablation run's argus-v3 on the same tiles;
docs/bootstrap.json; 95 % interval), point / ±4: −0.009 (−0.023 to +0.011) / −0.002 (−0.014 to +0.013). On the second
benchmark, differences of the set means (no interval: the paired bootstrap needs the argus-v3 rows of a clean run, which
the default image does not make): PHerc1447 tiles (w058 and w060) +0.010 / +0.016; PHerc1447 windows −0.003 / +0.001;
PHerc0846A sheets +0.007 / +0.023. We read this as a tie. reader-v3 bleeds more onto neighbouring sheets (#2877 0.85 vs
0.81, docs/repro_table.txt and docs/ablation.md; PHerc1447 windows 0.70 vs 0.59, docs/second_benchmark.json and
docs/fallback_rv3_second.json). We switched the entry to reader-v3 after seeing these numbers, because of its status on
the prize page, not its score (decision 3 below).

## A full cross-section run with interruption (docs/full_slab_0211.json, docs/fig_0211_slab.png)
The entry, previous release code (R5, release run ves-rel5-3; the same entry, before the single pass): infer.py with its
defaults then (--mode entry --seamless, block schedule --block 1024) on all of
PHerc0211 z 8704–9216 (every y and x; below the reserved third), 4 processes --worker i --workers 4 on 4 L40S into one
zarr: 64 blocks (24 with crops), 6,705 crops, 3.23 h wall, 11.29 GPU-hours busy (6.06 s per crop), 1.18 GB output. Worker
0 was killed (SIGKILL) after 1,801 s and restarted with the same command and --resume: it skipped exactly its 5 finished
blocks, whose 12 chunks were unchanged afterwards, computed the other 11, and the run ended with all 64 blocks done (the
1,354 s of its unfinished block were lost). The split over workers was uneven (two workers finished ~0.7 h early); more
workers than GPUs evens it out. (The single pass splits the crop rows over the workers in equal numbers, or by crop count
with --near-points, so the load can be uneven there too; its resume is tested on CPU, next section.)
The 13 reserved regions run the same way, one command per scroll (env/run_reserved.sh, data/reserved_manifest.json; dry
run in docs/reserved_dry_run.txt; WRITEUP.md, "Running the reserved regions").

## Exact single pass (ink3d/single_pass.py; docs/single_pass_check.json, docs/gpu_tests.txt)
--seamless blends every voxel from all the crops of a fixed global grid that cover it. Until this code infer.py computed
that block by block and recomputed the crops on block faces once per block they touch (×1.953 the crops of the grid for
a whole volume at --block 1024, "block_factor" in data/reserved_manifest.json; still available as --no-single-pass, the
reference). The default is now a single pass: workers own disjoint ranges of crop rows, every crop of the grid is
computed exactly once, and each voxel's float32 sums get the same terms in the same order as in the block schedule, so the
result is the same bit for bit; at the boundary between two workers' rows the upper worker keeps the terms of its first
row separately and a merge adds them in order once both are done (the argument is in the module docstring of
ink3d/single_pass.py).
- **CPU** (tests/test_infer.py, stand-in predictor): bit-identical to the block schedule for 1, 2, 3, 4 and 5 workers
  finishing in any order, with a RAM budget that forces every accumulator to spill, for a --zroi split, an unaligned
  --bbox and --near-points; every non-empty grid crop is computed once whatever the split; a worker killed with SIGKILL
  and restarted with --resume gives the same zarr, with and without spills.
- **GPU, real networks** (release run ves-rel6-1b, one L40S, docs/single_pass_check.json): a 640³ box of PHerc0841 around
  the first w00 label tile (z 13824–14464, y 3712–4352, x 3328–3968), --mode entry. Single pass 343 crops in 1,951 s;
  block schedule (--no-single-pass --block 384) 729 crops in 4,132 s; 5.69 vs 5.67 s per crop, so the single pass adds no
  measurable cost per crop. The outputs differ on 8 of 262,144,000 voxels by 1/255; coverage is identical. On CPU the two
  are bit-identical, so we read the 8 voxels as run-to-run GPU noise in the networks; we did not run one schedule twice on
  the GPU to confirm it.
- **--near-points on the GPU** (same run): the reproduction's infer.py step computes only the crops that reach the label
  points. Against the full run, on the 19,659,561 voxels the near-points rule covers fully (w00 mesh points at --ds 4,
  radius 13), 1 voxel differs by 1/255 with either schedule and coverage is identical; 197 crops with the single pass, 472
  with the block schedule.
- **GPU tests**: 36 passed with INK3D_REQUIRE_GPU=1 in the same image (docs/gpu_tests.txt).
- **Memory and disk** (design values from ink3d/single_pass.py; not measured on a whole scroll): the float32 accumulators
  of the 128³ output chunks the sweep has touched but not finished (16 MB per chunk; about two to three chunk layers of
  the worker's cross-section) stay in RAM up to --acc-ram-gb (default 16 GB), plus 64 MB of slot chunks for the worker's
  first row; beyond that the least recently used spill, Blosc-lz4 compressed, to OUT/ink3d_sp/, which also keeps each
  worker's boundary-layer accumulators until the merge and is deleted after it. Only chunks reached by a computed crop get
  an accumulator. The largest cross-section, PHerc0268's 12,145², has 95 × 95 chunks per layer, so two to three layers are
  at most ~0.3–0.45 TB before compression: on the large scrolls plan for a large scratch on local disk (we have not measured
  the peak). No block buffers on the GPU (one crop at a time). The single pass needs a local --out; use --no-single-pass
  for a remote one.
- **Resume**: a checkpoint every --ckpt-sec (default 600 s); a killed worker restarted with --resume loses at most the
  crops since its last checkpoint and never adds a crop twice; a finished worker restarted with --resume retries the
  merges.
- **Where it ran**: the reproduction's infer.py step (3,554 s, docs/repro_timing.txt; REPRO PASS 12/12 with every table
  value identical to R5's block-schedule runs) and the whole w00 segment of the figure (3 workers on 3 L40S, release run
  ves-rel6-3; "What it looks like" below).

## Results in full
All numbers are ROC AUC of our 3D output at human-labelled points, sampled along the labelled mesh's normal. "point" =
exactly on the mesh, the like-for-like comparison with the organisers' 2D maps (one value per mesh point); "±4" = maximum
over −4..+4 voxels (the #2877 convention; flatters a 3D output against a single 2D value). Numbers come from the
one-command reproduction unless another file is named.

### PHerc0841 #2877 (9.366 µm, 3 segments, 6 tiles of 5 mm)
| setting | …405 | …896 | w00 | mean point | mean ±4 |
|---|---|---|---|---|---|
| argus-v3 read in 2D on the organisers' mesh (official map; uses the mesh) | 0.814 | 0.904 | 0.924 | 0.881 | – |
| reader-v3 read in 2D on the organisers' mesh (official map; uses the mesh; same reader as the entry) | 0.806 | 0.889 | 0.908 | 0.867 | – |
| **the entry, infer.py --seamless output (--mode entry, reader-v3)** | 0.757 / 0.811 | 0.813 / 0.873 | 0.801 / 0.866 | **0.791** | **0.850** |
| the entry, bench0841 (same crops and blending, samples per crop before blending) | 0.751 / 0.813 | 0.794 / 0.870 | 0.776 / 0.865 | 0.774 | 0.849 |
| alt_argus (argus-v3), bench0841, ablation run (earlier code, docs/ablation.md row "quality") | 0.769 / 0.829 | 0.802 / 0.872 | 0.785 / 0.865 | 0.785 | 0.855 |
| alt_argus (argus-v3), infer.py output (earlier code; docs/ablation.md, reproducibility table) | 0.773 / 0.828 | 0.814 / 0.873 | 0.799 / 0.865 | 0.795 | 0.855 |
| incrop-3d-ink as published, bench0841 (docs/ablation.md, earlier code) | 0.652 / 0.799 | 0.694 / 0.804 | 0.653 / 0.812 | 0.667 | 0.805 |
| incrop-3d-ink as published, in infer.py's interpolation order (docs/ablation.md) | | | | 0.687 | 0.808 |
| stos, the organisers' 3D baseline at 9.366 µm (PR #2877 table, docs/stos_pr2877.md) | 0.586 / 0.592 | 0.562 / 0.550 | 0.503 / 0.495 | 0.550 | 0.546 |
Per-segment cells are point / ±4. Evidence: docs/repro_table.txt and docs/metrics_2877.json, written by the one-command
reproduction; the 12 values of the two entry rows are checked against bench/expect_table.json to ±0.005. The expected
values come from named runs (docs/metrics_2877.json "expect_source") and a run on another fresh machine reproduced them
(REPRO PASS, docs/repro_timing.txt): this shows the result is reproducible, not that it is correct. The bench and
infer.py rows blend identically and differ only in interpolation order (point 0.774 vs 0.791, paired delta +0.019, 95 %
interval 0.013–0.027, docs/bootstrap.json; bench/bench0841.py docstring, --voxel-order reproduces the infer.py order).

On the recto itself we trail the same reader read on the organisers' mesh by about 0.08 (0.791 vs 0.867). Bootstrap
intervals over the six tiles (docs/bootstrap.json) are wide (entry, infer.py output: point 0.760–0.837, ±4 0.819–0.903):
#2877 has six 5 mm tiles, so differences below ~0.02 between settings are within noise.

**What we add to incrop-3d-ink.** The entry against incrop-3d-ink as published, paired over the six tiles
(docs/bootstrap.json, bench0841 for both): +0.110 point (95 % interval 0.095–0.129), +0.052 ±4 (0.031–0.072); in
infer.py's interpolation order 0.791 / 0.850 against 0.687 / 0.808. The step-by-step ablation (docs/ablation.md, mean of
3 segments, point / ±4) was run with earlier code on the argus-v3 path, so its steps are those of the alternative: argus-v3
instead of reader-v3 +0.019 / +0.014 (not part of the entry); reader context +0.008 / +0.009; TTA ×8 +0.000 / +0.000 on
#2877 (but see the second benchmark); the recto slab −4..+3 instead of −1..+2 +0.092 / +0.027. No step-by-step ablation
was run with reader-v3. With either reader the slab is most of the gain, and it was chosen on this benchmark from about 40
inference-only slab and sheet settings (dev/cfg_l3c_r*.json, dev/cfg_v2*.json) (the organisers' meshes sit about 2 voxels
from the band our surface model predicts, docs/gap_2877.json, and the slab sweep peaked with 4 voxels outward), so that
step is in-sample here; the next section checks it on labels it was not chosen on.

### Second benchmark: PHerc1447 and PHerc0846A human labels
PHerc1447 w058/w060 refined human labels (YoussefMoNader, Hugging Face, CC BY-NC; z 11.2k–14.4k, below the reserved
third) and the PHerc0846A First Letters labels of the HercUeNet authors (MIT, credited in WRITEUP.md; 7 sheets of one region; 846A is
not a Grand Prize scroll). No model in the pipeline was trained on these labels (TRAINING_DATA.md). **This set is not
untouched**: it decided six things about the entry (docs/second_benchmark.md):
1. **The recto slab −4..+3** (chosen on #2877) was adopted by a rule written before scoring, with argus-v3, then the
   entry's reader (passed).
2. **TTA ×8 (alt_argus instead of alt_argus_fast, then named quality and fast)** was kept on this set's evidence, without a
   prior rule.
3. **The reader: reader-v3 instead of argus-v3**, decided after seeing this set, without a prior rule: reader-v3 is named
   on the prize page, argus-v3 is not and the teachers behind its labels are undocumented, and the two score close here (differences
   above).
4. **An improved umbilicus estimator** was rejected by a rule written before scoring (it is now --method core, a fallback
   that no run of the entry uses; "Umbilicus" below).
5. **A reader fine-tuned on our own sheet charts** was rejected by a rule written before scoring.
6. **Frozen-feature heads** were scored here and rejected without a prior rule (0.57–0.61; development history).

Rebuilt from public sources and checked by "docker run ... ink3d clean" (docs/second_benchmark.json,
docs/clean_check.txt; scored with bench0841, whose point values ran 0.017 below infer.py's own output on #2877, see
above). The 2D control reads the same label tiles in 2D on the label mesh with reader-v3 (docs/control2d.json, checked; argus-v3
and the mean of the two only in an image with argus-v3); it uses the mesh, so it is a reference, not a method. Point / ±4:

| set | 2D control on the label mesh (reader-v3) | **entry (reader-v3)** | alt_argus (argus-v3) | old slab −1..+2 (argus-v3) | incrop-3d-ink as published | entry bleed |
|---|---|---|---|---|---|---|
| PHerc1447 w058, 4 tiles of 104 px (the pre-registered set) | 0.827 (v8-in 0.872) | **0.785** / 0.803 | 0.747 / 0.757 | 0.599 / 0.753 | 0.608 / 0.806 | 0.66 |
| PHerc1447 w060, 4 tiles of 104 px (the pre-registered set) | 0.602 (v8-in 0.700) | **0.524** / 0.504 | 0.543 / 0.519 | 0.549 / 0.531 | 0.522 / 0.475 | 1.13 |
| PHerc1447, 4 larger windows of 600×2400 px (secondary set) | – | **0.786** / 0.815 | 0.789 / 0.814 | 0.681 / 0.811 | 0.668 / 0.797 | 0.70 |
| PHerc0846A, 7 sheets (the pre-registered set) | 0.72 mean (0.54–0.89) | **0.565** / 0.630 | 0.559 / 0.607 | 0.539 / 0.584 | 0.539 / 0.550 | 1.06 |

Means are unweighted over the sets of a row (the entry and incrop-3d-ink: docs/second_benchmark.json; the two argus-v3
columns: the report-only expected values of bench/clean/expect_clean.json). The entry column and the 2D control are
among the 35 values the clean run checks; incrop-3d-ink and the argus-v3 columns are report only. Out of sample the entry
gains over incrop-3d-ink +0.118 point on the 1447 windows (95 % interval 0.081–0.155) and +0.080 ±4 on PHerc0846A
(0.013–0.149) (docs/bootstrap.json); the entry against the old slab mixes the slab and the reader, the slab alone
(alt_argus − old slab) is +0.108 point on the 1447 windows (difference of the set means, bench/clean/expect_clean.json).

v8-in = YoussefMoNader/ink-8um-v8in, a public 2D model; its card lists 16 training segments of Scroll 1, Scroll 5,
PHerc1667, 0139, 0814, 0500P2 and a fragment, not PHerc1447 (docs/third_party/v8-in_README.md). Read honestly: on PHerc1447
w058 and on the larger 1447 windows the method partly transfers (0.79 on the recto against 0.83–0.87 for 2D readers on
the w058 mesh), but on w058 the ±4 AUC falls to 0.70 once points near the surface model's training windows are dropped
(below), so part of that transfer may come from the surface model having seen this scan's geometry. On PHerc1447 w060 it
is at chance; the 2D control is weak there too (0.60), and its readable side flips between the small tiles. **On
PHerc0846A the method fails** although the labels carry ink for a 2D reader on their mesh. Two measured causes: (1) 846A
has no published umbilicus, and our CT-only estimate points the wrong way in the top of the volume, where most label
sheets lie (docs/umbilicus_check.md); an improved estimator fixes the side on 25 of 28 label tiles (development run) but lifted
846A only by +0.055 (±4) / +0.023 (point) in a same-run comparison with argus-v3, the reader of that time (0.579 → 0.633,
0.528 → 0.551 with the bench of that time; decision-time run, quoted in docs/second_benchmark.md and
docs/umbilicus_check.md). (2) The larger cause: 846A is compressed papyrus with almost
no gap between sheets, and our predicted sheets do not sit on the labelled sheet (in development runs the AUC profile
along the normal peaked 8–10 voxels away from it; no evidence file).

Overlap: the surface head saw geometry-only windows of both scans. Dropping every point those windows could influence
(docs/overlap_second_benchmark.json), the entry: 1447 windows 0.815 → 0.827 (±4), 0.786 → 0.814 (point); w058 tiles
0.803 → 0.702 (±4), 0.785 → 0.706 (point); w060 tiles 0.504 → 0.595 (±4), 0.524 → 0.604 (point); the 846A sheet …094413
keeps no points, the other six are unaffected. incrop-3d-ink as published (same file, "also"): windows 0.797 → 0.828, w058
0.806 → 0.686, w060 0.475 → 0.538 (±4).

### Localisation and bleed onto neighbouring sheets
Bleed = (mean over labelled ink points of the maximum prediction 8–12 voxels from the recto, where neighbouring sheets
are) / (mean over the same points of the maximum within ±2 voxels); lower is better, above 1 means more signal on the
neighbours than on the labelled sheet (bench/metrics.py). The slab −4..+3, measured with argus-v3, improves the value on
the recto (point 0.693 → 0.785 on #2877, docs/ablation.md; 0.681 → 0.789 on the 1447 windows, bench/clean/expect_clean.json)
but raises bleed (#2877 0.72 → 0.81, docs/ablation.md). reader-v3 bleeds more than argus-v3 at the same slab:
the entry's bleed is 0.85 on #2877 (infer.py output 0.86; docs/repro_table.txt), 0.70 on the 1447 windows and 1.06 on
PHerc0846A, where it is above 1 on 6 of 7 sheets (docs/second_benchmark.json): there we read neighbouring sheets. We do
not claim better localisation.

### What it looks like
- docs/fig_0841_w00_infer.png: a whole #2877 segment (w00) from infer.py's own output (the entry, --seamless as the
  single pass, --near-points of the mesh; release run ves-rel6-3, this code, 3 workers on 3 L40S), sampled on the organisers' mesh: official reader-v3 map | ours on the recto |
  ours max ±4, per-image contrast stretch. Ours is noisier and patchier; some letters of the official map are visible in
  ours, most are not legible. Pearson with the official map 0.735 on the mesh, coverage 0.944
  (docs/fig_0841_w00_infer_stats.json).
- docs/fig2877.png: the six #2877 tiles (labels | official map | ours), per-tile point and ±4 AUC of the entry
  (docs/fig2877_tiles.json).
- docs/fig_1447_w058.png: a 1200×2800-pixel strip of PHerc1447 w058 read by the entry, labels above, ours (max ±4) below;
  AUC 0.854 at the labelled pixels (docs/fig_1447_w058_stats.json). The large letters of the labelled row appear as
  blurred shapes in the right places; they are not reliably legible as a line. We chose the strip by hand as the most
  densely labelled row of w058 (rows 2700–3900, columns 1000–3800 of the label image), so it is better than the set as a
  whole (0.854 against 0.803); we did not check how much of it lies within reach of the surface model's training windows.
- docs/fig_volume.png: infer.py (the entry; ves-rel4-1, code 2afae000…) on a 512×768×768 block of PHerc0841, ink > 0.5 overlaid on CT cuts.
- docs/fig_0211_slab.png: one slice (z 8960) of the full cross-section run above (the entry, R5 code), ink > 0.5
  overlaid on the CT.

![#2877 w00, official map | ours](docs/fig_0841_w00_infer.png)

### Agreement with the official map on PHerc0211 (not an unseen-scroll test)
PHerc0211, public segment crop1711-lines123-v9, rows 0–1720 (z 7.6k–9.2k, below the reserved third), development run with
an earlier code version, fast mode (argus-v3 without TTA; now alt_argus_fast), 664 crops: our output sampled on the mesh correlates with the
official reader-v3 map at Pearson 0.82 (AUC 0.94 against its top-15 % pixels; docs/r0211_stats.json). The surface head saw
131 geometry-only windows of this scan reaching z 9344 and the DINOvol backbone was pretrained on it; dropping the points
those windows could influence gives 0.817 / 0.936 (docs/overlap_0211.json). It compares two outputs of the same reader
family, not ink labels; it was not re-run with the entry.

### Training overlap and contamination (read before trusting #2877)
- reader-v3, the entry's reader, was trained on segments of PHerc0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667 and Paris 4
  (TRAINING_DATA.md), not on PHerc0841, PHerc1447 or PHerc0846A. Its results on exactly the #2877 segments and PHerc1447
  w058/w060 have been published by others (the argus-v3 card compares against it there,
  docs/third_party/argus-v3_README.md; the organisers' PR #2877 table lists it, docs/stos_pr2877.md); we do not know
  whether reader-v3's own development looked at these segments. argus-v3 (the alternative) was never trained on these
  scans (its model card), but its authors report test results on exactly these segments and chose between their versions
  with such tests in view (the card states "never used for training or selection"; we cannot verify it). So neither #2877
  nor PHerc1447 is known to be untouched by the readers' development; PHerc0846A is not mentioned by either.
- The surface head saw 645 geometry-only windows of the PHerc0841 scan (docs/atlas_windows_reserved_check.json). Dropping
  every #2877 point a crop touching one of them could produce (superset; bench/overlap2877.py, release run, the entry in
  bench0841): ±4 AUC 0.801 on the kept points vs 0.849 on all (per segment kept: w00 0.858, …896 0.855, …405 0.692 on
  1,417 of its 10,558 points), while reader-v3 read on the mesh changes 0.867 → 0.883 and argus-v3 on the mesh 0.881 →
  0.876 on the same points. On the recto our AUC rises with the readers' (0.774 → 0.790, reader-v3 on the mesh +0.016).
  Our ±4 drop (−0.048) is larger than the readers', so the surface model's training on this scan probably inflates our
  #2877 ±4 numbers, by ~0.04 against argus-v3 on the mesh or ~0.06 against reader-v3 on the mesh (docs/overlap2877.json).
- The DINOvol backbone's training config (read from the checkpoint; docs/dinovol_g256_scans.txt) enables an ink-object
  loss fed by the open-data catalogue's ink labels. On 12.12.2026 those existed only for non-reserved scrolls, including
  the three #2877 segments of PHerc0841, and none for PHerc1447 or PHerc0846A; we cannot see the catalogue as it was at
  training time. This matches the prize page's statement that the DINOvol checkpoints used reserved data "without
  information about ink". It feeds only the surface, and the check above does not remove it, which is why the second
  benchmark matters.

### False positives on blank papyrus (docs/negative_control.json)
On the labelled blank points of #2877 (pooled, 3 segments), at the threshold that keeps 80 % of the ink points, the
entry's output (infer.py, --mode entry) on the recto marks 35 % of blank papyrus as ink, the ±4 maximum 22 %; the official
2D maps on the organisers' mesh mark 17 % (reader-v3) and 13 % (argus-v3). At 90 % recall: ours 89 % / 42 %, maps 35 % /
30 %. The reader's context can include neighbouring sheets inside the crop, and the slab and bleed numbers above show we
also read neighbours; papyrologists should treat isolated strokes in our output with suspicion.

### Speed and cost (docs/profile_stages.json, docs/ablation.md, docs/repro_timing.txt, docs/clean_timing.txt, docs/single_pass_check.json, docs/full_slab_0211.json)
Release runs of the entry: the one-command reproduction took 7,169 s (~2.0 h: bench 3,460 s, infer.py path
3,554 s with the single pass) on one L40S with this code; "ink3d clean" 7,848 s (~2.2 h) on 4 L40S with CLEAN_GPUS="0 1 2 3" (one bench
process per point set, code 6169e2fb; the entry and the incrop-3d-ink reference configuration; the argus-v3 rows are not run in the
default image; one GPU runs the point sets one after another and takes longer, not timed); docker build
1,221 s on a 16-vCPU host (847 s on 48 vCPU). The per-crop stage timings below were measured with the argus-v3 reader
(earlier code); reader-v3 has the same architecture, so the read costs the same: the entry's cross-section run took
6.06 s per crop busy on an L40S, S3 read included (docs/full_slab_0211.json), the reader-v3 render of the w058 figure
5.57 s per crop (docs/fig_1447_w058_stats.json), and the single-pass check 5.69 s per crop (docs/single_pass_check.json).
Per crop on one L40S (AWS g6e.4xlarge, 16 vCPU, 19.12.2026): surface 2.89 s, sheets 0.42 s, read 1.89 s (TTA ×8) or
0.59 s (no TTA), splat 0.12 s, S3 read 0.27 s. Crop positions with ≥2 % papyrus in the 13 reserved thirds
(bench/count_third.py, docs/count_*_t2.json): 31k (PHerc0826) to 116k (PHerc0800), 783k in total. Per crop, one process
on one L40S: 6.19 s measured end to end with the S3 read and TTA (docs/ablation.md); by stages (docs/profile_stages.json)
5.6 s with TTA and 4.3 s without. The single pass computes each crop of the grid once (the block schedule at --block 1024:
×1.953), so all 13 reserved thirds take ~1,346 L40S-hours for the entry (782,646 crops × 6.19 s; per scroll 53–199 h;
data/reserved_manifest.json and docs/reserved_dry_run.txt; ~2,628 h with the block schedule), split over any number of
GPUs with --worker i --workers n (the only safe concurrent split). The surface pass is the bottleneck (54 % of a crop with
TTA). Output size: uint8, 128³ chunks; mostly empty chunks compress to almost nothing (comment in ink3d/infer.py; the
cross-section run's 512 slices of PHerc0211 took 1.18 GB). Scratch disk of the single pass: see "Exact single pass".

### Reserved-region dry run (docs/reserved_dry_run.txt, release run ves-rel7-1, in the image)
env/run_reserved.sh all --dry-run checked all 13 scrolls (DRY RUN OK) and printed their commands; per scroll the volume
(level-0 "-masked.zarr", remote shape = manifest), --zroi from the reserved start rounded down to a multiple of 128 to
the volume end, voxel spacing from the volume name (crop 2.397 mm at 9.362 µm, 2.212 mm at 8.64 µm), umbilicus file and
crop count. The reproduction runs this dry run and fails (REPRO FAIL) unless it ends with DRY RUN OK (env/repro.sh).
L40S-h = crops × 6.19 s (single pass; the block schedule would take ×1.953). Umbilicus: official = data/umb/official/,
hand-made = data/umb/handmade/ (Aleksei Drobkov; not official).
| scroll | --zroi | slices below the reserved start | umbilicus | crops | L40S-h |
|---|---|---|---|---|---|
| PHerc0125 | 13824 20840 | 69 | official | 56,104 | 96.5 |
| PHerc0191 | 12544 18977 | 107 | hand-made | 69,525 | 119.5 |
| PHerc0211 | 12928 19416 | 16 | official | 55,013 | 94.6 |
| PHerc0257 | 12544 18872 | 37 | hand-made | 42,981 | 73.9 |
| PHerc0268 | 9856 14833 | 32 | hand-made | 112,694 | 193.8 |
| PHerc0358 | 9728 14744 | 101 | official | 38,922 | 66.9 |
| PHerc0800 | 16128 24298 | 70 | official | 115,619 | 198.8 |
| PHerc0813 | 11264 16993 | 64 | official | 47,634 | 81.9 |
| PHerc0826 | 11264 16920 | 16 | official | 30,835 | 53.0 |
| PHerc1203 | 12544 18977 | 107 | official | 50,722 | 87.2 |
| PHerc1218 | 15488 23247 | 10 | hand-made | 51,372 | 88.3 |
| PHerc1447 | 16128 24297 | 70 | hand-made | 76,685 | 131.9 |
| PHerc1545 | 13952 20961 | 22 | hand-made | 34,540 | 59.4 |
| total | | | 7 official, 6 hand-made | 782,646 | 1,345.7 (~1,346) |
The first slices below each reserved start are computed only because infer.py needs 128-aligned bounds; they are not
reserved. With --workers 4 the dry run prints ~336 h per worker.

## Umbilicus (docs/umbilicus_check.md, docs/umbilicus_core_vs_official.json, docs/umbilicus_core_reserved.json, docs/umb_check_<scroll>.png, docs/umbilicus_handmade_tests.json, docs/umbilicus_side_check.json, docs/umb_handmade_check.png)
The umbilicus only decides which side of a predicted sheet is the recto; where it is wrong, the sheet is read from behind.
- **Which file each run uses.** The reserved runs use the organisers' file (data/umb/official/) for PHerc0125, 0211, 0358,
  0800, 0813, 0826 and 1203. The six reserved scrolls without one, PHerc0191, 0257, 0268, 1218, 1447 and 1545, use hand-made
  files by Aleksei Drobkov (data/umb/handmade/, github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici @ de7642a, MIT,
  unmodified; data/reserved_manifest.json, "umbilicus_kind": "hand-made (Drobkov)"). They are not official files. One rule for
  all 13 scrolls; nothing else depends on the scroll. The benchmarks keep our legacy estimate (--method legacy, the tool's
  default: data/umb/estimated/PHerc1447.json, bench/umb0841.json for PHerc0841, and the clean run's own estimate for
  PHerc0846A), so no benchmark number changed. PHerc1447 is in both: its benchmark windows (below the reserved third) are read
  with the legacy file, its reserved run with the hand-made one.
- **Checks of the hand-made files** (docs/umbilicus_check.md, section 7; docs/umbilicus_handmade_tests.json,
  docs/umbilicus_side_check.json; runs ves-rel7-2 and -3). On two labelled PHerc1447 meshes they give the right side at 0.993 /
  0.992 of the points (core 0.990 / 0.989, legacy 0.981 / 0.982). AUC on the PHerc1447 point sets, hand-made against legacy, point / ±4: windows
  0.788 / 0.821 against 0.786 / 0.815, tiles 0.656 / 0.654 against 0.655 / 0.653. Inside the reserved thirds, without labels, the
  papyrus body lies behind the predicted recto face slightly more often with the hand-made than with the core axis on all six scrolls;
  where the two disagree (2–10 % of the voxels) the hand-made side wins clearly on PHerc0268, 1447 and 1545 in two random draws and on
  PHerc1218 in one of them, and is undecided on PHerc0191 and PHerc0257. The measure is weak on whole sections (0.52–0.56, 0.5 = no information), also with official files.
- **PHerc0268 has two winding centres** between z 4,992 and 6,352 (the author's note), below the reserved third. In the reserved
  third his file has one, and infer.py uses it. Below z 6,352 our single centre is wrong for the papyrus round the lower centre;
  no judged region lies there.
- **More than one centre inside a reserved third** (the author's notes; docs/umbilicus_check.md, section 7): PHerc0800 has three on
  z 18,260–18,632, where the axis doubles back, and PHerc1447 perhaps two near z 20,632–20,672. The files hold one line, so papyrus
  round the other centres there may be read from behind.
- **Above a file's last point** the axis is held: the last 1,264 slices of PHerc0268, 1,232 of PHerc1447, 1,182 of PHerc1218, 631 of
  PHerc0257, 360 of PHerc1545, 136 of PHerc0191 (official files: 128–1,289).
- **Our estimate, core, is no longer used by any run of the entry.** The next points describe it; it is a fallback for scrolls
  with neither kind of file.
- **What core does** (ink3d/umbilicus.py): per slice the centre of the papyrus core (the centroid of the section pixels
  deeper than half the maximum distance to the section edge); slices whose section is under half the median area (scroll
  ends, broken-off fragments) carry the nearest trusted estimate; robust smoothing along z. Its settings were chosen on 12
  published umbilici, z below the reserved thirds only, including the 7 official files below, so the comparison with them
  is in-sample. It is the "improved umbilicus estimator" of the second benchmark: as a change to the benchmark runs it
  failed the rule written before scoring (PHerc0846A +0.055 ±4 / +0.023 point with argus-v3, PHerc1447 w060 −0.024;
  docs/second_benchmark.md), which is why the benchmarks keep legacy. It gave the recto side of the six scrolls until 22.12.2026.
- **Against the 7 official files of reserved scrolls**, z below the reserved third only (release run ves-rel6-2,
  docs/umbilicus_core_vs_official.json): the recto side agrees on 0.955 of the coherent papyrus pixels on average (worst
  scroll PHerc0813 0.905; mean over scrolls of the 10th percentile over slices 0.904) against 0.928 for legacy (worst
  PHerc0826 0.859; 0.849). Core has the higher mean on every scroll, from PHerc0125 (0.980 vs 0.979) to PHerc0826 (0.944
  vs 0.859).
- **Inside the reserved thirds** (docs/umbilicus_core_reserved.json; same run). Spread = median distance in level-0 voxels
  of a slice's coherent sheet-normal lines from the axis (the tool warns above 700); slices from the run's --zroi start to
  the volume end. Agreement = fraction of coherent papyrus pixels on which legacy and core give the same recto side
  (slices every 128 z):
  | scroll | core: median spread, slices above 700 | legacy: median spread, slices above 700 | legacy vs core agreement, mean (lowest slice) |
  |---|---|---|---|
  | PHerc0191 | 603, 4 of 26 | 580, 4 of 26 | 0.986 (0.935) |
  | PHerc0257 | 633, 7 of 23 | 610, 1 of 23 | 0.939 (0.832) |
  | PHerc0268 | 782, 12 of 18 | 757, 12 of 18 | 0.987 (0.876) |
  | PHerc1218 | 755, 17 of 28 | 717, 15 of 28 | 0.910 (0.644) |
  | PHerc1447 | 616, 6 of 29 | not recorded (made before the spread field existed) | 0.935 (0.253) |
  | PHerc1545 | 794, 22 of 27 | 693, 12 of 27 | 0.850 (0.569) |
  The spread is the legacy fit's own quality number: legacy places its centre where the sheet normals converge best, so
  its spread tends to be lower by construction, and a higher core spread is not by itself evidence that core is worse
  (on PHerc1545 core has the higher spread and the images favour it). A spread above 700 says the normals do not meet in
  one axis (flattened or deformed papyrus), where any centre is a guess. The agreement column bounds what the choice
  changes: 1–15 % of the papyrus on average, much more on single slices.
- **Hand check** (docs/umb_check_<scroll>.png: six axial CT slices spread over each reserved third, legacy red ×, core cyan
  +, with their distance). PHerc0191 and PHerc0268: the centres lie 78–363 voxels apart near the middle of the papyrus.
  PHerc0257: 148–616 apart on the first five slices. PHerc1545: on the first two slices (z 14,556 and 15,720) legacy sits
  at the edge of the section, 1,177 and 1,056 voxels from core, which sits in the papyrus; higher up they come within
  209–633; here core is visibly the better centre. PHerc1218 and PHerc1447 are crushed (flattened sections): the centres
  lie 232–588 (1218) and 57–709 (1447) voxels apart, both inside the papyrus, and the CT does not show which one is right.
  The top slice of PHerc0257 (z 18,347) holds only a small fragment, and those of PHerc0268 (z 14,420), 1218 (z 22,601)
  and 1447 (z 23,622) show the mount or loose fragments rather than the scroll; the distances there mean nothing.
- **Distance to the hand-made axes**: core lies a median 2.57 mm from them (legacy 5.27 mm), inside the reserved thirds 4.29 mm
  (docs/umbilicus_check.md, section 6).

## Limits
- No legible text: our column renders show blurred letter shapes where 2D readers on a mesh show text. We show nothing
  from a reserved region and never scored reserved regions against labels (none exist publicly). Development runs
  compared our output with 2D reader maps on a few reserved patches (allowed by the rules: "You may run your model on the
  reserved regions during development"): four of our own surface patches of PHerc0211 at z 13,058–14,582 (reserved from
  z 12,944), and two public 2025 auto-grown PHerc1447 meshes above z 16,198 (both crossed sheets and their own 2D maps
  were blank). Nothing was tuned on them, the 2D readers showed no text there either, and no image of them is published.
  These runs used the argus-v3 reader of that time.
- Tightly packed papyrus: on PHerc0846A the predicted sheets miss the labelled sheet; near chance there.
- The recto side depends on the umbilicus. 7 of the 13 reserved scrolls have an official file, the other 6 a hand-made one
  ("Umbilicus" above). Where
  papyrus is folded back on itself, no single centre line can be right on both layers, whoever draws it. Where the side is wrong, sheets are read from behind.
- The remaining loss on #2877 is mostly geometry: on the Dec 14 version (argus-v3), 8 % of #2877 label points had no sheet
  within 6 voxels (AUC ~0.55 there), and where the sheet sat on the mesh argus-v3 read our charts at 0.87–0.89 against
  0.94–0.96 on the mesh render (docs/gap_2877.json: development diagnostics, dev/diag_gap.py, not regenerated by the
  release code). A reader fine-tuned on our own charts of other scrolls gained only +0.01.
- Neighbouring sheets inside a crop have different baselines (visible patchwork).
- infer.py --no-seamless depends slightly on the block split and, against the single pass, saves nothing; all our numbers
  use --seamless.

## Development history (numbers from development runs; no evidence file is shipped for them)
- A native 3D student (27M-parameter 3D U-Net, CT + predicted recto band) distilled from this pipeline on 720 crops of
  non-reserved data: 0.59 (±4) on #2877. Not part of the entry (code in dev/student/).
- Frozen DINOvol features with small heads: up to 0.92 on #2877 but 0.57–0.61 on the second benchmark (memorised #2877
  labels); rejected without a prior rule. m7 surface instead of atlas: m7 left 29 % of the …896 label points without a
  sheet. Per-sheet normalisation −0.06; m7 union for missed sheets +0.004 on w00; a residual sheet pass 0 when blended;
  several surface frames per crop −0.03 (all ±4 on #2877, argus-v3 path).
- argus-v3 fine-tuned on 731 of our own sheet charts from 588 human-labelled crops of PHerc0009B/0139/0500P2, averaged
  50/50 with argus-v3: +0.011 (±4) / +0.008 (point) on the 1447 windows; below the +0.02 we required, not used.
- The improved umbilicus estimator: official-file agreement 0.946 → 0.966 on 12 published umbilici, 846A label tiles
  9 → 25 of 28 right; failed its rule on the second benchmark (docs/umbilicus_check.md, docs/second_benchmark.md), so the
  benchmarks do not use it. It is now ink3d.umbilicus --method core; the reserved runs of the six scrolls without an official
  file used it until 22.12.2026 ("Umbilicus" above; on the 7 official files of reserved scrolls 0.928 → 0.955 in release run
  ves-rel6-2).
- The entry's reader was argus-v3 until 20.12.2026 (mode quality, briefly mode fast on 19.12.2026; now the alternative
  modes alt_argus and alt_argus_fast); the switch to
  reader-v3 is decision 3 above (docs/PROVENANCE.json gives the dates of each mode).

## Rules: why this is a crop-local 3D method
- **Input.** ink3d.infer reads the scan only as 256³ crops (2.40 mm at 9.366 µm, 2.21 mm at 8.64 µm; crops above 2.5 mm
  are refused) and calls the predictor with exactly two things: the crop tensor and the umbilicus position relative to
  the crop (the allowed exception). tests/test_rules.py checks with a spy volume that infer.py hands each predictor call
  one crop and the umbilicus (on CPU the bridge's networks are stubbed there), and on the GPU, with the real networks, that
  the same crop gives the same output in different surrounding volumes and whatever crops ran before it.
- **No mesh or segmentation at inference.** The surface is predicted inside the crop from the crop's CT only, by a
  public allowed network; the prize page allows predicting intermediate quantities such as surfaces from the same crop.
  Reader context reads CT on the sheet's height field extrapolated within the crop; samples outside it are zero.
- **Umbilicus** only decides which side of a sheet is the recto. **Blending** of overlapping crops is the allowed
  exception.
- **Training data:** we train nothing, so there is no training-data list of our own; the models' own training data and
  the reserved-region check of the surface model's training windows (docs/atlas_windows_reserved_check.json) are in
  TRAINING_DATA.md; reader-v3's 99 training entries with volume and box: docs/third_party/reader-v3_training_regions.csv. The entry's reader, reader-v3, is named on the prize page.
- **Same code, weights and settings on every scroll.** Weights are read offline at pinned, checksummed revisions. They
  are fetched from their owners' Hugging Face repositories at build time (sha256 in docs/weights_sha256.txt; argus-v3 only
  for an image built with --build-arg WITH_ARGUS=1, for the alternative modes); the MIT ones can be mirrored with the release if the organisers prefer, the
  DINOvol checkpoint states no licence upstream.
- **Pre-registration.** The configurations scored on the second benchmark for the slab rule were committed in our
  development history (18.12.2026 15:01 UTC; the published repository is a fresh history, so this cannot be checked from
  it) before any result on that set existed; the decision rules themselves are quoted from our lab notes
  (docs/second_benchmark.md) and cannot be verified from the repository alone. Not pre-registered: keeping TTA, switching
  the reader to reader-v3, and rejecting the frozen-feature heads.
