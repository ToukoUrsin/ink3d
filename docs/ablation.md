> Note: this ablation was run at commit 9042a89 (19.12.2026), earlier code than this repository, on the argus-v3 path.
> The entry is now --mode entry (reader-v3; named quality_rv3 from 20.12.2026 until the rename of 21.12.2026), which has
> no row here: it is the row "quality" below with reader-v3 instead of argus-v3. The mode names below are those of that
> time: "quality" is today's alternative mode alt_argus, "fast" alt_argus_fast, "quality_v21" alt_argus_v21 and "draft"
> alt_argus_draft; argus-v3 is in the image only when it is built with --build-arg WITH_ARGUS=1. Current numbers: the
> entry in docs/repro_table.txt and docs/second_benchmark.json; alt_argus on the second benchmark in the report-only
> values of bench/clean/expect_clean.json (APPENDIX.md compares the two). The steps below are measured with argus-v3, and
> the step "argus-v3 instead of reader-v3" is not part of the entry. On #2877 "fast" (quality without TTA) scores the same
> to ±0.001; on the second benchmark it scored lower, which is why the entry keeps TTA. The per-crop timings were measured
> with argus-v3; reader-v3 has the same architecture. The check keys named below are those of that time; the current
> check is bench/expect_table.json (bench_entry, infer_entry).

# Ablation against incrop-3d-ink, stage profile, --seamless cost, column render

One GPU job: `docker run --rm --gpus all -v $PWD/out:/out --entrypoint bash ink3d bench/run_ablation.sh` on a g6e.4xlarge
(NVIDIA L40S, 595.112.13, 46068 MiB), 19.12.2026, image built from branch hard2 at 9042a89 (build 1227 s; tests 15 passed, including the GPU rule test
with the weights read offline at their pinned revisions). Tables made by `python bench/ablation_table.py OUT`; raw
outputs: OUT/abl/abl_*.json and *.npz (bench0841, configs bench/cfg_ablation.json), OUT/profile_stages.json
(docs/profile_stages.json), OUT/seamless.json, OUT/render_w00/. Job cost $8.06 (spot, 4.7 h).

Reading the tables:
- A_stock is Grudgeboy/incrop-3d-ink @ bbb3794 as published (its surface pass, its `read_ink` with reader-v3, its
  recto slab -1..2), scored with the same crops and blending as every other row. B_ours_rv3 swaps only the read for
  ours (batched, same reader): identical to A to 4 decimals (max |difference| of the sampled profiles 5e-4), so the
  read itself adds nothing and the steps below are the entry's changes.
- What the entry adds over A_stock on #2877 (mean of 3 segments): point AUC +0.119 (0.667 -> 0.785), ±4 +0.050
  (0.805 -> 0.855). Most of it is the recto slab -4..3 (+0.092 point, +0.027 ±4), which was chosen on #2877 itself
  (about 40 settings), so that step is in-sample; it also raises the bleed (0.718 -> 0.810). argus-v3 instead of
  reader-v3 gives +0.019 / +0.014, reader context on the whole height field +0.008 / +0.009. Dihedral TTA x8 adds
  nothing (quality_v21 = D_ctx, quality = fast to 0.001) while tripling the read time (1.89 s vs 0.59 s per crop).
- The batched surface windows (w27b, C2) give the same AUC as Grudgeboy's one-window-at-a-time pass (w27, C).
- Reproducibility: the quality row reproduces bench/expect_table.json bench_quality exactly, and the same run scored in
  infer.py's interpolation order (bench0841 --voxel-order) reproduces the infer.py values of expect_table (from
  infer.py's own zarr) to 0.0001. The 0.01 point-AUC gap between the bench and infer.py rows is therefore the
  interpolation order only (bench/bench0841.py docstring).
- Stage profile: the surface pass is 54 % of a quality crop and 72 % of a fast crop. The CPU normaliser costs 0.24 s
  (quality) / 0.35 s (fast) per crop; the GPU normaliser (incrop.NORM_MODE = "torch") is not a drop-in replacement:
  it differs by up to 0.028 in ink probability and gives NaN on some sheets (6 of 30 sheets of crop 13248,3136,3904,
  checked separately in the image), so the entry keeps the CPU normaliser.
- --seamless: the same seconds per crop as the default (6.19 s, quality, including the S3 read), so the cost factor is
  the crop ratio: 1.95 for a whole volume at --block 1024 (10 instead of 8 crops per axis), 2.67 on this 512x768x768
  bbox (smaller than one block). Inside the bbox (>= 128 voxels from its faces) the default and --seamless outputs are
  identical; they differ only near the faces (27 % of the bbox voxels, up to 249/255).
- Column figure: superseded by docs/fig_0841_w00_infer.png (infer.py output, release run); the development render was removed.

## #2877 ablation (PHerc0841, 3 segments, mean over segments)

AUC at the #2877 label points, bench0841 --blend-stride 128 (infer.py --seamless crops and weights), offsets -12..12. point = on the label mesh; ±4 = max over offsets -4..+4 along the mesh normal; mean±3 = mean over -3..+3; bleed = mean ink-point max at |offset| 8..12 / at |offset| <= 2 (lower is better). 'infer order' = the same crops scored in infer.py's interpolation order (blend voxels, uint8, interpolate; --voxel-order).

| config | what changes | point | ±4 | mean±3 | bleed | point (infer order) | ±4 (infer order) |
|---|---|---|---|---|---|---|---|
| A_stock | incrop-3d-ink as published: its surface pass (w27), its read_ink with reader-v3, its slab -1..2 | 0.667 | 0.805 | 0.728 | 0.809 | 0.687 | 0.808 |
| B_ours_rv3 | A's sheets, our batched read (reader-v3, no context, no TTA), slab -1..2 | 0.667 | 0.805 | 0.728 | 0.809 | 0.687 | 0.808 |
| C_draft | B with argus-v3 instead of reader-v3 (= --mode draft) | 0.685 | 0.819 | 0.761 | 0.748 | 0.701 | 0.821 |
| C2_draft_w27b | C with batched surface windows (w27b, as the entry); informational | 0.686 | 0.818 | 0.761 | 0.746 | 0.701 | 0.820 |
| D_ctx | + reader context on the whole height field (ctx -1), w27b | 0.694 | 0.828 | 0.772 | 0.715 | 0.709 | 0.830 |
| quality_v21 | + dihedral TTA x8 (= --mode quality_v21) | 0.693 | 0.828 | 0.772 | 0.718 | 0.709 | 0.830 |
| quality | + recto slab -4..3 (= --mode quality, the entry) | 0.785 | 0.855 | 0.812 | 0.810 | 0.795 | 0.855 |
| fast | quality without TTA (= --mode fast) | 0.785 | 0.855 | 0.813 | 0.810 | 0.795 | 0.855 |
| mesh: 20260814010243-ink9um-hybrid3d2d-s43-20k | official 2D map on the hand-made mesh (needs the mesh) | 0.749 | - | - | - | - | - |
| mesh: 20261019111505-reader-v3-tile384-stride1 | official 2D map on the hand-made mesh (needs the mesh) | 0.867 | - | - | - | - | - |
| mesh: 20261117205746-argus-v3-tile384-stride19 | official 2D map on the hand-made mesh (needs the mesh) | 0.881 | - | - | - | - | - |
| mesh: 20261128161652-reader-v4-tile384-stride1 | official 2D map on the hand-made mesh (needs the mesh) | 0.836 | - | - | - | - | - |

Per segment (point / ±4):

| config | 20260220213127-w00 | 20260220214732-auto_gr | 20260221022814-auto_gr |
|---|---|---|---|
| A_stock | 0.653 / 0.812 | 0.694 / 0.804 | 0.652 / 0.799 |
| B_ours_rv3 | 0.653 / 0.812 | 0.694 / 0.804 | 0.652 / 0.799 |
| C_draft | 0.667 / 0.814 | 0.712 / 0.812 | 0.677 / 0.830 |
| C2_draft_w27b | 0.668 / 0.810 | 0.712 / 0.813 | 0.677 / 0.830 |
| D_ctx | 0.679 / 0.832 | 0.721 / 0.819 | 0.681 / 0.834 |
| quality_v21 | 0.678 / 0.829 | 0.724 / 0.825 | 0.679 / 0.830 |
| quality | 0.785 / 0.865 | 0.802 / 0.872 | 0.769 / 0.829 |
| fast | 0.789 / 0.866 | 0.794 / 0.869 | 0.772 / 0.830 |

Step by step (change of the mean; point / ±4 / bleed):

- A_stock -> B_ours_rv3: point +0.000, ±4 +0.000, bleed +0.000
- B_ours_rv3 -> C_draft: point +0.019, ±4 +0.014, bleed -0.061
- C_draft -> D_ctx: point +0.008, ±4 +0.009, bleed -0.032
- D_ctx -> quality_v21: point -0.000, ±4 -0.000, bleed +0.002
- quality_v21 -> quality: point +0.092, ±4 +0.027, bleed +0.093
- A_stock -> quality (all): point +0.119, ±4 +0.050, bleed +0.001

Reproducibility: this run's quality row against bench/expect_table.json (earlier runs of the same code):

| segment | bench quality point / ±4 (expected) | this run | infer.py point / ±4 (expected) | this run, infer order |
|---|---|---|---|---|
| 20260220213127-w00 | 0.7846 / 0.8647 | 0.7846 / 0.8647 | 0.7991 / 0.8648 | 0.7990 / 0.8648 |
| 20260220214732-auto_gr | 0.8025 / 0.8717 | 0.8025 / 0.8717 | 0.8142 / 0.8732 | 0.8142 / 0.8732 |
| 20260221022814-auto_gr | 0.7687 / 0.8291 | 0.7687 / 0.8291 | 0.7731 / 0.8278 | 0.7731 / 0.8278 |

## Seconds per crop by stage (NVIDIA L40S, 12 real #2877 crops, mean)

| mode | fetch (S3) | surface | sheets | read | of which CPU normalise | splat | total GPU stages | read with GPU normaliser | max abs diff of ink, GPU vs CPU normaliser |
|---|---|---|---|---|---|---|---|---|---|
| quality | 0.27 | 2.89 | 0.42 | 1.89 | 0.24 | 0.12 | 5.32 | 1.65 | 0.0261 |
| fast | 0.27 | 2.89 | 0.42 | 0.59 | 0.35 | 0.12 | 4.02 | 0.24 | 0.0278 |

## --seamless cost (infer.py --mode quality, --block 1024, PHerc0841 bbox 13696 2304 2432 14208 3072 3200)

| variant | crops | inference s | s per crop |
|---|---|---|---|
| default | 144 | 891.2 | 6.189 |
| --seamless | 384 | 2376.9 | 6.19 |

Factor on this bbox: 2.667 (crops x2.667); the bbox is smaller than one block, so the seamless run computes every crop that touches it. Whole-volume factor at --block 1024 ((10/8)^3 crops x measured s/crop ratio): 1.953. Default vs --seamless voxels that differ: 0.2668 of the bbox, 0.0 >= 128 voxels inside it; max difference 249/255.

## Column render (#2877 w00, whole segment, --ds 2, quality)

740 crops, 13.64 s per crop (bench running on the same GPU), 3563800 canvas pixels, covered 0.930. Pearson with the official reader-v3 map: on the mesh 0.667, max over -4..4 0.676.
