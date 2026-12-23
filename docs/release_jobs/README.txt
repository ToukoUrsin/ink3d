Host-side job scripts of the release runs of the code with code hash bff4dca0... (commit R3), as run on fresh AWS machines:
each builds the image from git archive of the commit (docker build), checks the code hash inside the image, runs the steps
and stamps the outputs (bench/provenance.py stamp). job_1.sh: one-command repro + overlap2877 + negative control + bootstrap
+ infer.py on the PHerc0841 bbox + fig_volume + the reader-v3 fallback on #2877. job_2.sh: PHerc1447 w058 render + figure,
ink3d clean (second benchmark), overlap_second, fallback on the second benchmark, bootstrap. job_3.sh: the entry on the
whole PHerc0211 cross-section z 8704-9216 with 4 workers, worker 0 killed and resumed; full_slab_0211_report.py writes
docs/full_slab_0211.json from its logs. They expect code.tgz (git archive of the commit), COMMIT and CODEHASH next to them
(and abl.tgz = the ablation npz for job_1, w058.tgz = the w058 label mesh + labels for job_2).

REL4 (the entry switched to --mode quality_rv3, reader-v3): rel4_job_1.sh = first release run of commit R4 (code hash in its
stamps): one-command repro (infer.py values not yet expected: REPRO INCOMPLETE, bench values checked) + overlap2877 + negative
control + bootstrap (#2877, with abl.tgz) + infer.py on the PHerc0841 bbox + fig_volume; its infer.py values were then written
into bench/expect_table.json (commit R4', the final code hash). rel4_job_2.sh (commit R4): PHerc1447 w058 render + figure in
the entry mode, ink3d clean (the entry checked, incrop-3d-ink as published report only), overlap_second, bootstrap (second
benchmark), clean_check.txt / clean_timing.txt. rel4_job_3.sh (commit R4', fresh 4-GPU machine): the one-command repro on
GPU 0 (must print REPRO PASS 12/12) + overlap2877 + negative control + bootstrap; the whole #2877 w00 segment through
infer.py on GPUs 1-3 as a single-block queue (plan_w00.py) + bench/render_seg.py --from-zarr -> fig_0841_w00_infer.
job_1.sh, job_2.sh, job_3.sh and full_slab_0211_report.py are the R3 release runs (code hash bff4dca0..., the entry then
--mode quality, argus-v3); docs/full_slab_0211.json and fig_0211_slab.png come from job_3.sh of R3.
REL5 (commit R5: modes renamed, entry = --mode entry (default; old name quality_rv3), argus-v3 variants alt_argus*; argus-v3
fetched only with docker build --build-arg WITH_ARGUS=1, so the default image used here has no argus-v3 and the argus-v3
benchmark rows are absent / report only; student code in dev/student; env/run_reserved.sh + data/reserved_manifest.json):
rel5_job_1.sh = default build, env/run_reserved.sh all --dry-run inside the image (docs/reserved_dry_run.txt), one-command
repro (must print REPRO PASS 12/12), overlap2877, negative control, bootstrap (#2877, with abl.tgz), fig2877. rel5_job_2.sh =
default build, ink3d clean (checked: the entry + the 2D control's reader-v3 column), overlap_second, bootstrap (second
benchmark). rel5_job_3.sh = default build on a 4-GPU machine, the entry on the whole PHerc0211 cross-section z 8704-9216
with 4 workers, worker 0 killed at ~30 min and resumed (docs/full_slab_0211.json, _logs.txt, fig_0211_slab.png), and the
GPU tests (pytest tests, INK3D_REQUIRE_GPU=1) on GPU 0 meanwhile (docs/gpu_tests.txt). full_slab_0211_report.py now
records the zarr's mode (zarr_ink3d_attrs).
REL6 (commit R6: infer.py --seamless runs as an exact single pass by default (ink3d/single_pass.py: every crop of the grid
once, bit-identical to the block schedule --no-single-pass), python -m ink3d.umbilicus --method core and its estimates for
the 6 reserved scrolls without an official umbilicus (data/umb/estimated_core/, used by data/reserved_manifest.json until REL7), a
failed reserved dry run fails the repro): rel6_job_1.sh = default build, env/run_reserved.sh all --dry-run in the image,
one-command repro (must print REPRO PASS 12/12). rel6_job_1b.sh = default build, GPU tests (docs/gpu_tests.txt) and, on a
640^3 #2877 bbox, the block schedule vs the single pass and --near-points vs the full run (bench/check_single_pass.py ->
docs/single_pass_check.json). rel6_job_3.sh = default build on a 4-GPU machine: ink3d clean on GPU 0 (CLEAN PASS) and the
whole #2877 w00 segment through infer.py (single pass, --worker i --workers 3 on GPUs 1-3, --near-points of the mesh) +
bench/render_seg.py --from-zarr -> docs/fig_0841_w00_infer.png. The umbilicus work (CPU, run ves-rel6-2) ran the
commands in bench/umb_core.py and bench/umb_calib.py on level-3 stacks fetched by bench/umb_fetch.py.
REL7 (hand-made umbilici, data/umb/handmade/, for the six reserved scrolls without an official file; the inference code is that of
REL6): rel7_job_1.sh = default build, reserved dry run in the image, one-command repro (REPRO PASS 12/12). rel7_job_2.sh = default
build, env/run_reserved.sh on a thin slab of each of the six scrolls (rel7_box.py picks the box, rel7_slabcmp.py compares with the
same box read with data/umb/estimated_core/); beside it on the same machine rel7_job_2_side.sh and rel7_job_2_controls.sh
(docs/umbilicus_side_check.py) and rel7_job_2_agree.sh (bench/umb_core.py reserved-agree, docs/umb_handmade_check.png).
rel7_job_3.sh = the PHerc1447 point sets of the second benchmark with the hand-made file.
