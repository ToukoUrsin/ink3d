# Second benchmark: the rule fixed before scoring, the decisions taken on it, and every result

The entry is infer.py --mode entry (reader-v3; named quality_rv3 until 21.12.2026). Until 20.12.2026 the entry was
--mode quality (argus-v3; now the alternative mode alt_argus, in an image built with --build-arg WITH_ARGUS=1 only), so
the slab rule below was written for and decided with argus-v3. This set decided six things about the entry (three with a rule written
before scoring, three without; listed below), so it is not untouched.

## The rule (written 18.12.2026 15:00 UTC, before any number on this set existed)
Set = PHerc1447 w058/w060 (4 tiles of 104 px each, HF refined labels) + PHerc0846A (7 sheets, HercUeNet labels), i.e. 9
point sets of 40k points; secondary set = 4 larger PHerc1447 windows (bench/prep1447.py). Configurations (both with argus-v3, the entry's reader
then): the Dec 14 entry (recto slab −1..+2) vs the new slab −4..+3; other slabs were reported for information only and could not be chosen.
Adopt the new slab iff, on the mean over the 9 point sets, its ±4 AUC ≥ old − 0.005 AND its point AUC ≥ old, AND on
PHerc1447 its ±4 AUC is not lower by more than 0.01.

## Outcome at decision time (18.12.2026; bench blending then used a Hann window on a point-anchored grid)
| | old ±4 | new ±4 | old point | new point |
|---|---|---|---|---|
| mean of the 9 point sets | 0.583 | 0.593 | 0.535 | 0.555 |
| PHerc1447 tiles (2 sets) | 0.645 | 0.646 | 0.577 | 0.649 |
| PHerc1447 windows (4) | 0.816 | 0.818 | 0.681 | 0.793 |
Rule met → adopted. It did not hold on every subset: on PHerc1447 w060 tiles the point AUC fell (0.539 → 0.524), and on
PHerc0846A sheets …065821 and …073244 the ±4 AUC fell.

## Current numbers (bench blending = infer.py --seamless; rebuilt from the repo by bench/clean/run_clean.sh)
entry = reader-v3 with slab −4..+3: release run ves-rel6-3b (22.12.2026, this code, CLEAN PASS 35/35, check lines
identical to ves-rel5-2; docs/second_benchmark.json, docs/clean_check.txt). old / new = argus-v3 with slab −1..+2 / −4..+3 (alt_argus_old_slab /
alt_argus, formerly old_slab / quality): the report-only expected values of bench/clean/expect_clean.json, measured and
reproduced by the earlier release runs named in its "source" (the default image has no argus-v3, so the release runs did not
recompute them). Means are unweighted over the point sets of a row. The change of blending window and crop grid since the
decision moves single point sets by up to ±0.04; with argus-v3 the rule still holds:
| | old ±4 | new ±4 | old point | new point | entry ±4 | entry point |
|---|---|---|---|---|---|---|
| mean of the 9 point sets (846A ×7 + 1447 tiles ×2) | 0.597 | 0.614 | 0.547 | 0.578 | 0.635 | 0.585 |
| PHerc1447 tiles (2) | 0.642 | 0.638 | 0.574 | 0.645 | 0.653 | 0.655 |
| PHerc1447 windows (4) | 0.811 | 0.814 | 0.681 | 0.789 | 0.815 | 0.786 |
| PHerc0846A (7) | 0.584 | 0.607 | 0.539 | 0.559 | 0.630 | 0.565 |

## Other decisions taken on this set
- **Without a prior rule: TTA.** The entry (then argus-v3) was briefly mode "fast" (no TTA; now alt_argus_fast), chosen
  because TTA adds nothing on #2877. On this set fast scored below quality (alt_argus) on every group, point / ±4 of the
  means: 1447 windows −0.015 / −0.016, 1447 tiles −0.013 / −0.013, PHerc0846A −0.007 / −0.007 (bench/clean/expect_clean.json,
  report only), so the entry went back to TTA ×8, which the reader-v3 entry keeps. No rule was written before this
  comparison.
- **Without a prior rule: the reader (reader-v3 instead of argus-v3), decided after seeing this set.** reader-v3 is named
  on the prize page; argus-v3 is not, and the teachers behind its training labels are undocumented (TRAINING_DATA.md).
  On this set the two score close: entry (reader-v3) − alt_argus (argus-v3), differences of the means, point / ±4
  (docs/second_benchmark.json against bench/clean/expect_clean.json): PHerc1447 tiles +0.010 / +0.016 (w058 +0.038 /
  +0.046, w060 −0.019 / −0.015); PHerc1447 windows −0.003 / +0.001; PHerc0846A sheets +0.007 / +0.023. On #2877 the paired
  bootstrap of the entry against the ablation run's argus-v3 gives −0.009 (95 % interval −0.023 to +0.011) / −0.002
  (−0.014 to +0.013) (docs/bootstrap.json). reader-v3 bleeds more (1447 windows 0.70 vs 0.59; docs/second_benchmark.json,
  docs/fallback_rv3_second.json, where "entry" is argus-v3). The switch was made for the rule status, not the score; no
  rule was written before it.

Rules written before scoring (both rejections):
- An improved umbilicus estimator (docs/umbilicus_check.md; scored with argus-v3, the reader then): rule "+0.05 on 846A ±4 and point, no 1447 point set
  −0.01"; failed (846A +0.055 / +0.023, 1447 w060 −0.024). Not adopted.
- A reader (argus-v3) fine-tuned on our own sheet charts of other scrolls: rule "+0.02 on the 1447 windows ±4 and point, #2877 not
  lower"; failed (+0.011 / +0.008). Not adopted.
Without a prior rule (rejection):
- Frozen DINOvol features with small heads were also scored here: 0.57–0.61 vs up to 0.92 on #2877. Not adopted.

## Every point set, current numbers (entry = reader-v3, slab −4..+3; alt_argus = argus-v3, slab −4..+3; old = argus-v3, slab −1..+2; bleed far/near, see APPENDIX)
| point set | entry ±4 | entry point | entry far/near | alt_argus ±4 | old ±4 | alt_argus point | old point | alt_argus far/near |
|---|---|---|---|---|---|---|---|---|
| PHerc1447_w058 | 0.803 | 0.785 | 0.66 | 0.757 | 0.753 | 0.747 | 0.599 | 0.52 |
| PHerc1447_w060 | 0.504 | 0.524 | 1.13 | 0.519 | 0.531 | 0.543 | 0.549 | 1.08 |
| PHerc0846A_20260921094413 | 0.598 | 0.565 | 1.02 | 0.613 | 0.583 | 0.583 | 0.561 | 0.89 |
| PHerc0846A_20261012065813 | 0.761 | 0.606 | 1.09 | 0.731 | 0.688 | 0.578 | 0.587 | 1.17 |
| PHerc0846A_20261012065817 | 0.726 | 0.653 | 0.99 | 0.670 | 0.684 | 0.598 | 0.566 | 1.03 |
| PHerc0846A_20261012065819 | 0.495 | 0.413 | 1.09 | 0.464 | 0.448 | 0.403 | 0.433 | 1.11 |
| PHerc0846A_20261012065821 | 0.514 | 0.593 | 1.03 | 0.547 | 0.567 | 0.629 | 0.643 | 1.03 |
| PHerc0846A_20261012065823 | 0.687 | 0.467 | 1.17 | 0.623 | 0.554 | 0.465 | 0.427 | 1.39 |
| PHerc0846A_20261012073244 | 0.627 | 0.660 | 1.03 | 0.599 | 0.564 | 0.653 | 0.553 | 1.05 |
| w058_0 | 0.826 | 0.791 | 0.62 | 0.827 | 0.829 | 0.799 | 0.732 | 0.46 |
| w058_1 | 0.848 | 0.801 | 0.69 | 0.853 | 0.844 | 0.809 | 0.665 | 0.53 |
| w060_0 | 0.841 | 0.823 | 0.72 | 0.833 | 0.832 | 0.819 | 0.675 | 0.66 |
| w060_1 | 0.746 | 0.727 | 0.77 | 0.743 | 0.740 | 0.728 | 0.652 | 0.69 |

Raw values: the entry in second_benchmark.json; alt_argus and old in bench/clean/expect_clean.json (report_only);
alt_argus far/near in fallback_rv3_second.json ("entry" there = argus-v3, same AUCs; release run ves-rel3-2); the 2D
control on the label meshes: control2d.json (reader-v3); overlap with the surface model's
training windows: overlap_second_benchmark.json. Command: docker run --rm --gpus all -v $PWD/out:/out ink3d clean
(7,848 s on 4 L40S with -e CLEAN_GPUS="0 1 2 3" in release run ves-rel6-3b without argus-v3, docs/clean_timing.txt;
one GPU runs the point sets one after another and takes longer).
The umbilicus estimator rejected above ("Rules written before scoring") is ink3d.umbilicus --method core; no run of the entry uses
it. This set's runs keep the legacy estimate (docs/umbilicus_check.md).

## Report only: PHerc1447 with the hand-made umbilicus (23.12.2026, run ves-rel7-3, docs/umbilicus_handmade_tests.json)
The reserved run of PHerc1447 uses Aleksei Drobkov's hand-made file. The same point sets read with it, everything else equal:
| point set | hand-made, point / ±4 | legacy (the numbers above), point / ±4 |
|---|---|---|
| PHerc1447_w058 | 0.785 / 0.802 | 0.785 / 0.803 |
| PHerc1447_w060 | 0.528 / 0.506 | 0.524 / 0.504 |
| w058_0 | 0.791 / 0.826 | 0.791 / 0.826 |
| w058_1 | 0.803 / 0.851 | 0.801 / 0.848 |
| w060_0 | 0.824 / 0.842 | 0.823 / 0.841 |
| w060_1 | 0.733 / 0.765 | 0.727 / 0.746 |
Nothing was decided on these numbers except that the hand-made file is not worse (rule written before the run: at most 0.01 lower on
the windows, 0.02 on the tiles).
