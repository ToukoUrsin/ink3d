# How good is the CT-only umbilicus estimate (ink3d/umbilicus.py)?

The umbilicus only decides which side of each predicted sheet is the recto. Where the organisers have an official umbilicus
file, use it (data/umb/official/). ink3d/umbilicus.py has two CT-only methods: legacy (the default; a fit of the point
where the sheet normals converge) and core (the centre of the papyrus core per slice, smoothed along z).
- **Reserved-region runs**: official files for PHerc0125, 0211, 0358, 0800, 0813, 0826, 1203; the core estimate
  (data/umb/estimated_core/) for PHerc0191, 0257, 0268, 1218, 1447, 1545 (data/reserved_manifest.json, marked
  "estimated_core"; the dry run prints a WARNING for each).
- **Benchmarks**: the legacy estimate (bench/umb0841.json, data/umb/estimated/PHerc1447.json, and PHerc0846A estimated by
  the clean run), unchanged, so no benchmark number depends on core.
Section 1 is about legacy on labelled meshes; sections 2–3 compare legacy and core on the official files; sections 4–5
look inside the reserved thirds.

## 1. Legacy: recto side on labelled meshes (fraction of mesh recto normals that point towards the umbilicus)
Development runs; this table is their record.
| point set | legacy estimate | volume centre | note |
|---|---|---|---|
| 0841 #2877 w00 mesh (m9, all pts) | 0.987 (umb0841.json) | 0.780 | Grudgeboy const centre 0.985 |
| 0841 #2877 ...214732 | 0.984 | 0.773 | |
| 0841 #2877 ...022814 | 0.983 | 0.788 | |
| 1447 HF w058 full mesh (-normals_xyz) | 0.981 (data/umb/estimated/PHerc1447.json) | - | clean npz n was flipped per point towards this umbilicus by the builder (1.0 by construction) |
| 1447 HF w060 full mesh | 0.981 | - | |
| 846A clean npz 094413 (z 3.1-4.7k) | 1.000 | 1.000 | |
| 846A clean 065813 (z 12-13.4k) | 0.221 | 1.000 | tiles 0.88/0/0/0 |
| 846A clean 065817 | 0.000 | 0.844 | |
| 846A clean 065819 | 0.254 | 0.784 | |
| 846A clean 065821 | 0.126 | 0.569 | |
| 846A clean 065823 | 0.261 | 1.000 | |
| 846A clean 073244 | 0.105 | 1.000 | |
| 846A full mesh flatboi (z 1.4-5.7k) | 0.944 | 0.968 | builder's global sign |
| 846A full mesh m28 (z 11.7-13.9k) | 0.098 | 0.948 | |
| 846A full mesh 073244 (z 10.8-13.6k) | 0.439 | 0.934 | |

The estimate is right on PHerc0841 and PHerc1447 (0.98) but wrong in the top of PHerc0846A (z > ~10.8k), where most of the
846A label sheets lie; this is one of the two reasons the entry fails on 846A (APPENDIX.md, second benchmark).

## 2. Legacy vs an improved estimator on the official files (development run, 12 published umbilici)
"agree" = fraction of coherent papyrus pixels whose recto side is the same with the estimate and with the official file;
"dist" = median distance between the two axes (level-0 voxels); z below the reserved third only. "NEW" is the estimator
of branch lu (18.12.2026), tuned on these files; it is what ink3d.umbilicus --method core now computes (release run
ves-rel6-2 reproduced its values exactly on the 7 reserved scrolls, section 3). As a change to the benchmark runs it was
tested on our second benchmark (scored with argus-v3, the entry's reader at the time; the umbilicus estimate does not
depend on the reader) and not adopted: it raised PHerc0846A only to 0.633 (±4) / 0.551 (point) and lowered PHerc1447 w060
by 0.02, failing the rule we fixed before the run (docs/second_benchmark.md). The rows of the five scrolls that are not
reserved Grand Prize scrolls (PHerc0139, 0332, 1451, MANB, Paris4) come from this development run only; no raw file is
shipped for them.
| scroll | legacy (r11) agree / dist | NEW (= core) agree / dist | NEW agree p10 over slices |
|---|---|---|---|
| PHerc0125 | 0.9786 / 182.1 | 0.9797 / 258.3 | 0.9494 |
| PHerc0211 | 0.9465 / 396 | 0.9774 / 149.8 | 0.9284 |
| PHerc0358 | 0.9195 / 674.8 | 0.9401 / 452.4 | 0.8655 |
| PHerc0800 | 0.9336 / 865.1 | 0.9667 / 644.4 | 0.9234 |
| PHerc0813 | 0.8964 / 907.6 | 0.9054 / 852.9 | 0.8245 |
| PHerc0826 | 0.8591 / 885.6 | 0.9439 / 421.8 | 0.899 |
| PHerc1203 | 0.9611 / 371.3 | 0.9718 / 348 | 0.9347 |
| PHerc0139 | 0.9761 / 1379.8 | 0.9798 / 1698.7 | 0.9584 |
| PHerc0332 | 0.9995 / 285.6 | 0.9996 / 237.6 | 0.9989 |
| PHerc1451 | 0.9976 / 343.7 | 0.997 / 356.8 | 0.9919 |
| PHercMANB | 0.9197 / 1342.9 | 0.9603 / 706.1 | 0.9726 |
| PHercParis4 | 0.9675 / 1428.2 | 0.9671 / 1775.1 | 0.9182 |
| mean | 0.946 (worst 0.859, p10-mean 0.878) | 0.966 (worst 0.905, p10-mean 0.930) | |

## 3. Core vs legacy on the 7 official files of reserved scrolls (release run ves-rel6-2, docs/umbilicus_core_vs_official.json)
Same metric (bench/umb_calib.py), eval slices every 128 level-0 z below the reserved third; the core values equal the NEW
column above for every scroll.
| | legacy | core |
|---|---|---|
| mean agree over the 7 scrolls | 0.928 | 0.955 |
| worst scroll | 0.859 (PHerc0826) | 0.905 (PHerc0813) |
| mean of the per-scroll 10th percentiles over slices | 0.849 | 0.904 |
Core has the higher mean on every one of the 7 scrolls (smallest gain PHerc0125 0.979 → 0.980, largest PHerc0826 0.859 →
0.944). Its settings were chosen on the 12 files of section 2, so this is in-sample; it involves no ink labels.

## 4. Inside the reserved thirds: fit spread and how much the choice changes (docs/umbilicus_core_reserved.json)
Spread = median distance (level-0 voxels) of a slice's coherent sheet-normal lines from the axis; the tool warns above 700.
Slices from the run's --zroi start to the volume end. Agreement = fraction of coherent papyrus pixels on which legacy and
core give the same recto side (slices every 128 z; bench/umb_core.py reserved-agree).
| scroll | core: median spread, slices above 700 | legacy: median spread, slices above 700 | legacy vs core agreement, mean (lowest slice) | whole volume median spread, core / legacy |
|---|---|---|---|---|
| PHerc0191 | 603, 4 of 26 | 580, 4 of 26 | 0.986 (0.935) | 572 / 535 |
| PHerc0257 | 633, 7 of 23 | 610, 1 of 23 | 0.939 (0.832) | 595 / 552 |
| PHerc0268 | 782, 12 of 18 | 757, 12 of 18 | 0.987 (0.876) | 963 / 931 |
| PHerc1218 | 755, 17 of 28 | 717, 15 of 28 | 0.910 (0.644) | 631 / 588 |
| PHerc1447 | 616, 6 of 29 | not recorded (estimate made before the spread field existed) | 0.935 (0.253) | 596 / – |
| PHerc1545 | 794, 22 of 27 | 693, 12 of 27 | 0.850 (0.569) | 703 / 632 |
The spread is the legacy fit's own quality number, so legacy's spread tends to be lower by construction; a higher core
spread is not by itself evidence that core is worse. A spread above 700 says the sheet normals do not meet in one axis
(flattened or deformed papyrus), where any centre is a guess. The two estimates disagree on the recto side for 1–15 % of
the papyrus on average, more on single slices (down to 0.253 agreement on one PHerc1447 slice).

## 5. Hand check (docs/umb_check_<scroll>.png)
Six axial CT slices spread over each reserved third (level 3), legacy centre red ×, core cyan +, with their distance in
level-0 voxels in each title:
- PHerc0191: 78–347 apart, both near the middle of the papyrus.
- PHerc0268: 146–363 apart on the first five slices, both near the middle.
- PHerc0257: 148–616 apart on the first five slices.
- PHerc1545: on the first two slices (z 14,556 and 15,720) legacy sits at the edge of the section, 1,177 and 1,056 voxels
  from core, which sits in the papyrus; higher up 209–633 apart. Here core is visibly the better centre.
- PHerc1218 (232–588 apart) and PHerc1447 (57–709 apart): crushed, flattened sections; both centres lie inside the
  papyrus and the CT does not show which one is right.
- The top slice of PHerc0257 (z 18,347) holds only a small fragment, and those of PHerc0268 (z 14,420), PHerc1218
  (z 22,601) and PHerc1447 (z 23,622) show the mount or loose fragments rather than the scroll; the distances there
  (1,072, 441, 983, 884) mean nothing.

For PHerc1218 and PHerc1447 in particular, and wherever the spread is above 700, the recto side may be wrong over parts of
the reserved third; official umbilicus files would remove the risk (data/umb/official/<scroll>.json, then
python3 bench/reserved_manifest.py build).

## 6. Against hand-made axes of the same six scrolls (22.12.2026, docs/umbilicus_handmade.txt, docs/umbilicus_handmade_check.py)
The organisers' bucket has no file for these six scrolls, but hand-made axes exist for all of them:
[herculaneum-umbilici](https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici) by Aleksei Drobkov (MIT), on the same volumes. We
found them after the release runs, so neither estimate was tuned on them (four of the 12 files core was tuned on are by the same author, for other scrolls). Median distance to the hand-made axis, in mm, on
slices every 128 z, over the whole axis / inside the reserved third:
| scroll | core | legacy |
|---|---|---|
| PHerc0191 | 5.86 / 5.71 | 5.75 / 6.27 |
| PHerc0257 | 2.48 / 2.87 | 5.33 / 4.33 |
| PHerc0268 (two winding centres on part of it, per the author) | 10.51 / 7.93 | 10.65 / 7.83 |
| PHerc1218 | 2.14 / 2.21 | 2.79 / 3.48 |
| PHerc1218, against Iyán Dopico's axis | 0.69 / 0.83 | 2.65 / 3.61 |
| PHerc1447 | 2.37 / 6.78 | 5.20 / 4.90 |
| PHerc1545 | 2.65 / 2.47 | 4.93 / 6.78 |
| median of the six (first author) | 2.57 / 4.29 | 5.27 / 5.58 |
Core is clearly closer than legacy on four of the six scrolls (PHerc0257, 1218, 1447, 1545) and level with it on PHerc0191 and PHerc0268
(differences of about 0.1 mm, which change sign with the choice of slices). Inside the reserved third it is worse on PHerc1447.
But 2.57 mm is not good: villa's own vc_gen_umbilicus --uncrush reports 1.66 mm on its held-out scrolls (PR #2123). **Use a
hand-made axis where one exists**, and treat core as a fallback. infer.py reads the files as they are (--umbilicus FILE). For the
reserved runs: copy <scroll>_umbilicus.json to data/umb/official/<scroll>.json, run python3 bench/reserved_manifest.py build,
then env/run_reserved.sh as before (checked with all six files, dry run OK; the manifest will then call them "official").
Our release runs did not use them, and we have not measured what they change in the ink output.
