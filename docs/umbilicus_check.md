# Which umbilicus files we use, and how good our CT-only estimate is (ink3d/umbilicus.py)

The umbilicus only decides which side of each predicted sheet is the recto. Use the organisers' file where there is one
(data/umb/official/), else a hand-made one (data/umb/handmade/). For scrolls with neither, ink3d/umbilicus.py has two CT-only methods: legacy (the default; a fit of the point
where the sheet normals converge) and core (the centre of the papyrus core per slice, smoothed along z).
- **Reserved-region runs**: official files for PHerc0125, 0211, 0358, 0800, 0813, 0826, 1203; hand-made files by Aleksei Drobkov
  (data/umb/handmade/, MIT, "hand-made (Drobkov)" in data/reserved_manifest.json) for PHerc0191, 0257, 0268, 1218, 1447, 1545.
  Until 22.12.2026 these six ran with our core estimate (data/umb/estimated_core/, kept for the comparisons below).
- **Benchmarks**: the legacy estimate (bench/umb0841.json, data/umb/estimated/PHerc1447.json, and PHerc0846A estimated by
  the clean run), unchanged, so no benchmark number depends on core.
Section 1 is about legacy on labelled meshes; sections 2–3 compare legacy and core on the official files; sections 4–5
compare them inside the reserved thirds; section 6 measures both against the hand-made axes; **section 7 tests the hand-made
axes themselves**, with the case of PHerc0268, which has two winding centres.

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

For PHerc1218 and PHerc1447 in particular, and wherever the spread is above 700, our estimate may put the recto on the wrong side
over parts of the reserved third. This is why the reserved runs now use hand-made axes (sections 6 and 7).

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
2.57 mm is not good: villa's own vc_gen_umbilicus --uncrush reports 1.66 mm on its held-out scrolls (PR #2123). So the reserved
runs use the hand-made axes, and core is a fallback for scrolls without any. The table is computed from the shipped files:
python docs/umbilicus_handmade_check.py data/umb/handmade . PHerc0191 PHerc0257 PHerc0268 PHerc1218 PHerc1447 PHerc1545.

## 7. The hand-made axes: what we checked before making them the default (22.–23.12.2026, docs/umbilicus_handmade_tests.json, docs/umbilicus_side_check.json)
The pass rule was written before the runs. Every test passed. Same settings everywhere; only the umbilicus file differs.

**On human labels (PHerc1447, z 11.0k–14.5k, below the reserved third; docs/umbilicus_mesh_side.py).** Share of the points of two labelled
meshes where the file gives the right side: hand-made 0.993 / 0.992 (w058 / w060), core 0.990 / 0.989, legacy 0.981 / 0.982.
AUC on the PHerc1447 point sets of the second benchmark, same points and code, hand-made against the legacy file the benchmark uses
(point / ±4): mean of the 4 windows 0.788 / 0.821 against 0.786 / 0.815, mean of the 2 tile sets 0.656 / 0.654 against 0.655 / 0.653. So the
hand-made axis is not worse here; the gain is small because both files already give the right side on nearly all of these points. We did
not run core on them: it gives the same side as the hand-made file on 99.6 % of both meshes.

**Without labels, inside the reserved thirds (docs/umbilicus_side_check.py, GPU).** The surface model marks the recto face of a sheet, so
the papyrus body must lie behind it, away from the scroll centre. In 400 random 128³ windows per scroll we count the voxels where the CT
behind the band is denser than in front of it. A wrong axis scores 1 − score, so 0.5 means no information. Brackets: 95 % interval over
windows.
| scroll | hand-made | core (old) | voxels where the two disagree | of those, body on the hand-made axis' side |
|---|---|---|---|---|
| PHerc0191 | 0.542 [0.533, 0.550] | 0.540 [0.531, 0.548] | 6.2 % | 0.515 [0.491, 0.535] |
| PHerc0257 | 0.520 [0.511, 0.529] | 0.519 [0.510, 0.529] | 2.2 % | 0.515 [0.469, 0.554] |
| PHerc0268 | 0.520 [0.513, 0.526] | 0.517 [0.510, 0.523] | 5.5 % | 0.529 [0.519, 0.539] |
| PHerc1218 | 0.531 [0.526, 0.537] | 0.530 [0.524, 0.535] | 3.0 % | 0.523 [0.509, 0.538] |
| PHerc1447 | 0.562 [0.555, 0.570] | 0.548 [0.540, 0.556] | 10.0 % | 0.571 [0.552, 0.591] |
| PHerc1545 | 0.526 [0.516, 0.536] | 0.524 [0.514, 0.533] | 4.8 % | 0.525 [0.507, 0.541] |
On our labelled regions, where the side is known, the same measure gives 0.691 (PHerc1447) and 0.619 (PHerc0841). It is a weak
measure on whole sections: the seven scrolls with an official file score 0.517–0.561 below their reserved thirds. The hand-made
axes score about the same, never below core, and win on four scrolls where the two disagree (PHerc0268, 1218, 1447, 1545); on PHerc0191
and 0257 the interval includes 0.5. A second draw of 400 windows per scroll (--seed 1, 23.12.2026, "reserved_seed_1" in the same JSON) gives scores of 0.518–0.572, again never
below core, but only three clear wins: PHerc0268 0.539 [0.521, 0.559], PHerc1447 0.589 [0.568, 0.609], PHerc1545 0.531 [0.515, 0.544];
PHerc1218 falls to 0.513 [0.493, 0.532] and is undecided, like PHerc0191 and 0257. So this check favours the hand-made axes; it does not prove that the side is right at any given
place. Where papyrus is folded back on itself, no single centre line can be right on both layers.

**How much changes.** Over the whole reserved third the hand-made and the core axis give the same recto side on this share of the
coherent papyrus pixels (mean over slices, lowest slice; bench/umb_core.py reserved-agree):
PHerc0191 0.945 (0.846); PHerc0257 0.983 (0.951); PHerc0268 0.959 (0.847); PHerc1218 0.951 (0.708); PHerc1447 0.899 (0.227); PHerc1545 0.965 (0.841).
Near the centre the change is large. End-to-end runs of env/run_reserved.sh on a slab of 128 × 128 × 1,536 voxels through the
hand-made centre, once with each file:
| scroll | z | distance of the two axes | voxels written (hand-made / core) | written voxels that change | correlation of ink where both wrote |
|---|---|---|---|---|---|
| PHerc0191 | 15,744–15,872 | 10.1 mm | 73 % / 71 % | 9 % | 0.66 |
| PHerc0257 | 15,360–15,488 | 2.0 mm | 78 % / 79 % | 12 % | 0.69 |
| PHerc0268 | 11,776–11,904 | 5.2 mm | 73 % / 67 % | 23 % | 0.57 |
| PHerc1218 | 18,816–18,944 | 1.4 mm | 69 % / 68 % | 10 % | 0.67 |
| PHerc1447 | 19,584–19,712 | 9.2 mm | 82 % / 82 % | 7 % | 0.53 |
| PHerc1545 | 17,280–17,408 | 3.2 mm | 87 % / 87 % | 9 % | 0.73 |
These slabs lie in reserved regions, so we show no picture of their ink.

docs/umb_handmade_check.png shows three CT slices per scroll with both centres (yellow circle hand-made, cyan + core). On PHerc1447 the
hand-made centre sits in the eye of the windings at z 17,547 and core does not.

**PHerc0268 has two winding centres.** The author (README and the "branches" key of his file, both of September 2026) marks a lower
centre from z 1,176 to 6,352 and an upper one from z 4,992 to 13,568, about 23 mm apart where they overlap. His file has the upper,
dominant one at the top level, and that is the only line infer.py reads. So:
- z 4,992–6,352: papyrus wound round the lower centre may get the wrong recto side.
- below z 4,992: the axis is held at the upper centre's first point, which is the wrong centre there.
- **the reserved third (z 9,888–14,833): the file has one centre, and we use it.** The author marks no second one there. His last point
  is z 13,568; above it the axis is held. Our CT slice at z 14,008 shows no papyrus.
Both problem ranges lie below the reserved region, so no judged output depends on them. A run of the lower part of this scroll would
need the lower branch (PHerc0268/branch_lower_umbilicus.json in his repository) for the papyrus round that centre.

**Places inside the reserved thirds where one centre per slice is not enough, by the author's own notes.** We checked these only in his notes,
not in the CT, and infer.py follows the single line of the file in both:
- PHerc0800 (the organisers' file, which we use, is his version of 23.9.2026; in his file of 30.9.2026 one of the 151 points, z 18,632, has
  moved by 9.3 mm): between z 18,260 and 18,632 the axis doubles back. He placed three centres on
  each of six slices, 9.0–13.6 mm from the first to the third; the file runs through one of them (multicentre/README.md in his repository).
- PHerc1447: near z 20,632–20,672 he suspects a second centre and leaves it open.
Papyrus wound round the other centres there may get the wrong recto side.

**How the files were reviewed.** An outside review of his September submission failed five of these six axes (PHerc0191, 0257, 1218, 1447,
1545), mostly for following the severe bends too loosely. The files we ship are his re-worked versions of 29–30.9.2026. All five improved, but by his own
turn-per-node measure none reaches the range of the axes that passed. PHerc0268 was left as it was; the reviewer called it extremely
hard. So these are the best axes we know of, not verified ones.

Other limits the author states: on PHerc1218 his axis is off by up to about 7 mm at z 7,500–9,500 (below the reserved third; Iyán
Dopico's axis is better there). On PHerc0191 he first judged the axis S-shaped, crossing some slices more than once, and later
re-placed the points. PHerc0268 misses his own smoothness limit (13.5 % of points against 10 %).
