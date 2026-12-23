# Models in the entry, what they were trained on, and the data we used

We train nothing, so the entry has no training data of its own to list. The training data of the third-party models
we use is theirs; we give what their cards and configs state, with links. **Regions with coordinates**: reader-v3 (the ink reader)
docs/third_party/reader-v3_training_regions.csv, the surface model docs/third_party/atlas-mini-h-allowed_windows.json; for the DINOvol
backbone only the list of scans is known (docs/dinovol_g256_scans.txt). Every network is a public checkpoint fetched by the Dockerfile at a pinned revision and verified by
sha256 (docs/weights_sha256.txt; argus-v3, fetched only for an image built with --build-arg WITH_ARGUS=1: ARGUS_SHA256 in
the Dockerfile), and run unchanged on every scroll.

Reserved regions (3D Ink Prize): the top third of the listed volume of PHerc0125, PHerc0191, PHerc0211, PHerc0257,
PHerc0268, PHerc0358, PHerc0800, PHerc0813, PHerc0826, PHerc1203, PHerc1218, PHerc1447, PHerc1545 (13 scrolls;
ink3d/reserved.json), plus other scans of the same physical region (the rules). Our training guard (assert_trainable in
ink3d/volume.py, used only by the native-3D student code in dev/student/, which infer.py does not use) knows two such other scans (PHerc0125 20261202110721 Paganin re-reconstruction,
PHerc1203 20260319130212 2.4 µm); it does not know of others.

| model | role | trained on | PHerc0841 (#2877) | reserved regions | licence |
|---|---|---|---|---|---|
| reader-v3 (domenicor046/reader-v3) | **the entry's 2.5D ink reader** (--mode entry, the default); named as allowed on the prize page | segments of 0009B, 0139, 0172, 0343P, 0500P2, 0814, 1667, Paris 4 (99 entries, each with volume and box in docs/third_party/reader-v3_training_regions.csv, from the author's train_config.json; the names in the checkpoint's stored config: docs/third_party/reader-v3_training_segments.txt; card: docs/third_party/reader-v3_README.md; labels: 70 entries huggingface.co/datasets/domenicor046/reader-v2-labels, MIT, and 29 entries the organisers' ink_9um label set, huggingface.co/buckets/scrollprize/datasets/tree/ink_9um; code: github.com/DomRusso2/reader-v3 @ 4a9f1c6) | no | none | MIT (card) |
| argus-v3 (ruiconte/argus-v3 @ dc8eaad) | 2.5D ink reader of the alternative modes alt_argus* only (not named on the prize page; not used by the entry; fetched only with --build-arg WITH_ARGUS=1) | weight average of 4 fine-tunes of reader-v3 on 30 % block-shares of the 70 native segments of domenicor046/reader-v2-labels (0009B ×14, 0139 ×20, 0172 ×4, 0343P ×6, 0500P2 ×18, 0814 ×8); one of the runs also used 2.4 µm renders of 0139, 1667, Paris 4, 0814 | never used (model card, which also excludes PHerc1447) | none | MIT |
| atlas-mini-h-allowed head (AlexSychovUN/atlas-mini-h-allowed @ 0a1df90) | surface + normal inside the crop (no ink output) | the allowed windows of ATLAS-15k @ fabd0c5: 17,098 windows of 128³ (results/windows.json of the model repository, sha256 db85c2053ee7e9637d48fc2fbc9c5c6be60cebb42befc015353bc5f72755b35c) | 645 geometry-only windows of scan 20250821151531 (overlap check in WRITEUP) | **our own check**: every window on a reserved volume ends below that volume's reserved start (docs/atlas_windows_reserved_check.json, bench/check_atlas_windows.py) | MIT |
| DINOvol backbone (scrollprize/g256_compassrope_qknorm_step_781000 @ b84d070) | features for the atlas head | VC-team pretraining on the scans in docs/dinovol_g256_scans.txt: self-supervised CT, mesh/object losses and an ink-object loss (weight 0.1) on the catalogue's ink labels (PHerc0009B, 0139, 0500P2, 0814, 0841, 1667, Paris 4 on 12.12.2026; none for PHerc1447 or PHerc0846A) | **yes**, including the three #2877 segments' ink labels | CT and mesh geometry of the reserved volumes, which the prize page's DINOvol exception allows | no licence on the model card; named as allowed by the prize page |

**Alternative modes alt_argus* only: the teachers behind argus-v3's labels.** The entry does not use argus-v3; the
Dockerfile fetches it only when the image is built with --build-arg WITH_ARGUS=1 (default: not fetched, and every default
command runs without it). The labels in domenicor046/reader-v2-labels (docs/third_party/
reader-v2-labels_manifest.csv, column teacher_map_s3) are ink-detection maps published by the organisers on the
Vesuvius Challenge open-data bucket (checked: the listed objects exist there), for non-reserved scrolls only: 66 segments
from the "new_canon_autoresearch_recipe" model and 4 from "timesformer_scroll5_july_retreat". We could not find those
models' own training data. The label set is published by the author of reader-v3, who trained reader-v3 on it too, so the same open question about the
teachers applies to the entry's reader; the prize page names reader-v3 as allowed. reader-v3's training regions are in
docs/third_party/reader-v3_training_regions.csv (docs/reader_v3_regions.py; no Grand Prize scroll). Its config reads the labels of 6 of the 29
ink_9um entries (pherc0139-w017, w028, w029, pherc1667-w028, w029, pherc0814-46527) from a folder named "pseudo"; the organisers publish
labels for the same six, and we do not know whether the author used those or his own. argus-v3 itself is not named on
the prize page. This, and the close scores of the two readers on our second benchmark, is why
the entry switched from argus-v3 to reader-v3 (scores of both in APPENDIX.md). The fourth argus-v3 run's 2.4 µm render segment IDs are not
published (ruiconte/ink-swarm transfer_prep.py takes them from a local folder); the scrolls are PHerc0139, 1667, Paris 4 and 0814,
none a Grand Prize scroll.

Training code of the third-party models (for the rule that the final model must be trainable "reproducibly from what
you submit"; we did not retrain them): reader-v3 (the entry) — github.com/DomRusso2/reader-v3. argus-v3 (alternative
modes only, WITH_ARGUS=1) — https://github.com/ruiconte/ink-swarm (main at 0adb666, 21.11.2026:
native_v2_prep.py, fit_transfer.py, transfer_prep.py, train.py); its card does not list the segment IDs of the 2.4 µm
renders used by its fourth run (PHerc0139, 1667, Paris 4, 0814 — none a Grand Prize scroll). atlas-mini-h-allowed —
https://github.com/AlexanderSychev2005/atlas-mini-h-allowed (main at 74d49df, 9.12.2026), training windows in
docs/third_party/atlas-mini-h-allowed_windows.json. DINOvol — released by
the Vesuvius Challenge team; named as allowed by the prize page.

Third-party code: Grudgeboy/incrop-3d-ink @ bbb3794 (MIT), surface windows and sheet splitting; ScrollPrize villa @ f182f60
(MIT), readers and model builders.

ATLAS-15k: published by its authors on Hugging Face at revision fabd0c5 (named as allowed by the prize page, restricted
to its windows outside the reserved regions; atlas-mini-h-allowed uses only those, checked above).

## Umbilicus files shipped (data/umb)
- official/: the organisers' files for PHerc0125, 0211, 0358, 0800, 0813, 0826, 1203 (open data, representations/umbilicus).
  Those of 0358, 0800, 0813 and 1203 are Aleksei Drobkov's hand-made axes (MIT, THIRD_PARTY.md), republished in the bucket.
  The reserved-region runs of these 7 scrolls use them.
- handmade/: Aleksei Drobkov's hand-made axes of PHerc0191, 0257, 0268, 1218, 1447 and 1545, which have no file in the
  organisers' bucket (github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici @ de7642a, MIT, unmodified; checksums in
  SOURCE.json). **The reserved-region runs of these 6 scrolls use them** (data/reserved_manifest.json, "umbilicus_kind":
  "hand-made (Drobkov)"). They were drawn on the CT, also inside the reserved thirds, and hold no ink information; the rules
  allow an umbilicus file as an extra input. Checks: docs/umbilicus_check.md, sections 6 and 7.
- estimated_core/: our CT-only estimate python -m ink3d.umbilicus --method core (release run ves-rel6-2) for the same 6
  scrolls. No run uses it since 22.12.2026; it is shipped for comparison. Each file carries its per-slice fit spread. Quality:
  docs/umbilicus_core_vs_official.json (against the 7 official files below the reserved thirds),
  docs/umbilicus_core_reserved.json and the hand-check images docs/umb_check_<scroll>.png (inside the reserved thirds),
  summarised in docs/umbilicus_check.md.
- estimated/: the legacy CT-only estimate (python -m ink3d.umbilicus, --method legacy, the default) for the same 6 scrolls.
  Kept for the benchmarks: data/umb/estimated/PHerc1447.json gives the recto side of the PHerc1447 benchmark windows
  (below the reserved third); the other five are not used by any run and are shipped for comparison (PHerc1447's was made
  by an earlier version of the tool, before the fit-spread field existed).
- PHerc0841 (#2877): bench/umb0841.json, our legacy estimate. PHerc0846A: estimated from the scan by the clean run itself
  (legacy method, bench/clean/run_clean.sh).
No umbilicus file was fitted to ink labels. The core method's settings were chosen on 12 published umbilici, z below the
reserved thirds only (ink3d/umbilicus.py).

## Evaluation-only data (never used for training)
- PHerc0841 #2877 labels (Vesuvius Challenge open data, 2026-09-18). Used to choose settings: reader context and the
  recto slab (about 40 inference-only slab/sheet configurations compared).
- PHerc1447 w058/w060 refined human labels (HF YoussefMoNader/ink-8um-pherc1447-surfaces, CC BY-NC 4.0; z below the
  reserved third) and PHerc0846A labels and meshes (github.com/jeff-j-chen/HercUeNet, MIT). Used for six decisions
  (docs/second_benchmark.md): three with a rule written before scoring (the slab adopted; an umbilicus estimator and a
  chart-tuned reader rejected) and three without (TTA kept; the reader switched from argus-v3 to reader-v3; frozen-feature
  heads rejected).
- PHerc0211 public segment crop1711-lines123-v9 (below the reserved third): agreement check with the official 2D map.
