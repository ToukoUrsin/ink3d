# Third-party material: who made it and under which licence
Checked on the owners' pages on 22.12.2026. Our own code and texts are MIT (LICENSE).
LICENSE covers only what was written for this repository. Third-party code, model weights, CT scans, labels and the figures made from
them (docs/*.png) keep their owners' terms, listed below.

## In this repository
| what | where | owner | licence |
|---|---|---|---|
| incrop-3d-ink @ bbb3794, unmodified | third_party/incrop-3d-ink/ | Grudgeboy, github.com/Grudgeboy/incrop-3d-ink | MIT (its LICENSE is in the folder) |
| Umbilicus files of PHerc0125, 0211, 0826 | data/umb/official/ | Vesuvius Challenge open data | CC BY-NC 4.0 |
| Umbilicus files of PHerc0358, 0800, 0813, 1203 | data/umb/official/ | annotated by hand by Aleksei Drobkov, github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici; we took the copies in the Vesuvius Challenge open data bucket | MIT (docs/third_party/herculaneum-umbilici_LICENSE.txt) |
| Umbilicus files of PHerc0191, 0257, 0268, 1218, 1447, 1545 (hand-made, not official) | data/umb/handmade/ | annotated by hand by Aleksei Drobkov, github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici @ de7642a (checksums in SOURCE.json), unmodified | MIT (its LICENSE is in the folder) |
| Umbilicus estimates | data/umb/estimated/, data/umb/estimated_core/ | ours, computed from the open CT volumes | derived from CC BY-NC 4.0 data; use them under the same terms |
| Figures with CT, labels or ink maps | docs/*.png | made by us from Vesuvius Challenge volumes and labels, and PHerc1447 labels by YoussefMoNader | CC BY-NC 4.0 |
| Model cards | docs/third_party/*_README.md | Domenico Russo (reader-v3), Louis Conte Roy De Puyfontaine (argus-v3), AlexSychovUN (atlas-mini-h-allowed), YoussefMoNader (v8-in) | as stated on each card |
| Label manifest of reader-v2-labels | docs/third_party/reader-v2-labels_manifest.csv | Domenico Russo | MIT |
| Training regions of reader-v3 | docs/third_party/reader-v3_training_regions.csv | compiled by us from Domenico Russo's train_config.json, the organisers' ink_9um README and the public meshes | our table: MIT |
| Training windows of atlas-mini-h-allowed | docs/third_party/atlas-mini-h-allowed_windows.json | AlexSychovUN | MIT |

The figures show public open data only. They contain no ink prediction from the reserved regions of the 3D Ink Detection Prize;
docs/umb_check_*.png and docs/umb_handmade_check.png show plain CT slices of those regions with two centre marks.

## Fetched when the image is built, not in this repository
| what | source (pinned revision and sha256 in third_party/incrop-3d-ink/fetch_weights.py and docs/weights_sha256.txt) | licence |
|---|---|---|
| reader-v3 | huggingface.co/domenicor046/reader-v3 | MIT |
| atlas-mini-h-allowed | huggingface.co/AlexSychovUN/atlas-mini-h-allowed | MIT |
| DINOvol backbone | huggingface.co/scrollprize/g256_compassrope_qknorm_step_781000 | none stated on the card; released by the Vesuvius Challenge team and named as allowed on the prize page |
| argus-v3, only with --build-arg WITH_ARGUS=1 | huggingface.co/ruiconte/argus-v3 | MIT |
| villa @ f182f60 | github.com/ScrollPrize/villa | MIT |

Comments in the Dockerfile and env/fetch_weights.sh speak of a mirror of the MIT weight files on this repository's GitHub release. There is
no such release yet, so WEIGHTS_MIRROR (optional, empty by default) has nothing to point to; the files come from the owners' pages above.

## Read when a benchmark runs
CT volumes and the PHerc0841 labels: Vesuvius Challenge open data, CC BY-NC 4.0. PHerc1447 labels:
huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces, CC BY-NC 4.0. PHerc0846A labels and meshes:
github.com/jeff-j-chen/HercUeNet, MIT.
