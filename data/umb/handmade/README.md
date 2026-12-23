# Hand-made umbilicus files (not official, not ours)

Winding axes of PHerc0191, 0257, 0268, 1218, 1447 and 1545, annotated by hand by Aleksei Drobkov, MIT (LICENSE in this folder):
https://github.com/AlexeyDrobkovStrikesBack/herculaneum-umbilici at commit de7642ac9b38266e95192489e22fb13b7e2d13b6.
Byte-for-byte copies of `<scroll>_umbilicus.json`; checksums in SOURCE.json. The reserved runs of these six scrolls use them
(data/reserved_manifest.json, "umbilicus_kind": "hand-made (Drobkov)"), because the organisers' bucket has no file for them.

PHerc0268.json also has a key "branches" with the author's two winding centres. infer.py reads only the top-level line, the
upper (dominant) centre; what that means is in docs/umbilicus_check.md, section 7.
