"""docs/third_party/reader-v3_training_regions.csv: every segment reader-v3 was trained on, with its box in the CT volume.

  python docs/reader_v3_regions.py TRAIN_CONFIG.json INK_9UM_README.md OUT.csv

TRAIN_CONFIG.json: github.com/DomRusso2/reader-v3, train_config.json (99 entries in 13 datasets, the same segments as in the
checkpoint's stored config). INK_9UM_README.md: the README of the organisers' ink_9um label set
(huggingface.co/buckets/scrollprize/datasets/tree/ink_9um); its tables map names such as pherc0139-w016 to public segments, whose
w-numbers differ. The other 70 names are those of domenicor046/reader-v2-labels (docs/third_party/reader-v2-labels_manifest.csv).
Box = "bbox" in the meta.json of the segment's public mesh on that volume (level-0 voxels, rounded outward). The labels lie on the
mesh, so the box contains all of them. Standard library only."""
import csv
import json
import math
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
T = Path(__file__).resolve().parent / "third_party"


def get(u):
    return urllib.request.urlopen(u, timeout=60).read().decode()


cfg = json.loads(Path(sys.argv[1]).read_text())["datasets"]
man = {(r["object"], r["segment"]): r["surface_volume_s3"] for r in csv.DictReader(open(T / "reader-v2-labels_manifest.csv"))}
aligned, native = {}, {}
for m in re.finditer(r"^\| (\S+) \|[^|]*\| \[.*?\]\(\S+?#(\S+?)/?\) \|", Path(sys.argv[2]).read_text(), re.M):
    (aligned if m.group(1).startswith("pherc") else native)[m.group(1)] = m.group(2)
jobs = []
for d in cfg:
    for n in d["segments"]:
        if "/labels/native9-" in d["segments_path"]:
            jobs.append((n, "ink_9um (native 9.362 um)", native[n]))
        elif "/aligned-scrollprizeorg-21slices" in d["segments_path"]:
            jobs.append((n, "ink_9um (aligned 2.4 um)", aligned[n]))
        else:
            jobs.append((n, "reader-v2-labels", man[(d["sampling_scroll"], n)]))


def row(j):
    n, src, sv = j
    seg = "/".join(sv.split("/")[:3])
    vol = re.search(r"volume-(\d{14})", sv).group(1)
    t = get(B + "?list-type=2&delimiter=/&prefix=" + urllib.parse.quote(seg + "/mesh/"))
    ms = sorted((p for p in re.findall(r"<Prefix>([^<]*)</Prefix>", t) if f"-on-{vol}-" in p), key=len)
    if not ms:
        return [n, src, seg, vol] + [""] * 8
    lo, hi = json.loads(get(B + ms[0] + "meta.json"))["bbox"]
    return [n, src, seg, vol, re.search(r"-([\d.]+)um", ms[0].split("-on-")[1]).group(1),
            *[f(v) for k in (2, 1, 0) for f, v in ((math.floor, lo[k]), (math.ceil, hi[k]))], ms[0]]


with ThreadPoolExecutor(6) as ex:
    rows = list(ex.map(row, jobs))
with open(sys.argv[3], "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow("name,labels,segment,volume,voxel_um,z_min,z_max,y_min,y_max,x_min,x_max,mesh".split(",")); w.writerows(rows)
print(len(rows), "rows,", sum(r[-1] == "" for r in rows), "without a mesh on the volume; scrolls:", sorted({r[2].split("/")[0] for r in rows}))
