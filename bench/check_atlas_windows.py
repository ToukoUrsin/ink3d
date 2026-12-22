"""Check that no atlas-mini-h-allowed training window enters a 3D Ink reserved region (ink3d/reserved.json).
  python bench/check_atlas_windows.py WINDOWS_JSON [--out OUT_JSON]
WINDOWS_JSON: results/windows.json of AlexSychovUN/atlas-mini-h-allowed (docs/third_party/atlas-mini-h-allowed_windows.json;
low = x, y, z of a 128^3 window). A window is a violation when
  - it lies on a listed reserved volume and its z end (low[2] + 128) passes z_reserved_exact, or
  - it lies on a volume marked whole_volume_reserved (every z of that scan is reserved), or
  - it lies on another scan of a reserved scroll that reserved.json does not list (no z map to the reserved third).
Writes (stdout, and OUT_JSON when given): windows, by_reserved_volume (count and largest z end per listed volume),
violations (each window with its reason), scrolls (windows per scroll). Exit 1 if there is any violation."""
import argparse
import json
import re
import sys
from pathlib import Path


def scroll_of(w):
    if w.get("scroll"):
        return w["scroll"]
    m = re.search(r"/(PHerc\w+?)/volumes/", w["scan"])
    return m.group(1) if m else None


def check(W, R):
    reserved_scrolls = {v["scroll"] for v in R.values()}
    out = {"windows": len(W), "by_reserved_volume": {}, "violations": [], "scrolls": {}}
    for w in W:
        sc = scroll_of(w)
        out["scrolls"][sc] = out["scrolls"].get(sc, 0) + 1
        m = re.search(r"/volumes/(\d{14})", w["scan"]); vid = m.group(1) if m else None
        z1 = w["low"][2] + 128
        if vid in R:
            whole = bool(R[vid].get("whole_volume_reserved"))
            zr = None if whole else R[vid]["z_reserved_exact"]
            d = out["by_reserved_volume"].setdefault(R[vid]["scroll"] + "_" + vid, {"n": 0, "max_z_end": 0, "z_reserved_exact": zr,
                                                                                   **({"whole_volume_reserved": True} if whole else {})})
            d["n"] += 1; d["max_z_end"] = max(d["max_z_end"], z1)
            if whole:
                out["violations"].append({**w, "reason": "the whole scan is reserved (whole_volume_reserved)"})
            elif z1 > zr:
                out["violations"].append({**w, "reason": f"z end {z1} > z_reserved_exact {zr}"})
        elif sc in reserved_scrolls:
            out["violations"].append({**w, "reason": f"scan {vid} of reserved scroll {sc} is not in reserved.json (no z map)"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("windows"); ap.add_argument("--out", default=None)
    ap.add_argument("--reserved", default=str(Path(__file__).resolve().parents[1] / "ink3d" / "reserved.json"))
    a = ap.parse_args(argv)
    out = check(json.load(open(a.windows)), json.load(open(a.reserved))["volumes"])
    s = json.dumps(out, indent=1)
    print(s)
    if a.out:
        Path(a.out).write_text(s)
    return 1 if out["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
