"""The reserved regions of the 3D Ink Prize as one manifest (data/reserved_manifest.json), and the checks
env/run_reserved.sh runs before it prints or starts anything. Standard library only (runs on a host without torch).

  python3 bench/reserved_manifest.py build [--out data/reserved_manifest.json]      # (re)write it from the sources below
  python3 bench/reserved_manifest.py plan SCROLL|all [--remote]                      # check it; one ROW line per scroll

Sources: ink3d/reserved.json (the 13 reserved level-0 volumes: scroll, shape_z, z_reserved_exact = floor(2 * shape_z / 3)),
docs/count_<scroll>_t2.json (the open-data volume URL of that scan, the plain "-masked.zarr" level-0 volume, and the number of
256^3 crops at stride 128 with >= 2 % papyrus in the reserved third, bench/count_third.py), data/umb/ (official/<scroll>.json
when the organisers published one, else estimated_core/<scroll>.json from python -m ink3d.umbilicus --method core;
"umbilicus_estimated" true, "umbilicus_kind" "estimated_core", with the estimate's fit spread over the run's z range;
data/umb/estimated/ holds the older legacy estimates the benchmarks used).
Per scroll: zroi = [floor(z_reserved_exact / 128) * 128, shape_z]: infer.py accepts only 128-aligned bounds (or the volume
end), so the run starts up to 127 slices below the reserved start (slices_below_reserved; those slices are not reserved).
L40S hours = crops x 1.0 (the single pass, infer.py's default: every crop of the grid once; the block schedule
--no-single-pass at --block 1024 computes x1.953) x 6.19 s per crop (one
L40S, end to end with the S3 read and TTA x8, docs/ablation.md; measured with argus-v3, the reader the entry used then; with
reader-v3 the same pipeline ran 5.57 s per crop against 5.59 s for argus-v3 on the PHerc1447 w058 render) / 3600; the crop count is that of the reserved third
(z_reserved_exact..shape_z), so the estimate leaves out the few slices below it. An estimate, not a measurement.
plan checks, per scroll: the manifest agrees with ink3d/reserved.json and data/umb; zroi[0] is a multiple of 128, at most
127 below z_reserved_exact and not above it, zroi[1] = shape_z; the umbilicus file exists and holds z/y/x points; the
voxel spacing in the volume name gives a 256^3 crop of at most 2.5 mm a side; with --remote also that the volume's level-0
array (VOLUME/0/.zarray) has the manifest's shape (skipped with a note when the network is unreachable). It prints
"CHECK ok|FAIL ..." lines and one tab-separated "ROW" line per scroll (scroll, volume, umbilicus, z0, z1, crops,
L40S hours, official|estimated_core, slices below, the estimate's median spread in the run's z range, its slices above
the warning level, its slices there; "-" for official files), and exits 1 when a check fails.
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "reserved_manifest.json"
CROPS_FACTOR = 1.0        # crops computed per crop of the grid: the single pass (infer.py default) computes each once
BLOCK_FACTOR = 1.953      # the block schedule (--no-single-pass) at --block 1024 (ink3d/infer.py), for reference
SPREAD_WARN = 700.0       # ink3d/umbilicus.py
SEC_PER_CROP = 6.19       # the entry, one L40S
CROP, ALIGN, MAX_MM = 256, 128, 2.5


def spacing_from_name(url):
    m = re.search(r"-(\d+(?:\.\d+)?)um-", url)
    return float(m.group(1)) if m else None


def remote_shape(url, timeout=20):
    with urllib.request.urlopen(url.rstrip("/") + "/0/.zarray", timeout=timeout) as r:
        return json.loads(r.read())["shape"]


def build(out):
    res = json.loads((ROOT / "ink3d" / "reserved.json").read_text())
    scrolls = {}
    for vid, v in sorted(res["volumes"].items(), key=lambda kv: kv[1]["scroll"]):
        if v.get("whole_volume_reserved"):
            continue
        s = v["scroll"]
        cnt = json.loads((ROOT / "docs" / f"count_{s}_t2.json").read_text())
        url = cnt["url"]
        assert f"/{s}/volumes/{vid}-" in url and url.endswith("-masked.zarr"), url
        assert cnt["z"] == [v["z_reserved_exact"], v["shape_z"]], (s, cnt["z"])
        off = ROOT / "data" / "umb" / "official" / f"{s}.json"
        umb = off if off.exists() else ROOT / "data" / "umb" / "estimated_core" / f"{s}.json"
        z0 = v["z_reserved_exact"] // ALIGN * ALIGN
        spread = None
        if not off.exists():
            u = json.loads(umb.read_text())
            assert u.get("method") == "core", (s, "data/umb/estimated_core must hold --method core files")
            sp = [r["spread"] for r in u["slices"] if z0 <= r["z"] < v["shape_z"] and r["spread"] is not None]
            sp_sorted = sorted(sp)
            med = (sp_sorted[len(sp) // 2] + sp_sorted[(len(sp) - 1) // 2]) / 2 if sp else None
            spread = {"median": round(med, 1) if med is not None else None, "slices": len(sp),
                      "above_warn": sum(x > SPREAD_WARN for x in sp), "warn": SPREAD_WARN}
        sp = spacing_from_name(url)
        try:
            shape = remote_shape(url)
        except Exception as e:                                         # noqa: BLE001
            raise SystemExit(f"{url}: cannot read the level-0 shape ({e}); build needs the network")
        assert shape[0] == v["shape_z"], (s, shape)
        crops = int(cnt["crops_with_papyrus"])
        scrolls[s] = {"volume_id": vid, "volume": url, "shape_zyx": shape, "spacing_um": sp,
                      "crop_mm": round(CROP * sp / 1000, 3), "umbilicus": str(umb.relative_to(ROOT)),
                      "umbilicus_estimated": not off.exists(),
                      "umbilicus_kind": "official" if off.exists() else "estimated_core",
                      **({"umbilicus_spread": spread} if spread else {}), "z_reserved_exact": v["z_reserved_exact"],
                      "zroi": [z0, v["shape_z"]], "slices_below_reserved": v["z_reserved_exact"] - z0,
                      "crops": crops, "crops_source": f"docs/count_{s}_t2.json",
                      "l40s_hours_est": round(crops * CROPS_FACTOR * SEC_PER_CROP / 3600, 1),
                      "l40s_hours_est_block_schedule": round(crops * BLOCK_FACTOR * SEC_PER_CROP / 3600, 1)}
    tot = sum(r["crops"] for r in scrolls.values())
    man = {"note": ("The 13 reserved regions of the 3D Ink Prize (top third of each listed level-0 volume, z >= z_reserved_exact) "
                    "as env/run_reserved.sh runs them with the entry (infer.py defaults: --mode entry --seamless, single pass, "
                    "--resume). Written by python3 bench/reserved_manifest.py build; see its docstring for the sources and the "
                    "checks. volume = the open-data level-0 OME-Zarr ('-masked.zarr', not a vcd3d variant); umbilicus = "
                    "data/umb/official/<scroll>.json when published, else data/umb/estimated_core/<scroll>.json "
                    "(umbilicus_estimated true, umbilicus_kind estimated_core: the CT-only estimate of python -m "
                    "ink3d.umbilicus --method core, with umbilicus_spread = its median fit spread over the run's z range in "
                    "level-0 voxels, the slices above the warning level 700 and the slices counted; use an official file "
                    "instead when one exists); zroi = "
                    "[floor(z_reserved_exact / 128) * 128, shape_z]: 128-aligned so infer.py accepts it, which starts the run "
                    "slices_below_reserved (< 128) slices below the reserved start (not reserved; ignore them when judging). "
                    "crops = 256^3 crops at stride 128 with >= 2 % papyrus in the reserved third (bench/count_third.py, "
                    "crops_source); l40s_hours_est = crops x crops_factor x sec_per_crop_l40s / 3600 (an estimate; the single pass "
                    "computes each crop of the grid once; l40s_hours_est_block_schedule = the same with the block schedule "
                    "--no-single-pass, x block_factor; split it over --workers)."),
           "crops_factor": CROPS_FACTOR, "block_factor": BLOCK_FACTOR, "sec_per_crop_l40s": SEC_PER_CROP, "crop": CROP, "z_align": ALIGN,
           "scrolls": scrolls,
           "total": {"scrolls": len(scrolls), "crops": tot, "l40s_hours_est": round(tot * CROPS_FACTOR * SEC_PER_CROP / 3600, 1),
                     "l40s_hours_est_block_schedule": round(tot * BLOCK_FACTOR * SEC_PER_CROP / 3600, 1),
                     "umbilicus_estimated": sorted(s for s, r in scrolls.items() if r["umbilicus_estimated"])}}
    Path(out).write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {out}: {len(scrolls)} scrolls, {tot} crops, ~{man['total']['l40s_hours_est']} L40S-h")


def plan(target, remote, manifest=MANIFEST):
    man = json.loads(Path(manifest).read_text())
    res = json.loads((ROOT / "ink3d" / "reserved.json").read_text())
    by_scroll = {v["scroll"]: (vid, v) for vid, v in res["volumes"].items() if not v.get("whole_volume_reserved")}
    bad = 0

    def check(ok, msg):
        nonlocal bad
        bad += not ok
        print(f"CHECK {'ok  ' if ok else 'FAIL'} {msg}")
    check(set(man["scrolls"]) == set(by_scroll),
          f"manifest lists the {len(by_scroll)} reserved volumes of ink3d/reserved.json ({len(man['scrolls'])} in the manifest)")
    names = sorted(man["scrolls"]) if target == "all" else [target]
    if target != "all" and target not in man["scrolls"]:
        print(f"CHECK FAIL unknown scroll {target}; the manifest has: {' '.join(sorted(man['scrolls']))}")
        return 1
    reach = None
    for s in names:
        r = man["scrolls"][s]
        vid, v = by_scroll.get(s, (None, {}))
        z0, z1 = r["zroi"]
        sp = spacing_from_name(r["volume"])
        u = ROOT / r["umbilicus"]
        off = ROOT / "data" / "umb" / "official" / f"{s}.json"
        ok = (r["volume_id"] == vid and f"/{s}/volumes/{vid}-" in r["volume"] and r["volume"].endswith("-masked.zarr")
              and r["z_reserved_exact"] == v.get("z_reserved_exact") and r["shape_zyx"][0] == v.get("shape_z"))
        check(ok, f"{s}: volume {vid} (level-0 '-masked.zarr'), shape z {r['shape_zyx'][0]}, reserved from z "
                  f"{r['z_reserved_exact']} = ink3d/reserved.json")
        check(z0 % ALIGN == 0 and 0 <= r["z_reserved_exact"] - z0 < ALIGN and z1 == r["shape_zyx"][0]
              and r["slices_below_reserved"] == r["z_reserved_exact"] - z0,
              f"{s}: --zroi {z0} {z1} (128-aligned start, {r['z_reserved_exact'] - z0} slices below the reserved start; end = volume end)")
        check(sp is not None and CROP * sp / 1000 <= MAX_MM + 1e-9,
              f"{s}: spacing {sp} um from the volume name -> 256^3 crop {CROP * (sp or 0) / 1000:.3f} mm <= 2.5 mm")
        try:
            d = json.loads(u.read_text())              # the two formats ink3d.infer.load_umbilicus reads
            if isinstance(d, dict) and "control_points" in d:
                pts = [[p["z"], p["y"], p["x"]] for p in d["control_points"] if p.get("inside", True)]
            else:
                pts = d.get("points", d) if isinstance(d, dict) else d
            zs = [float(p[0]) for p in pts]
            uok = len(pts) >= 2 and all(len(p) == 3 for p in pts)
            cov = f"z {min(zs):.0f}..{max(zs):.0f}" + ("" if min(zs) <= z0 and max(zs) >= z1 - ALIGN else " (beyond its points the axis is held at the nearest point, np.interp)")
        except Exception as e:                                         # noqa: BLE001
            uok, cov = False, f"unreadable ({e})"
        kind_ok = (("/official/" in r["umbilicus"] and r.get("umbilicus_kind", "official") == "official") if off.exists() else
                   ("/estimated_core/" in r["umbilicus"] and r.get("umbilicus_kind") == "estimated_core"
                    and uok and isinstance(d, dict) and d.get("method") == "core"))
        check(uok and r["umbilicus_estimated"] == (not off.exists()) and kind_ok,
              f"{s}: umbilicus {r['umbilicus']} ({'estimated_core (python -m ink3d.umbilicus --method core): no official file in data/umb/official' if r['umbilicus_estimated'] else 'official'}), "
              f"{len(pts) if uok else 0} points, {cov}")
        if remote and reach is not False:
            try:
                shp = remote_shape(r["volume"])
                reach = True
                check(list(shp) == list(r["shape_zyx"]), f"{s}: remote level-0 shape {shp} = manifest {r['shape_zyx']}")
            except Exception as e:                                         # noqa: BLE001
                if reach is None:
                    reach = False
                    print(f"NOTE remote check skipped: {r['volume']}/0/.zarray not readable ({type(e).__name__}: {e})")
                else:
                    check(False, f"{s}: remote level-0 shape not readable ({e})")
        spd = r.get("umbilicus_spread") or {}
        print("ROW\t" + "\t".join(map(str, (s, r["volume"], r["umbilicus"], z0, z1, r["crops"], r["l40s_hours_est"],
                                              r.get("umbilicus_kind", "estimated" if r["umbilicus_estimated"] else "official"),
                                              r["slices_below_reserved"], spd.get("median", "-"), spd.get("above_warn", "-"),
                                              spd.get("slices", "-")))))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--out", default=str(MANIFEST))
    p = sub.add_parser("plan"); p.add_argument("scroll"); p.add_argument("--remote", action="store_true")
    p.add_argument("--manifest", default=str(MANIFEST))
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(a.out); return 0
    return plan(a.scroll, a.remote, a.manifest)


if __name__ == "__main__":
    sys.exit(main())
