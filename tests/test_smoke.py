"""CPU smoke tests of shared utilities used by the entry: the AUC, the reserved-region guard, the reserved-region run plan
(data/reserved_manifest.json, env/run_reserved.sh --dry-run), the mode names and the second-benchmark check's report-only
argus-v3 rows. Run: python -m pytest -q tests.
(The student / unroll smoke tests are in dev/student/test_student.py; the inference tiling tests in tests/test_infer.py.)"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ink3d.evaluate import roc_auc
from ink3d.volume import RESERVED_JSON, assert_trainable, ReservedRegionError, load_reserved


def test_auc():
    assert abs(roc_auc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) - 0.75) < 1e-9
    assert abs(roc_auc(np.array([1, 1, 1, 1.0]), np.array([0, 1, 0, 1])) - 0.5) < 1e-9


def test_reserved_guard_blocks_listed_other_scans():
    reserved = load_reserved()
    blocked = json.loads(RESERVED_JSON.read_text())["blocked_other_scans"]
    assert blocked and all(reserved[v].get("whole_volume_reserved") for v in blocked)
    for v in blocked:
        with pytest.raises(ReservedRegionError):
            assert_trainable(f"https://x/volumes/{v}-2.4um.zarr", (0, 0, 0, 10, 10, 10), reserved=reserved)
    with pytest.raises(ReservedRegionError):      # top third of a listed 8-9 um scan
        assert_trainable("https://x/volumes/20250821151803-9.362um.zarr", (12600, 0, 0, 12700, 10, 10), reserved=reserved)
    assert_trainable("https://x/volumes/20250821151803-9.362um.zarr", (0, 0, 0, 12600, 10, 10), reserved=reserved)


def test_reserved_guard():
    reserved = {"20250101000000": {"scroll": "X", "z_reserved_from": 1000}}
    assert_trainable("s3://b/X/volumes/20250101000000-9um.zarr", (0, 0, 0, 900, 10, 10), reserved=reserved)
    try:
        assert_trainable("s3://b/X/volumes/20250101000000-9um.zarr", (900, 0, 0, 1001, 10, 10), reserved=reserved)
        raise AssertionError("guard failed")
    except ReservedRegionError:
        pass
    try:
        assert_trainable("s3://b/X/volumes/20250101000000-9um.zarr", (500, 0, 0, 520, 10, 10), level=1, reserved=reserved)
        raise AssertionError("guard failed (level)")
    except ReservedRegionError:
        pass


ROOT = Path(__file__).resolve().parents[1]


def test_reserved_manifest_matches_sources_and_is_aligned(tmp_path):
    man = json.loads((ROOT / "data" / "reserved_manifest.json").read_text())
    res = {v["scroll"]: (k, v) for k, v in load_reserved().items() if not v.get("whole_volume_reserved")}
    assert set(man["scrolls"]) == set(res) and len(res) == 13
    src = json.loads((ROOT / "data" / "umb" / "handmade" / "SOURCE.json").read_text())
    assert src["licence"].startswith("MIT") and len(src["commit"]) == 40 and len(src["sha256"]) == 6
    assert "MIT License" in (ROOT / "data" / "umb" / "handmade" / "LICENSE").read_text()
    for s, r in man["scrolls"].items():
        vid, v = res[s]
        z0, z1 = r["zroi"]
        assert z0 % 128 == 0 and 0 <= v["z_reserved_exact"] - z0 < 128 and z1 == v["shape_z"] == r["shape_zyx"][0]
        assert r["volume"].endswith("-masked.zarr") and f"/{s}/volumes/{vid}-" in r["volume"] and "vcd3d" not in r["volume"]
        off = ROOT / "data" / "umb" / "official" / f"{s}.json"
        want = ("official", "official") if off.exists() else ("handmade", "hand-made (Drobkov)")
        assert (r["umbilicus"], r["umbilicus_kind"]) == (f"data/umb/{want[0]}/{s}.json", want[1])
        if not off.exists():                                       # the author's file, unchanged, drawn on this volume
            f = ROOT / r["umbilicus"]
            assert hashlib.sha256(f.read_bytes()).hexdigest() == src["sha256"][s]
            assert r["volume"].endswith("/" + json.loads(f.read_text())["metadata"]["source_volume"])
        assert abs(r["l40s_hours_est"] - r["crops"] * 6.19 / 3600) < 0.06                  # single pass: each crop once
        assert abs(r["l40s_hours_est_block_schedule"] - r["crops"] * 1.953 * 6.19 / 3600) < 0.06
    sys.path.insert(0, str(ROOT))
    from bench.reserved_manifest import plan
    assert plan("all", remote=False) == 0
    assert plan("PHercX", remote=False) == 1
    man["scrolls"]["PHerc1447"]["umbilicus_kind"] = "official"                 # a hand-made file must not pass as official
    (tmp_path / "m.json").write_text(json.dumps(man))
    assert plan("PHerc1447", remote=False, manifest=tmp_path / "m.json") == 1


def test_two_centre_file_reads_as_its_dominant_centre():
    """PHerc0268: the author's file also has two "branches"; infer.py reads the top-level (upper) centre only, and in the
    reserved third the file has no second centre."""
    from ink3d.infer import load_umbilicus
    d = json.loads((ROOT / "data" / "umb" / "handmade" / "PHerc0268.json").read_text())
    lower, upper = sorted(d["branches"], key=lambda b: max(p["z"] for p in b["control_points"]))
    u = load_umbilicus(str(ROOT / "data" / "umb" / "handmade" / "PHerc0268.json"))
    assert len(u) == len(d["control_points"]) and d["dominant_branch"] == "upper"
    z0 = json.loads((ROOT / "data" / "reserved_manifest.json").read_text())["scrolls"]["PHerc0268"]["zroi"][0]
    assert max(p["z"] for p in lower["control_points"]) < z0 < max(p["z"] for p in upper["control_points"]) == u[-1, 0]


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_run_reserved_dry_run(tmp_path):
    """env/run_reserved.sh --dry-run: plain bash, no GPU, no docker, nothing computed; prints every command with --resume."""
    r = subprocess.run(["bash", str(ROOT / "env" / "run_reserved.sh"), "all", "--dry-run", "--no-remote-check", "--workers", "2",
                        "--runner", "docker", "--out", str(tmp_path / "o")], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "DRY RUN OK: 13 scroll(s)" in r.stdout and "CHECK FAIL" not in r.stdout
    cmds = [l.strip() for l in r.stdout.splitlines() if " ink3d infer " in l]
    assert len(cmds) == 26 and all("--resume" in c and "--workers 2" in c for c in cmds)
    assert "--zroi 12928 19416" in r.stdout and "data/umb/official/PHerc0211.json" in r.stdout
    assert "Umbilicus: 7 official, 6 hand-made (Drobkov)" in r.stdout and "estimated" not in r.stdout
    hand = [l for l in r.stdout.splitlines() if l.startswith("== PHerc") and "hand-made (Drobkov) umbilicus data/umb/handmade/" in l]
    assert len(hand) == 6, hand
    assert not (tmp_path / "o").exists()
    r = subprocess.run(["bash", str(ROOT / "env" / "run_reserved.sh"), "PHerc1447", "--dry-run", "--no-remote-check", "--workers", "4",
                        "--worker", "3", "--runner", "direct", "--out", str(tmp_path / "o"), "--", "--block", "768"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    cmds = [l.strip() for l in r.stdout.splitlines() if "python -m ink3d.infer" in l]
    assert len(cmds) == 1 and "--worker 3 --workers 4 --resume" in cmds[0] and cmds[0].endswith("--block 768")
    assert "data/umb/handmade/PHerc1447.json" in cmds[0] and "--zroi 16128 24297" in cmds[0]
    r = subprocess.run(["bash", str(ROOT / "env" / "run_reserved.sh"), "PHercX", "--dry-run", "--no-remote-check"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 1 and "RESERVED CHECK FAILED" in r.stdout


def test_mode_names_and_aliases():
    from ink3d import infer
    assert infer.ENTRY_MODE == "entry" and infer.INCROP_MODES["entry"]["reader"] == "readerv3"
    assert all(v["reader"] == "argusv3" for k, v in infer.INCROP_MODES.items() if k.startswith("alt_argus"))
    assert set(infer.INCROP_MODES) == {"entry", "alt_argus", "alt_argus_fast", "alt_argus_v21", "alt_argus_draft"}
    for old, new in infer.MODE_ALIASES.items():
        assert infer.canonical_mode(old) == new and new in infer.INCROP_MODES
    assert infer.INCROP_MODES[infer.canonical_mode("quality_rv3")] == infer.INCROP_MODES["entry"]
    cfg = {c["name"]: c for c in json.loads((ROOT / "bench" / "cfg_entry.json").read_text())}
    assert {k: v for k, v in cfg["entry"].items() if k != "name"} == infer.INCROP_MODES["entry"]
    assert {k: v for k, v in cfg["alt_argus"].items() if k != "name"} == infer.INCROP_MODES["alt_argus"]
    exp = json.loads((ROOT / "bench" / "expect_table.json").read_text())
    assert exp["entry_mode"] == "entry"


def test_check_clean_needs_no_argus(tmp_path):
    """bench/clean/check_clean.py: the checked values are the entry's and the control's reader-v3 column only; argus-v3 rows
    are report only (absent: PASS; present and off: still PASS, printed)."""
    sys.path.insert(0, str(ROOT / "bench" / "clean"))
    import check_clean
    exp = json.loads((ROOT / "bench" / "clean" / "expect_clean.json").read_text())
    assert all(set(labs) == {"entry"} for labs in exp["sets"].values())
    assert all(set(v) == {"readerv3|s+1|c+0"} for v in exp["control_2d"].values())
    got = {"sets": {k: {"entry": dict(v["entry"]), "stock_incrop": {"point": 0.5, "max4": 0.5, "far_near_ink": 1.0}}
                    for k, v in exp["sets"].items()},
           "control_2d": {k: dict(v) for k, v in exp["control_2d"].items()}}
    f = tmp_path / "s.json"
    f.write_text(json.dumps(got))
    assert check_clean.main([str(f)]) == 0
    k0 = next(iter(got["sets"]))
    got["sets"][k0]["alt_argus"] = {"point": 0.0, "max4": 0.0}           # report only: off, still PASS
    f.write_text(json.dumps(got))
    assert check_clean.main([str(f)]) == 0
    got["sets"][k0]["entry"]["point"] += 0.05                            # the entry off: FAIL
    f.write_text(json.dumps(got))
    assert check_clean.main([str(f)]) == 1
