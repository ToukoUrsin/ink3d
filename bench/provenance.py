"""Provenance of the evidence files in docs/: which run made each one (date, machine type, GPU, commit, docker image).

  # at the end of a GPU job (host side, plain python3): stamp this run's outputs
  python3 bench/provenance.py stamp --run-info OUT/run_info.json --map docs/metrics_2877.json=metrics.json ... --out OUT/provenance_A.json
  # in the repo: one docs/PROVENANCE.json from the run stamps plus git history for every other docs/ file
  python3 bench/provenance.py merge --runs A.json B.json --out docs/PROVENANCE.json

run_info.json (written by the job script): run name, UTC start/end, EC2 instance type, GPU (nvidia-smi), the commit the
image was built from, the image id (docker image inspect .Id = the "exporting config" digest of the build log) and the
manifest-list digest from the build log. stamp adds each file's sha256 so the stamp names the exact bytes committed, and
the code hash of the run (bench/code_hash.py: --code-hash VALUE or a code_hash.txt the run wrote; else run_info's
"code_hash"; else the code hash of the tree provenance.py itself runs from, which on the job machine is the code the image
was built from). Development commits do not exist in the published repository (a fresh history); the code hash does not
need them: recompute it on the published tree (python bench/code_hash.py) and compare with the stamps. merge records the
code hash of the current tree and, per stamped file, whether the run's code hash equals it (same_code_as_this_tree);
for a stamp without a code hash it is recomputed from the stamp's commit when the history has it.
Files that no stamped run produced get the last commit that changed them (git log) and, when known, the run that made
them; files made by an earlier code version than the release runs are marked so ("earlier code version"). A file whose
row has a run stamp and an entry in KNOWN gets KNOWN's status too (e.g. which mode it shows).
Standard library only.
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Runs before this provenance file existed, as recorded in their job logs / build logs (results kept off the repo).
H2_ABL = {"run": "ves-h2-abl (bench/run_ablation.sh)", "date": "2026-12-19", "machine": "g6e.4xlarge (spot)",
          "gpu": "NVIDIA L40S, driver 595.112.13", "commit": "9042a89 (branch hard2)",
          "image_id": "sha256:57c34d0eec13f4196d23ec213a2ad2e7349fdae46ea2817af8672846c1beccd5",
          "image_manifest_list": "sha256:84dfddb98ee85c3ca46b4d0a42ab34234122251578adac1cc622d36367ad9c87"}
R14 = {"run": "ves-w6-r14 (env/repro.sh, docker)", "date": "2026-12-18", "machine": "g6e.4xlarge (spot)", "gpu": "NVIDIA L40S",
       "commit": "5e1901e^ (master before 5e1901e)", "image_id": "sha256:3fe640b5d62f561c9eab192c785c1f3fb02e1c847eb55f54f2a1c58a0dfb1e20",
       "image_manifest_list": "sha256:9dfb3a78a1489e9c71cf763c09646eacab0ddfc546c5beb46d7af8783adda2fb"}
EARLIER = "earlier code version: made before the release commit by the code of the run named here (the entry was --mode " \
          "quality (argus-v3) until 19.12.2026 08:44 UTC, --mode fast from then until the first release commit, quality again " \
          "until 20.12.2026, and --mode quality_rv3 (reader-v3, named entry since 21.12.2026; quality is now alt_argus) from then on; " \
          "infer.py's OME-Zarr output came with the fast period)"
ENTRY_NOW = "mode entry (the entry, reader-v3; old name quality_rv3)"
R3_ENTRY = ("made by the R3 release code (code hash bff4dca0..., the run named here), whose entry and infer.py default was "
            "--mode quality (argus-v3), now the alternative alt_argus; not re-run with the entry (--mode entry)")
KNOWN = {
    "docs/ablation.md": {**H2_ABL, "status": EARLIER + "; rows quality and fast (argus-v3) both present"},
    "docs/profile_stages.json": {**H2_ABL, "status": EARLIER},
    "docs/fig_volume.png": {"status": ENTRY_NOW + ", infer.py --seamless output; bench/fig_volume.py, ink > 0.5, 1 mm bars"},
    "docs/fig_1447_w058.png": {"status": ENTRY_NOW + ", bench/render_1447_w058.sh: bench/render_seg.py on the w058 label "
                               "mesh, labels panel composed by bench/compose_fig_1447.py from the HF labels (rows 2700-3900, "
                               "cols 1000-3800, every 2nd pixel), 1 mm bars"},
    "docs/fig_1447_w058_stats.json": {"status": "bench/compose_fig_1447.py: AUC of the figure's render at the labelled pixels"},
    "docs/fallback_rv3_2877.json": {"status": "report only, R3 release: infer.py --mode quality_rv3 (then the fallback, now the "
                                    "entry; 'fallback' in the file) vs --mode quality (then the entry, argus-v3; 'entry' in "
                                    "the file) on #2877, bench/run_fallback_2877.sh (bench0841 + bench/fallback_rv3.py)"},
    "docs/fallback_rv3_second.json": {"status": "report only, R3 release: quality_rv3 (then the fallback, now the entry; "
                                      "'fallback' in the file) vs quality (then the entry, argus-v3; 'entry' in the file) on the "
                                      "second benchmark, bench/fallback_rv3.py on the npz of the clean run named here"},
    "docs/full_slab_0211.json": {"status": ENTRY_NOW + ": infer.py defaults (--mode entry --seamless --block 1024) on the whole "
                                 "PHerc0211 cross-section z 8704-9216 (non-reserved), 4 workers on 4 GPUs, worker 0 killed and "
                                 "restarted with --resume"},
    "docs/full_slab_0211_logs.txt": {"status": ENTRY_NOW + ": the per-worker infer.py logs of the run behind docs/full_slab_0211.json"},
    "docs/fig_0211_slab.png": {"status": ENTRY_NOW + ": axial slice z=8960 of the PHerc0211 slab run "
                               "(docs/full_slab_0211.json), bench/fig_volume.py, ink > 0.5"},
    "docs/gpu_tests.txt": {"status": "pytest tests with INK3D_REQUIRE_GPU=1 in the image of the run named here (GPU tests must run)"},
    "docs/reserved_dry_run.txt": {"status": "env/run_reserved.sh all --dry-run inside the image of the run named here: the 13 "
                                  "reserved-region commands (data/reserved_manifest.json), checked, nothing computed"},
    "docs/fig_0841_w00_infer.png": {"status": ENTRY_NOW + ", infer.py --seamless output of the whole #2877 w00 "
                                    "segment bbox, sampled on the mesh by bench/render_seg.py --from-zarr"},
    "docs/fig_0841_w00_infer_stats.json": {"status": ENTRY_NOW + "; stats.json of the render behind "
                                           "docs/fig_0841_w00_infer.png"},
    "docs/overlap_0211.json": {"status": EARLIER + "; bench/overlap0211.py, PHerc0211 development check"},
    "docs/b2877_entry_vs_old_slab.json": {"status": EARLIER + "; quality mode (argus-v3) vs the previous slab, bench0841"},
    "docs/gap_2877.json": {"status": EARLIER + "; development diagnostic"},
    "docs/overlap2877.json": {"status": ENTRY_NOW + "; bench/overlap2877.py on the #2877 bench outputs of the "
                              "repro run named here"},
    "docs/overlap_second_benchmark.json": {"status": ENTRY_NOW + "; bench/overlap_second.py on the outputs of the clean "
                                           "run named here (argus-v3 rows only when that run had argus-v3)"},
    "docs/clean_check.txt": {"status": "the check output (bench/clean/check_clean.py, OUT/clean/check_clean.txt) of the clean run "
                             "named here: CLEAN PASS / FAIL against bench/clean/expect_clean.json, report-only rows after it"},
    "docs/clean_timing.txt": {"status": "written by the job script from the clean run's wall times (out/build_time.txt)"},
    "docs/release_jobs": {"status": "host-side job scripts of the release runs (docker build, the image's commands, stamps); "
                          "not part of the image, excluded from the code hash (docs/)"},
    "docs/count_0211_t1.json": {"status": EARLIER + "; crop counts (bench/count_third.py, CT only, no model: unaffected by the mode)"},
    "docs/count_0841_t0.json": {"status": EARLIER + "; crop counts (CT only, unaffected by the mode)"},
    "docs/dinovol_g256_scans.txt": {"status": "earlier code version; a listing of the DINOvol pretraining scans (no model run)"},
    "docs/umbilicus_check.md": {"status": EARLIER + "; umbilicus agreement (python -m ink3d.umbilicus), unaffected by the mode"},
    "docs/r0211_stats.json": {"status": EARLIER + "; render_seg on PHerc0211 with the fast config (argus-v3, syms [0], slab -4..3, "
                              "as recorded in the file), before infer.py's OME-Zarr output"},
    "docs/throughput.jsonl": {"status": EARLIER + "; throughput lines of development runs (quality and fast, argus-v3)"},
    "docs/repro_timing.txt": {"status": "written by the job script from the run's build and repro wall times "
                              "(out/build_time.txt, out/repro/timing.txt)"},
    "docs/bootstrap.json": {"status": "bench/bootstrap.py --merge of the parts the runs listed here wrote: #2877 (the entry, "
                            "infer.py output, alt_argus (argus-v3) when the run had it, and the paired deltas of the entry against "
                            "A_stock and quality_v21 of the ablation; ablation steps) from the repro npz of the repro run and "
                            "the ablation npz of run ves-h2-abl; the second benchmark from the outputs of the clean run"},
    "docs/atlas_windows_reserved_check.json": {"status": "data check (bench/check_atlas_windows.py), no model run"},
    "docs/weights_sha256.txt": {"status": "checksums of the pinned weights, checked at every image build"},
    "docs/second_benchmark.md": {"status": "pre-registered rules and their record (text)"},
}
for _f in ROOT.glob("docs/count_PHerc*_t2.json"):
    KNOWN.setdefault(f"docs/{_f.name}", {"status": EARLIER + "; crop counts (CT only, unaffected by the mode)"})


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


_ABS = re.compile(r"(?<![\w.])/(?:[\w.+-]+/)*job/|(?<![\w.])/(?:home|root|bulk3|opt|tmp|mnt|data|srv|workspace)(?:/[\w.+-]+)*/")


def rel(v):
    """No absolute development-machine paths in provenance records: a path under a job directory becomes relative to
    it (/home/u/job/repro/x -> repro/x), any other absolute path keeps its last component only."""
    if isinstance(v, str):
        return _ABS.sub("", v)
    if isinstance(v, dict):
        return {k: rel(x) for k, x in v.items()}
    if isinstance(v, list):
        return [rel(x) for x in v]
    return v


def run_code_hash(a, info):
    """(code hash, source) for a stamp: --code-hash (a hex value or a code_hash.txt), run_info's code_hash, or this tree."""
    if a.code_hash:
        p = Path(a.code_hash)
        if p.is_file():
            return p.read_text().split()[0], f"{rel(a.code_hash)} (written by the run)"
        return a.code_hash, "--code-hash"
    if info.get("code_hash"):
        return info["code_hash"], "run_info.json"
    sys.path.insert(0, str(ROOT / "bench"))
    from code_hash import code_hash
    h, _, method = code_hash(ROOT)
    return h, f"bench/code_hash.py on this tree ({method})"


def stamp(a):
    info = json.loads(Path(a.run_info).read_text())
    out_dir = Path(a.run_info).parent
    ch, ch_src = run_code_hash(a, info)
    info = rel({**info, "code_hash": ch, "code_hash_source": ch_src})
    files = {}
    for m in a.map:
        doc, src = m.split("=", 1)
        p = Path(src) if Path(src).is_absolute() else out_dir / src
        files[doc] = {"from": rel(src), "code_hash": ch,
                      **({"sha256": sha256(p), "bytes": p.stat().st_size} if p.exists() else {"missing": True})}
    Path(a.out).write_text(json.dumps({"run": info, "files": files}, indent=1))
    print(json.dumps({"run": info.get("run"), "code_hash": ch, "files": len(files),
                      "missing": [k for k, v in files.items() if v.get("missing")]}))


def merge(a):
    runs = [rel(json.loads(Path(f).read_text())) for f in a.runs]      # older stamps may hold absolute paths
    res = {"note": "Provenance of every file in docs/ (bench/provenance.py). 'run' = the job that made the file (machine, "
                   "GPU, commit the docker image was built from, image id and manifest-list digest from its build log), "
                   "sha256 = the bytes that run produced (compare with the committed file). Files without a stamped run: "
                   "the last commit that changed them, the run when known, and whether they come from an earlier code "
                   "version than the current entry. code_hash = bench/code_hash.py of the code that made the file (the "
                   "run's code); code_hash at the top = this tree's code, which can be recomputed on the published files; "
                   "same_code_as_this_tree compares the two.", "head": git("rev-parse", "--short", "HEAD"), "files": {}}
    sys.path.insert(0, str(ROOT / "bench"))
    from code_hash import code_hash
    this_hash = code_hash(ROOT)[0]
    res["code_hash"] = this_hash
    if a.note_add:
        res["note_runs"] = a.note_add
    rev_hash = {}

    def hash_of_commit(commit):
        c = str(commit).split()[0] if commit else ""
        if c and c not in rev_hash:
            try:
                rev_hash[c] = code_hash(ROOT, c)[0]
            except Exception:
                rev_hash[c] = None
        return rev_hash.get(c)

    stamped = {}
    for r in runs:
        run = dict(r["run"])
        if not run.get("code_hash") and hash_of_commit(run.get("commit")):
            run["code_hash"] = hash_of_commit(run.get("commit"))
            run["code_hash_source"] = "recomputed by bench/code_hash.py --rev from the run's commit (development history)"
        for doc, v in r["files"].items():
            v = dict(v)
            v.setdefault("code_hash", run.get("code_hash"))
            if v["code_hash"] is None:
                del v["code_hash"]
            stamped.setdefault(doc, []).append({"run": run, **v})
    for p in sorted(ROOT.glob("docs/*")):
        doc = f"docs/{p.name}"
        if doc == "docs/PROVENANCE.json":
            continue
        last = git("log", "-1", "--format=%h %cI %s", "--", doc)
        row = {"last_commit": last[:120] if last else "not committed yet"}
        cands = stamped.get(doc, [])
        if len(cands) > 1 and p.exists():                                  # several runs wrote this file: the one committed
            h = sha256(p)
            match = [c for c in cands if c.get("sha256") == h]
            if match:
                row["also_made_by_other_runs"] = [c["run"].get("run") for c in cands if c is not match[0]]
                cands = match[:1]
        if cands and p.exists() and all("sha256" in c for c in cands) and not any(c["sha256"] == sha256(p) for c in cands):
            row["committed_bytes_match_run"] = False                       # e.g. a summary written from a run's outputs
            row["runs_with_related_output"] = [c["run"].get("run") for c in cands]
            hs = {c.get("code_hash") for c in cands}
            if len(hs) == 1 and None not in hs:
                row["code_hash"] = hs.pop()
                row["same_code_as_this_tree"] = row["code_hash"] == this_hash
            row.update(KNOWN.get(doc, {"status": "committed file differs from every run output listed"}))
            res["files"][doc] = row
            continue
        if len(cands) == 1:
            st = cands[0]
            row.update(st)
            if st.get("code_hash"):
                row["same_code_as_this_tree"] = st["code_hash"] == this_hash
            if "status" in KNOWN.get(doc, {}):
                row["status"] = KNOWN[doc]["status"]
            if "sha256" in st and p.exists():
                row["committed_bytes_match_run"] = sha256(p) == st["sha256"]
        elif cands:                                                        # sections from several runs, merged
            row["runs"] = cands
            row["status"] = "merged from the sections the runs listed here wrote"
            hs = {c.get("code_hash") for c in cands}
            if len(hs) == 1 and None not in hs:
                row["code_hash"] = hs.pop()
                row["same_code_as_this_tree"] = row["code_hash"] == this_hash
        else:
            row.update(KNOWN.get(doc, {"status": "no run recorded"}))
        res["files"][doc] = row
    res = rel(res)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"{len(res['files'])} files, {sum('sha256' in v for v in res['files'].values())} stamped by a run")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stamp"); s.add_argument("--run-info", required=True); s.add_argument("--map", nargs="+", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--code-hash", default="", help="the run's code hash: a hex value or the code_hash.txt the run wrote")
    m = sub.add_parser("merge"); m.add_argument("--runs", nargs="*", default=[]); m.add_argument("--out", required=True)
    m.add_argument("--note-add", default="", help="a note on the runs (e.g. how their code differs from this tree)")
    a = ap.parse_args()
    stamp(a) if a.cmd == "stamp" else merge(a)


if __name__ == "__main__":
    main()
