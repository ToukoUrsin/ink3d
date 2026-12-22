"""Evidence of the whole-cross-section run (job_3.sh): PHerc0211 z 8704-9216, every y/x, infer.py defaults (the entry),
--worker i --workers 4 on 4 GPUs, worker 0 killed (docker kill = SIGKILL) after ~30 min and restarted with --resume.
Standard library only (runs on the job host).
  python3 full_slab_0211_report.py snapshot ZARR WORKER WORKERS Z0 Z1 OUT.json [BLOCK]  (at the kill: the worker's done markers + sha256
                                                                                 of their chunks; blocks as infer.py --zroi Z0 Z1)
  python3 full_slab_0211_report.py report SLAB_DIR ZARR OUT.json            (after the run: docs/full_slab_0211.json)
SLAB_DIR holds the logs w0.log (killed), w0r.log (resumed), w1.log .. w3.log, times.txt and kill_snapshot.json."""
import hashlib
import json
import os
import sys
from pathlib import Path

C = 128


def lines(p):
    out = []
    for ln in Path(p).read_text(errors="replace").splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def markers(zarr):
    d = Path(zarr) / "ink3d_done"
    return {f.stem: json.loads(f.read_text()) for f in sorted(d.glob("*.json"))} if d.is_dir() else {}


def chunk_files(zarr, blk):
    z0, y0, x0, z1, y1, x1 = blk
    out = []
    for arr in ("ink", "coverage"):
        for cz in range(z0 // C, -(-z1 // C)):
            for cy in range(y0 // C, -(-y1 // C)):
                for cx in range(x0 // C, -(-x1 // C)):
                    p = Path(zarr) / arr / str(cz) / str(cy) / str(cx)
                    if p.is_file():
                        out.append(p)
    return out


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def worker_blocks(zarr, worker, workers, z0, z1, B=1024):
    """The blocks infer.main gives this worker for --zroi z0 z1 (all y/x), same rule as infer.main."""
    D, H, W = json.loads((Path(zarr) / ".zattrs").read_text())["ink3d"]["shape"]
    y0, x0, y1, x1 = 0, 0, H, W
    blocks = [(bz, by, bx, min(bz + B, z1), min(by + B, y1), min(bx + B, x1))
              for bz in range(z0 - z0 % 128, z1, B) for by in range(y0 - y0 % 128, y1, B) for bx in range(x0 - x0 % 128, x1, B)]
    return blocks[worker::workers]


def snapshot(zarr, worker, workers, z0, z1, out, block=1024):
    m = markers(zarr)
    st = next((r for r in lines(Path(out).parent / f"w{worker}.log") if r.get("start")), {})
    keys = {"_".join(map(str, b)) for b in worker_blocks(zarr, worker, workers, z0, z1, block)}
    mine = {k: v for k, v in m.items() if k in keys}
    files = {}
    for k, v in mine.items():
        for p in chunk_files(zarr, v["block"]):
            files[str(p.relative_to(zarr))] = sha(p)
    Path(out).write_text(json.dumps({"worker": worker, "workers": workers, "markers_all_workers": len(m),
                                     "marker_blocks": {k: v["block"] for k, v in mine.items()}, "chunk_sha256": files,
                                     "start_line": st}, indent=1))


def tree_hash(zarr):
    rows = []
    for root, dirs, fs in os.walk(zarr):
        dirs[:] = sorted(d for d in dirs if d != "ink3d_done")
        for f in sorted(fs):
            p = Path(root) / f
            rows.append(f"{sha(p)}  {p.relative_to(zarr)}\n")
    rows.sort(key=lambda r: r.split("  ", 1)[1])
    return hashlib.sha256("".join(rows).encode()).hexdigest(), len(rows)


def size(zarr, sub=None):
    """(chunk files = files not starting with '.', bytes of all files) under zarr[/sub], without ink3d_done/."""
    n, b = 0, 0
    base = Path(zarr) / sub if sub else Path(zarr)
    for root, dirs, fs in os.walk(base):
        if "ink3d_done" in Path(root).parts:
            continue
        for f in fs:
            n += not f.startswith("."); b += (Path(root) / f).stat().st_size
    return n, b


def report(slab, zarr, out):
    slab = Path(slab)
    times = {}
    for ln in (slab / "times.txt").read_text().splitlines():
        kv = dict(t.split("=", 1) for t in ln.split()[1:] if "=" in t)
        times[ln.split()[0]] = {k: int(v) for k, v in kv.items()}
    runs = {}
    for tag in sorted(times):
        L = lines(slab / f"{tag}.log") if (slab / f"{tag}.log").exists() else []
        st = next((r for r in L if r.get("start")), {})
        done = next((r for r in L if r.get("done")), None)
        blocks = [r for r in L if "crops" in r and "block" in r]
        skipped = [r for r in L if r.get("skipped")]
        t = times[tag]
        runs[tag] = {"start_utc_epoch": t["start"], "end_utc_epoch": t["end"], "exit": t.get("rc"), "wall_s": t["end"] - t["start"],
                     "blocks_of_worker": st.get("blocks"), "of_blocks": st.get("of_blocks"),
                     "blocks_finished": len(blocks), "blocks_with_crops": sum(1 for r in blocks if r["crops"]),
                     "blocks_skipped_resume": len(skipped), "crops": sum(r["crops"] for r in blocks),
                     "skipped_empty_crops": sum(r.get("skipped_empty", 0) for r in blocks),
                     "done_line": done, "last_block_sec": blocks[-1]["sec"] if blocks else None,
                     **({"blocks_done_before": st.get("blocks_done_before")} if st.get("resume") else {})}
    start = min(t["start"] for t in times.values()); end = max(t["end"] for t in times.values())
    busy = sum(r["wall_s"] for r in runs.values())
    crops = sum(r["crops"] for r in runs.values())
    snap = json.loads((slab / "kill_snapshot.json").read_text()) if (slab / "kill_snapshot.json").exists() else {}
    m = markers(zarr)
    of_blocks = next((r["of_blocks"] for r in runs.values() if r.get("of_blocks")), None)
    unchanged = None
    if snap.get("chunk_sha256"):
        unchanged = all((Path(zarr) / k).is_file() and sha(Path(zarr) / k) == v for k, v in snap["chunk_sha256"].items())
    w0, w0r = runs.get("w0", {}), runs.get("w0r", {})
    res_blocks_w0 = set(map(tuple, (v for v in snap.get("marker_blocks", {}).values())))
    resume = {"killed": "worker 0 (docker kill, SIGKILL) at %s s into its run" % w0.get("wall_s"),
              "w0_blocks_finished_before_kill": w0.get("blocks_finished"), "w0_blocks_with_crops_before_kill": w0.get("blocks_with_crops"),
              "w0_crops_in_finished_blocks": w0.get("crops"),
              "w0_work_lost_s": None if w0.get("last_block_sec") is None else round(w0["wall_s"] - w0["last_block_sec"], 1),
              "markers_of_w0_at_kill": len(res_blocks_w0), "resume_run_blocks_done_before": w0r.get("blocks_done_before"),
              "resume_run_skipped": w0r.get("blocks_skipped_resume"), "resume_run_computed": w0r.get("blocks_finished"),
              "skipped_blocks_chunks_unchanged": unchanged, "chunks_checked": len(snap.get("chunk_sha256", {})),
              "markers_at_end": len(m), "all_blocks_done": of_blocks is not None and len(m) == of_blocks,
              "pass": bool(w0r.get("exit") == 0 and w0r.get("blocks_skipped_resume") == len(res_blocks_w0) > 0
                           and unchanged is not False and of_blocks is not None and len(m) == of_blocks
                           and (w0r.get("blocks_skipped_resume", 0) + w0r.get("blocks_finished", 0)) == w0r.get("blocks_of_worker"))}
    n_ink, b_ink = size(zarr, "ink"); n_cov, b_cov = size(zarr, "coverage"); n_all, b_all = size(zarr)
    th, nf = tree_hash(zarr)
    za = json.loads((Path(zarr) / ".zattrs").read_text()).get("ink3d", {})
    res = {"note": (f"Whole-cross-section run of the entry (infer.py defaults: --mode {za.get('mode')}, --seamless, --block 1024) on PHerc0211 "
                    "20250821151803 z 8704-9216 (every y and x; not in the reserved third, which starts at z 12944), no --near-points, "
                    "4 processes --worker i --workers 4 (one per L40S) into one zarr; worker 0 killed after ~30 min (docker kill) and "
                    "restarted with --resume. GPU-h busy = sum of the processes' wall times; allocated = 4 x wall. "
                    "Made by docs/release_jobs/full_slab_0211_report.py from the logs (docs/full_slab_0211_logs.txt)."),
           "volume": "PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr", "zroi": [8704, 9216],
           "zarr_ink3d_attrs": {k: za.get(k) for k in ("mode", "entry", "seamless", "crop", "step", "spacing_um", "predictor")},
           "blocks": of_blocks, "blocks_with_crops": sum(r["blocks_with_crops"] for k, r in runs.items()),
           "crops": crops, "wall_s": end - start, "wall_h": round((end - start) / 3600, 2),
           "gpu_hours_busy": round(busy / 3600, 2), "gpu_hours_allocated": round(4 * (end - start) / 3600, 2),
           "sec_per_crop_busy": round(busy / max(crops, 1), 2),
           "output": {"chunk_files": n_all, "bytes": b_all, "gb": round(b_all / 1e9, 3), "ink_chunks": n_ink, "ink_bytes": b_ink,
                      "coverage_chunks": n_cov, "coverage_bytes": b_cov, "tree_sha256": th, "tree_files": nf,
                      "tree_sha256_rule": "sha256 of the sorted 'sha256  relpath' lines of every file of the zarr except ink3d_done/"},
           "runs": runs, "resume_test": resume}
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("runs",)}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7], *(int(v) for v in sys.argv[8:9]))
    else:
        report(sys.argv[2], sys.argv[3], sys.argv[4])
