"""Exact single-pass seamless inference: every crop of the global grid computed exactly once per run (ink3d/infer.py,
module docstring "Single pass"; the default schedule with --seamless).

The output is bit-identical to the block schedule (--seamless --no-single-pass, the reference): every voxel gets the same
float32 sums, added in the same order. The reference blends, per voxel, the crops that cover it in lexicographic order of
their starts (cz, cy, cx), acc += ink * w and wsum += w in float32, then ink = acc / wsum (uint8 x 255, rounded). Float
addition is not associative, so the single pass keeps that order exactly:

- Workers own disjoint, contiguous ranges of crop rows (crop starts in z; --worker i --workers n). A worker computes its
  crops in lexicographic order and adds each crop's ink * w and w into float32 accumulators, one per 128^3 output chunk,
  starting from 0: for every voxel whose covering crops all belong to this worker, the sums are the reference's sums,
  term by term. A chunk whose last crop (in that order) has been added is final: ink and coverage are written to the
  output chunk (whole chunks, so workers never share a chunk write) and its accumulator is dropped.
- With crop = 2 x step (the default 256 / 128) every voxel is covered by exactly two crop rows. At a boundary between two
  workers' row ranges the lower worker holds the first four terms of a voxel's sum (row k, in order: a prefix, so its
  running sum is exact) and the upper worker the last four (row k + 1). The upper worker therefore keeps the four terms
  of its first row separately per voxel ("slots" (by, bx), in the reference order) in the 128-voxel band where the two
  rows overlap. When both workers are done, a merge adds lower sum + slot 0 + slot 1 + slot 2 + slot 3 + upper sum, in
  that order (the missing terms are exact zeros: x + 0 = x), and writes the boundary chunks.
- Skipped crops (near-empty CT, --near-points) add nothing, as in the reference; a crop piece whose weight is all zero is
  not added (adding +0 changes nothing).

Memory and disk: the accumulators of the chunks the sweep has touched but not finished (about two to three 128-voxel
chunk layers of the worker's cross-section: the sweep is row-major) live in RAM up to --acc-ram-gb (default 16 GB;
float32 acc + wsum = 16 MB per 128^3 chunk, + 64 MB for the slot chunks of a worker's first row); beyond that the least
recently used ones spill to OUT/ink3d_sp/ (Blosc-lz4 compressed). The scratch directory also keeps each worker's
boundary-layer accumulators until the merge, then deletes them. No GPU block buffers (one crop at a time on the GPU).

Resume: progress is checkpointed (all dirty accumulators flushed, then OUT/ink3d_sp/RUN/w<i>/progress.json) every
--ckpt-sec seconds (default 600) and at the end; each accumulator file records the last crop added to it. A killed
worker restarted with --resume continues after the last checkpoint and never adds a crop twice (a crop already in an
accumulator file is skipped for that chunk), so the result equals an uninterrupted run (tests/test_infer.py kills one
with SIGKILL). A finished worker (done.json) restarted with --resume only retries the merges.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import socket
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

SP_DIR = "ink3d_sp"


def split_rows(rows, workers, weights=None):
    """Contiguous row ranges, one per worker; balanced by weights (e.g. crops near the points) when given."""
    R = len(rows)
    if weights is None or not R or float(np.sum(weights)) <= 0:
        b = [i * R // workers for i in range(workers + 1)]
    else:
        p = np.concatenate([[0.0], np.cumsum(np.asarray(weights, np.float64))])
        b = [0]
        for i in range(1, workers):
            j = int(np.argmin(np.abs(p - p[-1] * i / workers)))
            b.append(min(max(j, b[-1]), R))
        b.append(R)
    return [list(rows[b[i]:b[i + 1]]) for i in range(workers)]


def run_key(region, crop, step, workers, fingerprint, chunk):
    s = json.dumps({"region": [int(v) for v in region], "crop": crop, "step": step, "workers": workers, "fp": fingerprint,
                    "chunk": chunk}, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class _Codec:
    def __init__(self):
        try:
            from numcodecs import Blosc
            self.c = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
        except Exception:                       # noqa: BLE001  (numcodecs is in the image; plain bytes otherwise)
            self.c = None

    def enc(self, a):
        b = np.ascontiguousarray(a).tobytes()
        return bytes(self.c.encode(b)) if self.c is not None else b

    def dec(self, b, shape):
        raw = self.c.decode(b) if self.c is not None else b
        return np.frombuffer(raw, np.float32).reshape(shape).copy()


CODEC = _Codec()


class ChunkState:
    __slots__ = ("acc", "wsum", "sp", "sw", "last", "dirty")

    def __init__(self, shape, slots):
        self.acc = np.zeros(shape, np.float32); self.wsum = np.zeros(shape, np.float32)
        self.sp = np.zeros((4,) + tuple(shape), np.float32) if slots else None
        self.sw = np.zeros((4,) + tuple(shape), np.float32) if slots else None
        self.last = -1; self.dirty = False

    def nbytes(self):
        return self.acc.nbytes * 2 + (self.sp.nbytes * 2 if self.sp is not None else 0)

    def save(self, path):
        arrs = [self.acc, self.wsum] + ([self.sp, self.sw] if self.sp is not None else [])
        blobs = [CODEC.enc(a) for a in arrs]
        head = json.dumps({"shape": list(self.acc.shape), "slots": self.sp is not None, "last": int(self.last),
                           "sizes": [len(b) for b in blobs]}).encode() + b"\n"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            f.write(head)
            for b in blobs:
                f.write(b)
        os.replace(tmp, path)
        self.dirty = False

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            data = f.read()
        i = data.index(b"\n")
        h = json.loads(data[:i]); o = i + 1
        shape = tuple(h["shape"])
        st = ChunkState(shape, h["slots"])
        arrs = []
        for n, sz in enumerate(h["sizes"]):
            arrs.append(CODEC.dec(data[o:o + sz], ((4,) if n >= 2 else ()) + shape)); o += sz
        st.acc, st.wsum = arrs[0], arrs[1]
        if h["slots"]:
            st.sp, st.sw = arrs[2], arrs[3]
        st.last = int(h["last"])
        return st


def finalize(acc, wsum):
    """The reference's last step (ink3d.infer.run_block): ink = acc / wsum where wsum > 0, x 255, rounded; coverage."""
    a = torch.from_numpy(acc); w = torch.from_numpy(wsum)
    ink = torch.where(w > 0, a / w.clamp(min=1e-6), torch.zeros_like(a))
    return (ink * 255).round().clamp(0, 255).to(torch.uint8).numpy(), (w > 0).to(torch.uint8).numpy()


class SinglePass:
    """One worker of a single-pass run (see the module docstring)."""

    def __init__(self, out, region, crop, step, chunk, worker, workers, fingerprint, crop_starts, allowed=None,
                 ram_gb=16.0, ckpt_sec=600.0, ckpt_crops=0, log=print):
        self.out = Path(out); self.region = tuple(int(v) for v in region); self.crop, self.step, self.C = crop, step, chunk
        self.worker, self.workers = worker, workers
        self.crop_starts = crop_starts
        z0, y0, x0, z1, y1, x1 = self.region
        self.zs = crop_starts(z0, z1, crop, step, True)
        self.ys = crop_starts(y0, y1, crop, step, True)
        self.xs = crop_starts(x0, x1, crop, step, True)
        if workers > 1 and crop != 2 * step:
            raise SystemExit(f"--single-pass with --workers > 1 needs --crop = 2 x --step (got {crop}, {step}): use one worker "
                             "or --no-single-pass")
        weights = None
        if allowed is not None:
            cnt = {}
            for (cz, cy, cx) in allowed:
                cnt[cz] = cnt.get(cz, 0) + 1
            weights = [cnt.get(r, 0) for r in self.zs]
        self.parts = split_rows(self.zs, workers, weights)
        self.rows = self.parts[worker]
        self.row_owner = {r: w for w, part in enumerate(self.parts) for r in part}
        self.allowed = allowed
        self.slot_row = self.rows[0] if self.rows and self.rows[0] != self.zs[0] else None
        self.key = run_key(self.region, crop, step, workers, fingerprint, chunk)
        self.dir = self.out / SP_DIR / self.key
        self.wdir = self.dir / f"w{worker}"
        self.mdir = self.dir / "merge"
        self.ram = ram_gb * 1e9; self.ckpt_sec = ckpt_sec; self.ckpt_crops = ckpt_crops
        self.log = log
        self.cache = OrderedDict(); self.cache_bytes = 0
        self.NY, self.NX = len(self.ys), len(self.xs)
        self.yi = {v: i for i, v in enumerate(self.ys)}; self.xi = {v: i for i, v in enumerate(self.xs)}
        self.ri = {v: i for i, v in enumerate(self.rows)}
        self.stats = {"chunks_written": 0, "boundary_chunks": 0, "spill_writes": 0, "spill_reads": 0, "spill_bytes_max": 0}

    # ------------------------------------------------------------------------------------------------ geometry
    def ordinal(self, cz, cy, cx):
        return (self.ri[cz] * self.NY + self.yi[cy]) * self.NX + self.xi[cx]

    def axis_chunks(self, lo, hi, a, b):
        """Chunk indices on one axis for the voxel range [a, b) clipped to the region [lo, hi)."""
        a, b = max(a, lo), min(b, hi)
        if a >= b:
            return range(0)
        return range(a // self.C, (b - 1) // self.C + 1)

    def chunk_box(self, k):
        z0, y0, x0, z1, y1, x1 = self.region
        lo, hi = (z0, y0, x0), (z1, y1, x1)
        return tuple((max(k[i] * self.C, lo[i]), min((k[i] + 1) * self.C, hi[i])) for i in range(3))

    def chunk_info(self, k):
        """(ordinal of the last of my crops touching chunk k or None, boundary: touched by another worker's rows,
        owners in row order)."""
        (az, bz), (ay, by_), (ax, bx) = self.chunk_box(k)
        rz = self.crop_starts(az, bz, self.crop, self.step, True)
        mine = [r for r in rz if r in self.ri]
        owners = []
        for r in rz:
            w = self.row_owner.get(r)
            if w is not None and w not in owners:
                owners.append(w)
        if not mine:
            return None, len(owners) > 1, owners
        ly = self.crop_starts(ay, by_, self.crop, self.step, True)[-1]
        lx = self.crop_starts(ax, bx, self.crop, self.step, True)[-1]
        return self.ordinal(mine[-1], ly, lx), len(owners) > 1, owners

    # ------------------------------------------------------------------------------------------------ states
    def fpath(self, k, wdir=None):
        return (wdir or self.wdir) / f"c_{k[0]}_{k[1]}_{k[2]}.acc"

    def get(self, k, create=True):
        st = self.cache.get(k)
        if st is not None:
            self.cache.move_to_end(k)
            return st
        f = self.fpath(k)
        if f.is_file():
            st = ChunkState.load(f); self.stats["spill_reads"] += 1
        elif create:
            (az, bz), (ay, by_), (ax, bx) = self.chunk_box(k)
            slots = self.slot_row is not None and az < self.slot_row + self.step and bz > self.slot_row
            st = ChunkState((bz - az, by_ - ay, bx - ax), slots)
        else:
            return None
        self.cache[k] = st; self.cache_bytes += st.nbytes()
        self.evict()
        return st

    def drop(self, k):
        st = self.cache.pop(k, None)
        if st is not None:
            self.cache_bytes -= st.nbytes()

    def evict(self):
        while self.cache_bytes > self.ram and len(self.cache) > 1:
            k, st = self.cache.popitem(last=False)
            self.cache_bytes -= st.nbytes()
            if st.dirty:
                st.save(self.fpath(k)); self.stats["spill_writes"] += 1

    def flush(self):
        for k, st in self.cache.items():
            if st.dirty:
                st.save(self.fpath(k)); self.stats["spill_writes"] += 1

    def scratch_bytes(self):
        try:
            return sum(f.stat().st_size for f in self.wdir.glob("*.acc"))
        except OSError:
            return 0

    # ------------------------------------------------------------------------------------------------ one crop
    def add(self, o, cz, cy, cx, P, Wt):
        """Add crop (cz, cy, cx) (ordinal o) with P = ink * w, Wt = w (crop^3 float32 numpy) into my accumulators."""
        z0, y0, x0, z1, y1, x1 = self.region
        c = self.crop
        for kz in self.axis_chunks(z0, z1, cz, cz + c):
            for ky in self.axis_chunks(y0, y1, cy, cy + c):
                for kx in self.axis_chunks(x0, x1, cx, cx + c):
                    k = (kz, ky, kx)
                    (az, bz), (ay, by_), (ax, bx) = self.chunk_box(k)
                    a = (max(cz, az), max(cy, ay), max(cx, ax)); b = (min(cz + c, bz), min(cy + c, by_), min(cx + c, bx))
                    if any(p >= q for p, q in zip(a, b)):
                        continue
                    if not Wt[a[0] - cz:b[0] - cz, a[1] - cy:b[1] - cy, a[2] - cx:b[2] - cx].any():
                        continue                                          # an all-zero piece adds nothing
                    st = self.get(k)
                    if st.last >= o:
                        continue                                          # already in the accumulator (resume)
                    pieces = [(a, b, None)]
                    if cz == self.slot_row:                               # my first row: its lower half goes to the slots
                        zm = cz + self.step
                        pieces = []
                        if a[0] < zm:
                            ym, xm = cy + self.step, cx + self.step
                            for byi, (ya, yb) in ((1, (a[1], min(b[1], ym))), (0, (max(a[1], ym), b[1]))):
                                for bxi, (xa, xb) in ((1, (a[2], min(b[2], xm))), (0, (max(a[2], xm), b[2]))):
                                    if ya < yb and xa < xb:
                                        pieces.append(((a[0], ya, xa), (min(b[0], zm), yb, xb), 2 * byi + bxi))
                        if b[0] > zm:
                            pieces.append(((max(a[0], zm), a[1], a[2]), b, None))
                    for pa, pb, s in pieces:
                        cs = (slice(pa[0] - cz, pb[0] - cz), slice(pa[1] - cy, pb[1] - cy), slice(pa[2] - cx, pb[2] - cx))
                        ks = (slice(pa[0] - az, pb[0] - az), slice(pa[1] - ay, pb[1] - ay), slice(pa[2] - ax, pb[2] - ax))
                        if s is None:
                            st.acc[ks] += P[cs]; st.wsum[ks] += Wt[cs]
                        else:
                            st.sp[s][ks] += P[cs]; st.sw[s][ks] += Wt[cs]
                    st.last = o; st.dirty = True

    def complete(self, k, boundary, out_ink, out_cov):
        """All my crops touching chunk k are in: write it (mine alone) or keep it for the merge (boundary)."""
        st = self.cache.get(k)
        if st is None:
            f = self.fpath(k)
            if not f.is_file():
                return None                                               # nothing non-zero reached it
            st = ChunkState.load(f)
        if boundary:
            st.save(self.fpath(k)); self.drop(k); self.stats["boundary_chunks"] += 1
            return None
        ink8, cov8 = finalize(st.acc, st.wsum)
        (az, bz), (ay, by_), (ax, bx) = self.chunk_box(k)
        sl = (slice(az, bz), slice(ay, by_), slice(ax, bx))
        out_ink[sl] = ink8; out_cov[sl] = cov8
        self.drop(k); self.stats["chunks_written"] += 1
        return k

    # ------------------------------------------------------------------------------------------------ the sweep
    def run(self, predict, out_ink, out_cov, resume=False):
        """predict(cz, cy, cx) -> None (skipped: near-empty) or (P, Wt) numpy float32 crop^3. Returns a stats dict."""
        t0 = time.time()
        if not resume and self.wdir.exists():
            shutil.rmtree(self.wdir)
        self.wdir.mkdir(parents=True, exist_ok=True); self.mdir.mkdir(parents=True, exist_ok=True)
        (self.dir / "run.json").write_text(json.dumps({"region": self.region, "crop": self.crop, "step": self.step,
                                                       "chunk": self.C, "workers": self.workers,
                                                       "rows": [[p[0], p[-1]] if p else None for p in self.parts]}))
        if resume:
            for lk in self.mdir.glob("L*.lock"):                         # my own stale merge locks (a killed merge)
                try:
                    if json.loads(lk.read_text()).get("worker") == self.worker:
                        lk.unlink()
                except (OSError, ValueError):
                    pass
        done_f = self.wdir / "done.json"
        res = {"worker": self.worker, "workers": self.workers, "rows": len(self.rows), "row_range": [self.rows[0], self.rows[-1]] if self.rows else None,
               "grid_crops": len(self.rows) * self.NY * self.NX, "crops": 0, "skipped_empty": 0, "not_near_points": 0}
        if resume and done_f.is_file():
            res.update(json.loads(done_f.read_text())); res["resumed_done"] = True
            res["merge"] = self.merge(out_ink, out_cov)
            return res
        prog = json.loads((self.wdir / "progress.json").read_text()) if resume and (self.wdir / "progress.json").is_file() else {"ord": -1}
        p0 = int(prog["ord"])
        for kk in ("crops", "skipped_empty", "not_near_points"):
            res[kk] = int(prog.get(kk, 0))
        # completion schedule: ordinal -> chunks whose last crop of mine it is
        z0, y0, x0, z1, y1, x1 = self.region
        comp, bnd = {}, {}
        if self.rows:
            c = self.crop
            kzs = sorted({kz for r in self.rows for kz in self.axis_chunks(z0, z1, r, r + c)})
            kys = sorted({ky for v in self.ys for ky in self.axis_chunks(y0, y1, v, v + c)})
            kxs = sorted({kx for v in self.xs for kx in self.axis_chunks(x0, x1, v, v + c)})
            for kz in kzs:
                for ky in kys:
                    for kx in kxs:
                        o, b, _ = self.chunk_info((kz, ky, kx))
                        if o is not None:
                            comp.setdefault(o, []).append((kz, ky, kx)); bnd[(kz, ky, kx)] = b
        # leftovers of an earlier run: accumulator files of chunks finished (written) before the last checkpoint
        if p0 >= 0:
            for o, ks in comp.items():
                if o <= p0:
                    for k in ks:
                        if not bnd[k]:
                            self.fpath(k).unlink(missing_ok=True)
        pending = []                                                      # (ordinal, file) to delete after a checkpoint
        last_ck, last_ck_t, n_since = p0, time.time(), 0
        q = queue.Queue(maxsize=2); err = []

        def checkpoint(o):
            self.flush()
            self.stats["spill_bytes_max"] = max(self.stats["spill_bytes_max"], self.scratch_bytes())
            tmp = self.wdir / ".progress.tmp"
            tmp.write_text(json.dumps({"ord": int(o), **{kk: res[kk] for kk in ("crops", "skipped_empty", "not_near_points")},
                                       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
            os.replace(tmp, self.wdir / "progress.json")
            keep = []
            for po, f in pending:
                if po <= o:
                    f.unlink(missing_ok=True)
                else:
                    keep.append((po, f))
            pending[:] = keep

        def consumer():
            nonlocal last_ck, last_ck_t, n_since
            try:
                while True:
                    item = q.get()
                    if item is None:
                        return
                    o, cz, cy, cx, kind, PW = item
                    res[kind] += 1
                    if PW is not None:
                        self.add(o, cz, cy, cx, PW[0], PW[1])
                    for k in comp.get(o, ()):
                        w = self.complete(k, bnd[k], out_ink, out_cov)
                        if w is not None:
                            pending.append((o, self.fpath(k)))
                    n_since += 1
                    if (self.ckpt_crops and n_since >= self.ckpt_crops) or time.time() - last_ck_t >= self.ckpt_sec:
                        checkpoint(o); last_ck, last_ck_t, n_since = o, time.time(), 0
            except BaseException as e:                                    # noqa: BLE001
                err.append(e)
                while True:                                               # drain so the producer never blocks
                    try:
                        if q.get(timeout=0.1) is None:
                            return
                    except queue.Empty:
                        pass

        th = threading.Thread(target=consumer, daemon=True); th.start()
        nrow = len(self.rows); o_last = p0
        try:
            for ri, cz in enumerate(self.rows):
                base = ri * self.NY * self.NX
                if base + self.NY * self.NX - 1 <= p0:
                    continue
                trow = time.time(); nr = 0
                for cy in self.ys:
                    for cx in self.xs:
                        o = self.ordinal(cz, cy, cx)
                        if o <= p0:
                            continue
                        if err:
                            raise err[0]
                        if self.allowed is not None and (cz, cy, cx) not in self.allowed:
                            kind, PW = "not_near_points", None
                        else:
                            PW = predict(cz, cy, cx)
                            kind = "skipped_empty" if PW is None else "crops"
                            nr += PW is not None
                        q.put((o, cz, cy, cx, kind, PW)); o_last = o
                self.log(json.dumps({"row": int(cz), "i": ri + 1, "of": nrow, "crops": nr, "row_sec": round(time.time() - trow, 1),
                                     "sec": round(time.time() - t0, 1), "ram_gb": round(self.cache_bytes / 1e9, 2)}))
        finally:
            q.put(None); th.join()
        if err:
            raise err[0]
        checkpoint(o_last)
        res.update({k: v for k, v in self.stats.items()})
        res["sec"] = round(time.time() - t0, 1)
        tmp = self.wdir / ".done.tmp"
        tmp.write_text(json.dumps({kk: res[kk] for kk in res if kk not in ("merge",)}))
        os.replace(tmp, done_f)
        res["merge"] = self.merge(out_ink, out_cov)
        return res

    # ------------------------------------------------------------------------------------------------ merge
    def merge(self, out_ink, out_cov):
        """Merge the boundary chunk layers whose workers are all done (each layer once: an O_EXCL lock file)."""
        if self.workers == 1:
            return {"layers_merged": 0}
        z0, y0, x0, z1, y1, x1 = self.region
        c = self.crop
        layers = sorted({kz for r in self.zs for kz in self.axis_chunks(z0, z1, r, r + c)})
        merged, waiting, chunks = 0, [], 0
        for kz in layers:
            _, b, owners = self.chunk_info((kz, y0 // self.C, x0 // self.C))
            if not b:
                continue
            mk = self.mdir / f"L{kz}.merged"
            if mk.is_file():
                continue
            if not all((self.dir / f"w{w}" / "done.json").is_file() for w in owners):
                waiting.append(kz); continue
            lk = self.mdir / f"L{kz}.lock"
            try:
                fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"worker": self.worker, "pid": os.getpid(), "host": socket.gethostname()}))
            files = []
            for ky in sorted({ky for v in self.ys for ky in self.axis_chunks(y0, y1, v, v + c)}):
                for kx in sorted({kx for v in self.xs for kx in self.axis_chunks(x0, x1, v, v + c)}):
                    k = (kz, ky, kx)
                    sts = []
                    for w in owners:
                        f = self.fpath(k, self.dir / f"w{w}")
                        if f.is_file():
                            sts.append(ChunkState.load(f)); files.append(f)
                    if not sts:
                        continue
                    acc = np.zeros_like(sts[0].acc); wsum = np.zeros_like(sts[0].wsum)
                    for st in sts:                                          # owners in row order: the reference order
                        if st.sp is not None:
                            for s in range(4):
                                acc += st.sp[s]; wsum += st.sw[s]
                        acc += st.acc; wsum += st.wsum
                    ink8, cov8 = finalize(acc, wsum)
                    (az, bz), (ay, by_), (ax, bx) = self.chunk_box(k)
                    sl = (slice(az, bz), slice(ay, by_), slice(ax, bx))
                    out_ink[sl] = ink8; out_cov[sl] = cov8
                    chunks += 1
            tmp = self.mdir / f".L{kz}.tmp"
            tmp.write_text(json.dumps({"layer": kz, "owners": owners, "by": self.worker,
                                       "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
            os.replace(tmp, mk)
            for f in files:
                f.unlink(missing_ok=True)
            lk.unlink(missing_ok=True)
            merged += 1
        return {"layers_merged": merged, "chunks_merged": chunks, "layers_waiting": waiting}
