"""Bridge v2: crop-local surface from atlas-mini-h-allowed (+ optional m7 union) and Grudgeboy-style single-up height-field
sheets (MIT, github.com/Grudgeboy/incrop-3d-ink @bbb3794, vendored in third_party/incrop-3d-ink; INCROP_DIR overrides), read by an allowed 2.5D
reader (the entry, infer.py --mode entry: reader-v3, reader context, dihedral TTA x8; --mode alt_argus uses argus-v3 instead, other alternatives drop the TTA or use reader ensembles), ink
splatted on a thin recto slab (entry: -4..+3 voxels along the recto normal).

Only the 256^3 crop and an optional umbilicus (y, x) are used.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_GB = None


def gb():
    """The incrop_3d_ink module (functions reused as a library)."""
    global _GB
    if _GB is None:
        d = Path(os.environ.get("INCROP_DIR", Path(__file__).resolve().parents[1] / "third_party" / "incrop-3d-ink"))
        spec = importlib.util.spec_from_file_location("incrop_3d_ink", d / "incrop_3d_ink.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["incrop_3d_ink"] = mod
        spec.loader.exec_module(mod)
        mod.breathe = lambda: None          # WSL watchdog workaround, not needed on Linux servers
        _GB = mod
    return _GB


def _sym(x, k):
    """k in 0..7: dihedral symmetry on the last two dims."""
    if k >= 4:
        x = x.flip(-1)
    return torch.rot90(x, k % 4, dims=(-2, -1))


def _unsym(x, k):
    x = torch.rot90(x, -(k % 4), dims=(-2, -1))
    if k >= 4:
        x = x.flip(-1)
    return x


class IncropBridge:
    def __init__(self, weights_dir: str, readers=("readerv3",), device="cuda", m7=None):
        g = gb()
        w = Path(weights_dir)
        self.dev = torch.device(device)
        self.surface_model = g.load_surface_model(w / "atlas-mini-h.safetensors", w / "dinovol_teacher_backbone.pt")
        self.readers = {}
        from .teachers import weights_present
        missing = [r for r in readers if not weights_present(r, w)]
        if missing and os.environ.get("HF_HUB_OFFLINE") == "1":      # in the image: no download possible, say why
            raise SystemExit(f"reader weights {', '.join(missing)} are not in {w} (nor its Hugging Face cache). argus-v3 is "
                             "only in an image built with --build-arg WITH_ARGUS=1 (the alt_argus* modes); the entry "
                             "(--mode entry, the default) needs only reader-v3.")
        for name in readers:
            self.readers[name] = g.load_reader(_reader_path(name, w))
        self.m7 = m7

    @torch.inference_mode()
    def predict_surface(self, ct: torch.Tensor, to_c: torch.Tensor, mode: str = "w27"):
        """Recto band + inward normal. w27 = Grudgeboy (27 overlapping 128^3 windows, one at a time);
        w27b = same windows batched; w8 = 2x2x2 windows of 160^3 at stride 96, batched; full = one 256^3 pass."""
        g = gb()
        if mode == "w27":
            return g.predict_surface(self.surface_model, ct, to_c)
        S = g.SIDE
        raw = ct.clamp(0, 255).to(torch.uint8)
        if mode == "full":
            wins, size = [(0, 0, 0)], S
        elif mode == "w8":
            size = 160; wins = list(__import__("itertools").product((0, S - size), repeat=3))
        else:
            size = 128; wins = [tuple(64 * a for a in c) for c in np.ndindex(3, 3, 3)]
        ramp = torch.from_numpy(np.maximum(np.hanning(size), 0.05).astype(np.float32)).to(self.dev)
        wgt = ramp[:, None, None] * ramp[None, :, None] * ramp[None, None] if len(wins) > 1 else torch.ones(size, size, size, device=self.dev)
        band_sum = torch.zeros(S, S, S, device=self.dev); w_sum = torch.zeros_like(band_sum)
        n_sum = torch.zeros(3, S, S, S, device=self.dev)
        bs = int(__import__("os").environ.get("INCROP_SURF_BS", 0)) or (3 if size == 128 else (4 if size == 160 else 1))   # bs 9 at 128^3 hits a Triton grid limit on L40S (14.12, time_fast)
        for i in range(0, len(wins), bs):
            chunk = wins[i:i + bs]
            x = torch.stack([raw[z:z + size, y:y + size, xx:xx + size] for z, y, xx in chunk])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                band, normal = self.surface_model(x)
            band = band[:, 0].float().sigmoid(); normal = normal.float().flip(1)   # xyz -> zyx
            for j, (z, y, xx) in enumerate(chunk):
                sl = (slice(z, z + size), slice(y, y + size), slice(xx, xx + size))
                nj = normal[j]
                inward = (nj * to_c[(slice(None), *sl)]).sum(0)
                nj = nj * torch.where(inward < 0, -1.0, 1.0)
                band_sum[sl] += band[j] * wgt; n_sum[(slice(None), *sl)] += nj * band[j] * wgt; w_sum[sl] += wgt
        return band_sum / w_sum, F.normalize(n_sum, dim=0)

    @torch.inference_mode()
    def surface(self, ct: torch.Tensor, umb_yx, m7_union: float = 0.0, mode: str = "w27"):
        """Returns (points, normals, masks) per sheet, or None. umb_yx: crop-local (y, x) of the scroll centre."""
        g = gb()
        S = g.SIDE
        axis = torch.arange(S, device=self.dev).float()
        to_c = torch.zeros(3, S, S, S, device=self.dev)
        to_c[1] = (float(umb_yx[0]) - axis)[None, :, None]
        to_c[2] = (float(umb_yx[1]) - axis)[None, None, :]
        band, normal = self.predict_surface(ct, to_c, mode)
        self.last_band = band
        if m7_union and self.m7 is not None:
            # where atlas sees nothing but m7 sees a sheet, add m7's band; normals from the m7 structure tensor
            from .geom import structure_normals
            p7 = self.m7(ct).float()
            add = (p7 > 0.5) & (band < g.BAND)
            idx = torch.nonzero(add)
            if idx.shape[0]:
                n7 = structure_normals(p7, idx, 1.5, 3.0)
                rad = torch.stack([torch.zeros(len(idx), device=self.dev), umb_yx[0] - idx[:, 1].float(), umb_yx[1] - idx[:, 2].float()], 1)
                n7 = n7 * torch.where((n7 * rad).sum(1) < 0, -1.0, 1.0)[:, None]
                band = band.clone(); normal = normal.clone()
                band[add] = torch.maximum(band[add], m7_union * p7[add])
                normal[:, idx[:, 0], idx[:, 1], idx[:, 2]] = n7.T
        self.last_normal = normal
        return g.split_sheets(band, normal)

    @torch.inference_mode()
    def resplit(self, band, normal, link=None, sigma=2.0, refine=0.0):
        """Sheets from a cached band/normal with other geometry settings (sheets_p); refine>0 = snap reach (voxels)."""
        from .sheets_p import refine_sheets, split_sheets_p
        sh = split_sheets_p(band, normal, link_tol=link, sigma=sigma)
        if sh is not None and refine:
            sh = refine_sheets(band, sh, reach=refine)
        return sh

    @torch.inference_mode()
    def read(self, ct, sheets, readers=None, syms=(0,), shifts=(0,), combine="mean", norm=""):
        """Ink probability per sheet pixel: mean over readers x symmetries x layer shifts."""
        from vesuvius.ink_detection.inference.infer import logits_to_probabilities, normalize_flat_patch
        g = gb()
        points, normals, mask = sheets
        P = g.PATCH
        count, H, W = mask.shape
        out = torch.zeros(count, H, W, device=self.dev); wsum = torch.zeros_like(out)
        hann = torch.hann_window(P + 2, periodic=False, device=self.dev)[1:-1]
        window = torch.outer(hann, hann).clamp(min=1e-3)
        names = list(readers or ["readerv3"])
        for k in range(count):
            stacks = {s: torch.stack([g.sample(ct, points[k] + float(l + s) * normals[k]) for l in g.LAYERS]).round() * mask[k] for s in shifts}
            for a in g.patch_starts(H):
                for b in g.patch_starts(W):
                    y0, x0, y1, x1 = max(a, 0), max(b, 0), min(a + P, H), min(b + P, W)
                    if not mask[k, y0:y1, x0:x1].any():
                        continue
                    inner = np.s_[y0 - a: y1 - a, x0 - b: x1 - b]
                    acc = torch.zeros(P, P, device=self.dev); n = 0
                    for name in names:
                        r = self.readers[name]
                        batch = []
                        for s in shifts:
                            patch = torch.zeros(len(g.LAYERS), P, P, device=self.dev)
                            patch[(slice(None), *inner)] = stacks[s][:, y0:y1, x0:x1]
                            x = normalize_flat_patch(patch.permute(1, 2, 0).cpu().numpy(), r.preprocessing)
                            x = torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1).to(self.dev)
                            batch += [_sym(x, q) for q in syms]
                        xb = torch.stack(batch)[:, None]
                        with torch.autocast("cuda", dtype=r.amp_dtype or torch.float16):
                            lo = r.model(xb)
                        pr = logits_to_probabilities(lo, image_hw=(P, P))[:, 0].float()
                        i = 0
                        for s in shifts:
                            for q in syms:
                                pq = _unsym(pr[i], q); i += 1
                                acc += torch.logit(pq.clamp(1e-4, 1 - 1e-4)) if combine == "logit" else pq
                                n += 1
                    prob = acc / n
                    if combine == "logit":
                        prob = torch.sigmoid(prob)
                    out[k, y0:y1, x0:x1] += (prob * window)[inner]
                    wsum[k, y0:y1, x0:x1] += window[inner]
        prob = out / wsum.clamp(min=1e-9)
        if norm == "sheet":
            # per-sheet robust standardisation of logits (sheet-level calibration; no labels involved)
            for k in range(count):
                m = mask[k]
                if int(m.sum()) < 100:
                    continue
                lg = torch.logit(prob[k].clamp(1e-4, 1 - 1e-4))
                v = lg[m]
                med = v.median(); mad = (v - med).abs().median().clamp(min=0.05) * 1.4826
                prob[k] = torch.sigmoid((lg - med) / mad - 1.5)
        return prob

    @torch.inference_mode()
    def read_fast(self, ct, sheets, reader="argusv3", syms=(0,), batch=16, ctx=0):
        """All sheets' 384^2 patches in batches (one forward per batch), fp16/bf16, optional dihedral TTA.
        ctx: reader input sees CT on the sheet mask dilated by ctx pixels (-1: the whole extrapolated height field), so a
        small sheet is not read as an island in zeros; output is still kept only on the sheet mask (splat)."""
        from vesuvius.ink_detection.inference.infer import logits_to_probabilities
        g = gb()
        points, normals, mask = sheets
        P = g.PATCH
        count, H, W = mask.shape
        r = self.readers[reader]
        pre = r.preprocessing
        L = torch.as_tensor(g.LAYERS, device=self.dev, dtype=torch.float32)
        out = torch.zeros(count, H, W, device=self.dev)
        assert H == P and W == P, "fast path assumes one 384^2 patch per sheet"
        for i in range(0, count, max(1, batch // len(syms))):
            k = slice(i, min(count, i + max(1, batch // len(syms))))
            pts = points[k][:, None] + L[None, :, None, None, None] * normals[k][:, None]     # (b,L,H,W,3)
            m_in = mask[k]
            if ctx:
                m_in = torch.ones_like(m_in) if ctx < 0 else F.max_pool2d(m_in[:, None].float(), 2 * ctx + 1, 1, ctx)[:, 0] > 0
            st = g.sample(ct, pts).round() * m_in[:, None]                                     # (b,L,H,W)
            x = _norm_torch(st, m_in, pre)
            xb = torch.cat([_sym(x, q) for q in syms])[:, None]
            with torch.autocast("cuda", dtype=r.amp_dtype or torch.float16):
                lo = r.model(xb)
            pr = logits_to_probabilities(lo, image_hw=(P, P))[:, 0].float()
            nb = x.shape[0]
            out[k] = sum(_unsym(pr[j * nb:(j + 1) * nb], q) for j, q in enumerate(syms)) / len(syms)
        return out

    def splat(self, prob, sheets, slab=None, gate=None, ct=None, gate_tol=1.0):
        """slab: (lo, hi) voxels along the recto normal (default Grudgeboy -1..2); -3..3 gives +0.014 on #2877.
        gate: keep only slab depths that stay inside this sheet's papyrus: walking out from depth 0, stop at the
        first sample whose CT falls below gate x (median CT on the sheet), plus gate_tol voxels. Stops ink bleeding across
        the air gap onto the neighbouring wrap when the slab is wide."""
        if gate:
            lo, hi = slab if slab is not None else (-1, 2)
            value, weight = _splat_gated(prob, *sheets, ct, float(lo), float(hi), float(gate), float(gate_tol))
        elif slab is None:
            value, weight = gb().splat(prob, *sheets)
        else:
            value, weight = _splat(prob, *sheets, np.arange(float(slab[0]), float(slab[1]) + 0.01, 0.5))
        ink = torch.where(weight > 0, value / weight.clamp(min=1e-9), torch.zeros_like(value))
        return ink, weight


def _splat(prob, points, normals, mask, depths):
    """Grudgeboy splat (MIT) with the slab depths as an argument: trilinear write of each sheet pixel's ink at every depth."""
    S = gb().SIDE
    dev = prob.device
    value = torch.zeros(S ** 3, device=dev)
    weight = torch.zeros_like(value)
    p, n, v = points[mask], normals[mask], prob[mask]
    stride = torch.tensor([S * S, S, 1], device=dev)
    for depth in depths:
        q = p + float(depth) * n
        low = q.floor()
        frac = q - low
        for corner in np.ndindex(2, 2, 2):
            corner = torch.tensor(corner, device=dev)
            i = (low + corner).long()
            w = torch.where(corner == 1, frac, 1 - frac).prod(-1)
            inside = ((i >= 0) & (i < S)).all(-1)
            j = (i[inside] * stride).sum(-1)
            value.index_add_(0, j, w[inside] * v[inside])
            weight.index_add_(0, j, w[inside])
    return value.view(S, S, S), weight.view(S, S, S)


def _splat_gated(prob, points, normals, mask, ct, lo, hi, gate, tol, step=0.5):
    """_splat restricted per pixel to the run of depths around 0 where CT stays >= gate * median sheet CT (+tol voxels)."""
    g = gb()
    p, n, v = points[mask], normals[mask], prob[mask]
    if p.shape[0] == 0:
        S = g.SIDE
        return torch.zeros(S, S, S, device=prob.device), torch.zeros(S, S, S, device=prob.device)
    depths = torch.arange(lo, hi + 1e-6, step, device=p.device)
    q = p[None] + depths[:, None, None] * n[None]                              # (D,N,3)
    cv = g.sample(ct, q.reshape(-1, 3)).reshape(len(depths), -1)               # CT along the normal
    thr = gate * cv[(depths == 0).nonzero()[0, 0]].median()
    inside = cv >= thr
    i0 = int((depths == 0).nonzero()[0, 0]); ntol = int(round(tol / step))
    keep = torch.zeros_like(inside)
    keep[i0] = True
    for direction in (1, -1):                                                  # walk outwards from depth 0
        alive = torch.ones_like(inside[0]); grace = torch.full_like(inside[0], ntol, dtype=torch.int32)
        idx = range(i0 + 1, len(depths)) if direction == 1 else range(i0 - 1, -1, -1)
        for i in idx:
            grace = torch.where(inside[i], grace, grace - 1)
            alive = alive & (grace >= 0)
            keep[i] = alive
    return _splat_masked(p, n, v, depths, keep, g.SIDE)


def _splat_masked(p, n, v, depths, keep, S):
    dev = p.device
    value = torch.zeros(S ** 3, device=dev); weight = torch.zeros_like(value)
    stride = torch.tensor([S * S, S, 1], device=dev)
    for di, depth in enumerate(depths):
        k = keep[di]
        if not k.any():
            continue
        q = p[k] + float(depth) * n[k]; vv = v[k]
        low = q.floor(); frac = q - low
        for corner in np.ndindex(2, 2, 2):
            corner = torch.tensor(corner, device=dev)
            i = (low + corner).long()
            w = torch.where(corner == 1, frac, 1 - frac).prod(-1)
            ins = ((i >= 0) & (i < S)).all(-1)
            j = (i[ins] * stride).sum(-1)
            value.index_add_(0, j, w[ins] * vv[ins]); weight.index_add_(0, j, w[ins])
    return value.view(S, S, S), weight.view(S, S, S)


NORM_MODE = "cpu"   # cpu = villa normalize_flat_patch per patch (exact); torch = GPU re-implementation (checked by dev/check_norm.py)


def _norm_torch(st, mask, pre):
    """(b,L,H,W) raw stacks -> reader input, normalised per patch like villa's flat contract."""
    if pre == "divide_255":
        return st / 255.0
    if NORM_MODE == "cpu":
        from vesuvius.ink_detection.inference.infer import normalize_flat_patch
        outs = [torch.from_numpy(np.ascontiguousarray(normalize_flat_patch(s.cpu().numpy().astype(np.float32), pre))) for s in st]
        return torch.stack(outs).to(st.device)
    b = st.shape[0]
    flat = st.reshape(b, -1).float()
    lo = torch.quantile(flat[:, ::7], 0.01, dim=1, keepdim=True); hi = torch.quantile(flat[:, ::7], 0.99, dim=1, keepdim=True)
    x = torch.minimum(torch.maximum(flat, lo), hi)
    med = x[:, ::7].median(1, keepdim=True).values
    mad = (x[:, ::7] - med).abs().median(1, keepdim=True).values.clamp(min=1e-3)
    return ((x - med) / (1.4826 * mad)).reshape(st.shape)


def _reader_path(name, w: Path):
    """Reader checkpoint: reader-v3 from the weights dir (incrop-3d-ink fetch_weights.py), else the pinned HF revision
    (ink3d.teachers.REVISIONS) from the cache; sha256-checked where ink3d.teachers.SHA256 lists the file."""
    from .teachers import HF, hf_file, verify_sha256
    local = {"readerv3": w / "reader-v3.pth"}
    if name in local and local[name].exists():
        return verify_sha256(local[name])
    repo, fn = HF[name]
    return hf_file(repo, fn, os.environ.get("INK3D_CACHE", str(w)))
