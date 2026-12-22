"""Adapters for allowed pretrained models (GPU box; need the villa 'vesuvius' package and nnunetv2 installed).

Readers (2.5D, MIT, explicitly allowed or provenance-checked): reader-v3, reader-v4, argus-v3, ink_9um.
Surface: m7 nnU-Net (explicitly allowed). Optional: atlas-mini-h (trained on the allowed ATLAS-15k part).

Layer convention. S3/atlas renders use --flip-normals: layer index grows TOWARDS the scroll centre (recto air side),
mesh at the centre layer; readers take the central 17 layers 'forward'. Our canonical surface volume has layer k at
depth (k - center) INTO the papyrus, i.e. the opposite order, so ReaderTeacher flips by default (direction='forward'
means 'as the readers were trained'). Verify once on PHerc0841 (#2877): the wrong order gives AUC ~0.5.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HF = {
    "readerv3": ("domenicor046/reader-v3", "reader-v3.pth"),
    "readerv4": ("domenicor046/reader-v4", "reader-v4.pth"),
    "argusv3": ("ruiconte/argus-v3", "argus-v3.pth"),
    "ink9um42": ("scrollprize/ink_9um", "hybrid_3d2d-seed42/step-075000.pth"),
    "m7": ("scrollprize/surface_m7_nnunet", None),
}

# Every Hugging Face weight is loaded at a pinned commit, never at 'main' (which can move). The Docker image fetches the
# entry's weights at build time and sets HF_HUB_OFFLINE=1, so inference reads them from the local cache by commit hash.
# argus-v3 and reader-v3 are the revisions the entry was developed and benchmarked with (reader-v3: the commit
# incrop-3d-ink's fetch_weights.py downloads); the others (not used by the entry) are their 'main' commit as of
# 19.12.2026, all last modified before development started.
REVISIONS = {
    "domenicor046/reader-v3": "aee1d64bced4eb35546348f3d276b9e2a0b99c46",
    "domenicor046/reader-v4": "56c942feb458384fc0c7848934f67f3c6d393aaf",
    "ruiconte/argus-v3": "dc8eaad65adda3722a8c57d93fb5cb98811e845b",
    "scrollprize/ink_9um": "7109667e2607db1b90c37c8b09cb876ea7fe7bb1",
    "scrollprize/surface_m7_nnunet": "cd83ccf7e1d58b70bd9074a9a7e158cd2c894f20",
}
# sha256 of single weight files, checked when they are loaded (docs/weights_sha256.txt, Dockerfile ARGUS_SHA256)
SHA256 = {
    "argus-v3.pth": "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
    "reader-v3.pth": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
}
_VERIFIED: set = set()


def verify_sha256(path: Path, name: str | None = None) -> Path:
    """Check a weight file against SHA256 (once per process); raise if it differs. Files without a listed hash pass."""
    path = Path(path)
    want = SHA256.get(name or path.name)
    key = str(path.resolve())
    if want is None or key in _VERIFIED:
        return path
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    if h.hexdigest() != want:
        raise SystemExit(f"{path}: sha256 {h.hexdigest()} differs from the pinned {want}")
    _VERIFIED.add(key)
    return path


def hf_file(repo: str, filename: str | None, cache: str) -> Path:
    """A weight file (or, with filename None, a repo snapshot) at the pinned revision (REVISIONS), from the cache when
    present (with HF_HUB_OFFLINE=1, as in the Docker image, only from the cache)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    if repo not in REVISIONS:
        raise SystemExit(f"no pinned revision for {repo}: add it to ink3d.teachers.REVISIONS")
    rev = REVISIONS[repo]
    if filename:
        return verify_sha256(Path(hf_hub_download(repo, filename, revision=rev, cache_dir=cache)), Path(filename).name)
    return Path(snapshot_download(repo, revision=rev, cache_dir=cache))


class ReaderTeacher:
    """A villa flat ink checkpoint (reader-v3/v4, argus-v3, ink_9um) as a chart teacher."""

    def __init__(self, ckpt_path: str | Path, device, direction: str = "forward", amp: bool = True, layers: int | None = None,
                 tta: bool = False):
        from vesuvius.ink_detection.inference.infer import configure_single_model, normalize_flat_patch
        cm = configure_single_model(Path(ckpt_path), amp_dtype="bf16")
        self.model = cm.model.to(device).eval()
        self.pre = cm.preprocessing
        self._norm = normalize_flat_patch
        self.layers = int(layers or cm.input_depth); self.tile = int(cm.patch_size)
        self.center = self.layers // 2
        self.direction, self.device, self.amp, self.tta = direction, torch.device(device), amp, tta

    @torch.no_grad()
    def __call__(self, sv: torch.Tensor) -> torch.Tensor:
        L, Hc, Wc = sv.shape
        x = sv.flip(0) if self.direction == "forward" else sv   # canonical (into papyrus) -> towards centre
        x = self._norm(x.clamp(0, 255).cpu().numpy().astype(np.float32), self.pre)
        x = torch.from_numpy(np.ascontiguousarray(x)).to(self.device)
        T = max(self.tile, ((max(Hc, Wc) + 31) // 32) * 32)
        x = F.pad(x, (0, T - Wc, 0, T - Hc))[None, None]    # (1,1,L,T,T)
        flips = [(), (3,), (4,), (3, 4)] if self.tta else [()]
        acc = 0
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp and self.device.type == "cuda"):
            for f in flips:
                xi = x.flip(f) if f else x
                lo = self.model(xi).float()                 # (1,1,h,w) logits
                if lo.shape[-2:] != xi.shape[-2:]:
                    lo = F.interpolate(lo, size=xi.shape[-2:], mode="bilinear", align_corners=False)
                p = torch.sigmoid(lo)
                acc = acc + (p.flip([d - 1 for d in f]) if f else p)
        out = (acc / len(flips))[0, 0]
        return out[:Hc, :Wc]


class M7Surface:
    """m7 nnU-Net surface prediction on one crop (nnunetv2 sliding window inside the crop only)."""

    def __init__(self, model_dir: str | Path, device, fold=0, checkpoint="checkpoint_best.pth", step=0.5):
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
        self.p = nnUNetPredictor(tile_step_size=step, use_gaussian=True, use_mirroring=False, perform_everything_on_device=True,
                                 device=torch.device(device), verbose=False, allow_tqdm=False)
        model_dir = Path(model_dir)
        self.p.initialize_from_trained_model_folder(str(model_dir), use_folds=(fold,), checkpoint_name=checkpoint)

    @torch.no_grad()
    def __call__(self, ct: torch.Tensor) -> torch.Tensor:
        img = ct.clamp(0, 255).cpu().numpy().astype(np.float32)[None]
        _, prob = self.p.predict_single_npy_array(img, {"spacing": [1.0, 1.0, 1.0]}, None, None, True)
        return torch.from_numpy(prob[1]).to(ct.device).float()


def find_nnunet_dir(root: Path) -> Path:
    for p in root.rglob("plans.json"):
        return p.parent
    raise FileNotFoundError(f"no nnU-Net plans.json under {root}")


def weights_present(name: str, weights_dir) -> bool:
    """True when the weight file of reader name (HF key) is on disk without any download: reader-v3 as fetched by
    incrop-3d-ink's fetch_weights.py (WEIGHTS/reader-v3.pth), or the file at its pinned revision in the Hugging Face cache
    (INK3D_CACHE, else weights_dir). The default image has reader-v3 only; argus-v3 is fetched only with the image build
    arg WITH_ARGUS=1. Does not check the sha256 (loading does)."""
    w = Path(weights_dir)
    if name == "readerv3" and (w / "reader-v3.pth").exists():
        return True
    if name not in HF or HF[name][1] is None:
        return False
    repo, fn = HF[name]
    cache = Path(os.environ.get("INK3D_CACHE", str(w)))
    rev = REVISIONS.get(repo)
    return bool(rev) and (cache / f"models--{repo.replace('/', '--')}" / "snapshots" / rev / fn).exists()


if __name__ == "__main__":       # python -m ink3d.teachers has READER [WEIGHTS_DIR]: exit 0 when its weights are present
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "has":
        ok = weights_present(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.environ.get("WEIGHTS", "/root/weights"))
        print(f"{sys.argv[2]}: {'present' if ok else 'absent'}")
        sys.exit(0 if ok else 1)
    sys.exit("usage: python -m ink3d.teachers has READER [WEIGHTS_DIR]")
