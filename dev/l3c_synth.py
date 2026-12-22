"""Smoke: synthetic band of concentric cylinder sheets, crop near the axis so sheets curve strongly inside the crop.
Reports band-voxel coverage by sheets for base split vs multi_up vs residual."""
import sys, time
from pathlib import Path
import torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.incrop import gb
from ink3d.sheets_multi import build, covered_mask
g = gb(); S = g.SIDE; dev = g.dev
for cy, cx, gap in [(128, -60, 14), (128, 60, 10), (300, 128, 12)]:
    zz, yy, xx = torch.meshgrid(*[torch.arange(S, device=dev).float()] * 3, indexing="ij")
    r = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ph = (r % gap); d = torch.minimum(ph, gap - ph)
    band = torch.exp(-(d ** 2) / 2.0) * (r > 20)
    nrm = torch.stack([torch.zeros_like(r), (cy - yy) / r.clamp(min=1e-3), (cx - xx) / r.clamp(min=1e-3)])
    base = g.split_sheets(band, nrm)
    tot = (band > 0.5)
    for name, spec in [("base", {}), ("multi", {"multi": True}), ("res", {"residual": True}), ("multi_res", {"multi": True, "residual": True})]:
        t = time.time(); sh = build(spec, band, nrm, base) if spec else base
        cov = covered_mask(sh, 1) & tot if sh is not None else torch.zeros_like(tot)
        print(f"axis ({cy},{cx}) gap {gap} {name:10s} sheets {0 if sh is None else len(sh[0]):3d} band-cov {cov.sum().item() / tot.sum().item():.3f} {time.time() - t:.1f}s", flush=True)
