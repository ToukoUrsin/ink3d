"""incrop._splat with the default depths must equal Grudgeboy splat exactly."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.incrop import gb, _splat
g = gb(); dev = g.dev
torch.manual_seed(0)
K, P = 3, g.PATCH
pts = torch.rand(K, P, P, 3, device=dev) * 255
nrm = torch.nn.functional.normalize(torch.randn(K, P, P, 3, device=dev), dim=-1)
msk = torch.rand(K, P, P, device=dev) > 0.5
pr = torch.rand(K, P, P, device=dev)
a = g.splat(pr, pts, nrm, msk); b = _splat(pr, pts, nrm, msk, g.SLAB)
print("max diff value", (a[0] - b[0]).abs().max().item(), "weight", (a[1] - b[1]).abs().max().item())
assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])
print("SPLAT_OK")
