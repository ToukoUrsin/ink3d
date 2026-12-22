"""per-crop cost of the residual pass + slab vs the current entry, on 4 real 0841 crops (run alone on the GPU)."""
import time, sys, json, torch, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ink3d.incrop import IncropBridge
from ink3d.sheets_multi import build
from ink3d.volume import Volume
v = Volume("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", 0)
br = IncropBridge(str(Path.home() / 'weights'), ['argusv3'], 'cuda')
sync = torch.cuda.synchronize
origins = [(13900, 2450, 2600), (14000, 2600, 3000), (13700, 2300, 2400), (14100, 2700, 3200)]
T = lambda: (sync(), time.time())[1]
for o in origins:
    ct = torch.from_numpy(v.read(*o, 256, 256, 256).astype(np.float32)).cuda()
    umb = torch.tensor([3673.0 - o[1], 3134.0 - o[2]], device='cuda')
    r = {"origin": o}
    t = T(); sh = br.surface(ct, umb, 0.0, 'w27b'); r['surface'] = round(T() - t, 2); r['sheets'] = len(sh[0])
    t = T(); sh2 = build({"residual": 1}, br.last_band, br.last_normal, sh); r['residual'] = round(T() - t, 2); r['sheets_res'] = len(sh2[0])
    for name, s, syms in [('read1', sh, (0,)), ('read8', sh, tuple(range(8))), ('read1_res', sh2, (0,)), ('read8_res', sh2, tuple(range(8)))]:
        t = T(); pr = br.read_fast(ct, s, 'argusv3', syms, ctx=-1); r[name] = round(T() - t, 2)
    t = T(); br.splat(pr, sh2); r['splat'] = round(T() - t, 2)
    t = T(); br.splat(pr, sh2, (-4, 3)); r['splat_s43'] = round(T() - t, 2)
    print(json.dumps(r), flush=True)
