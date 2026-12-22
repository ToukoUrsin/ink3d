import time, sys, torch, numpy as np
sys.path.insert(0, '/home/ubuntu/code')
from ink3d.incrop import IncropBridge
from ink3d.volume import Volume
v = Volume("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", 0)
br = IncropBridge('/home/ubuntu/weights', ['readerv3', 'argusv3'], 'cuda')
for o in [(13900, 2450, 2600), (14000, 2600, 3000)]:
    t = time.time(); raw = v.read(*o, 256, 256, 256); tr = time.time() - t
    ct = torch.from_numpy(raw.astype(np.float32)).cuda()
    torch.cuda.synchronize(); t = time.time()
    sh = br.surface(ct, torch.tensor([3673.0 - o[1], 3134.0 - o[2]], device='cuda')); torch.cuda.synchronize(); ts = time.time() - t
    res = {'read': round(tr, 1), 'surface': round(ts, 1), 'sheets': len(sh[0]), 'px': int(sh[2].sum())}
    for name, rd, sy, shf in [('rv3', ['readerv3'], (0,), (0,)), ('ens2', ['readerv3', 'argusv3'], (0,), (0,)), ('ens_tta8', ['readerv3', 'argusv3'], tuple(range(8)), (0,)), ('ens_tta8x3', ['readerv3', 'argusv3'], tuple(range(8)), (-2, 0, 2))]:
        torch.cuda.synchronize(); t = time.time(); pr = br.read(ct, sh, rd, sy, shf); ink, w = br.splat(pr, sh); torch.cuda.synchronize(); res[name] = round(time.time() - t, 1)
    print(res, flush=True)
