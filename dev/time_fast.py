"""Per-crop timing of bridge stages and fast variants on real 0841 crops (+ agreement with the w27/slow output)."""
import time, sys, json, torch, numpy as np
sys.path.insert(0, '/home/ubuntu/code')
import ink3d.incrop as IC
from ink3d.incrop import IncropBridge
from ink3d.volume import Volume
v = Volume("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr", 0)
br = IncropBridge('/home/ubuntu/weights', ['readerv3', 'argusv3'], 'cuda')
sync = torch.cuda.synchronize
origins = [(13900, 2450, 2600), (14000, 2600, 3000), (13700, 2300, 2400), (14100, 2700, 3200)]
res = []
for o in origins:
    ct = torch.from_numpy(v.read(*o, 256, 256, 256).astype(np.float32)).cuda()
    umb = torch.tensor([3673.0 - o[1], 3134.0 - o[2]], device='cuda')
    r = {}
    base = None
    for mode in ['w27', 'w27b', 'w8', 'full']:
        try:
            sync(); t = time.time(); sh = br.surface(ct, umb, 0.0, mode); sync(); r['surf_' + mode] = round(time.time() - t, 2)
        except RuntimeError as e:
            r['surf_' + mode] = 'ERR ' + str(e)[:60]; torch.cuda.empty_cache(); continue
        if mode == 'w27':
            base = (br.last_band.clone(), sh)
        else:
            b0 = base[0]; m = b0 > 0.3
            r['band_corr_' + mode] = round(float(torch.corrcoef(torch.stack([b0[m], br.last_band[m]]))[0, 1]), 3)
    sh = base[1]
    r['sheets'] = len(sh[0])
    for name, fn in [('read_slow_argus', lambda: br.read(ct, sh, ['argusv3'])),
                     ('read_fast_argus_cpu', lambda: br.read_fast(ct, sh, 'argusv3')),
                     ('read_fast_argus_torch', lambda: (setattr(IC, 'NORM_MODE', 'torch'), br.read_fast(ct, sh, 'argusv3'))[1]),
                     ('read_fast_argus_tta2_torch', lambda: br.read_fast(ct, sh, 'argusv3', (0, 4))),
                     ('read_fast_argus_tta8_torch', lambda: br.read_fast(ct, sh, 'argusv3', tuple(range(8))))]:
        sync(); t = time.time(); pr = fn(); sync(); r[name] = round(time.time() - t, 2)
        if name == 'read_slow_argus': ref = pr
        else: r['diff_' + name] = round(float((pr - ref).abs()[sh[2]].max()), 4)
    IC.NORM_MODE = 'cpu'
    sync(); t = time.time(); ink, w = br.splat(ref, sh); sync(); r['splat'] = round(time.time() - t, 2)
    print(json.dumps(r), flush=True); res.append(r)
