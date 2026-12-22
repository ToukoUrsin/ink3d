import sys, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from ink3d import tifxyz
from ink3d.volume import Volume
import bench0841 as b
vol = Volume(b.VOL9_URL, 0); D, H, W = vol.shape
for d in sorted(glob.glob(sys.argv[1] + "/*/m9")):
    xyz, s, _ = tifxyz.read(d)
    n = tifxyz.normals_xyz(xyz)
    ok = np.isfinite(n).all(-1)
    rad = np.zeros_like(xyz); rad[..., 0] = W / 2 - xyz[..., 0]; rad[..., 1] = H / 2 - xyz[..., 1]
    rad /= np.linalg.norm(rad, axis=-1, keepdims=True)
    c = (n * rad).sum(-1)[ok]
    print(d.split("/")[-2][:30], "N.dot(to-centre): mean", round(float(c.mean()), 3), "frac>0", round(float((c > 0).mean()), 3), "n", int(ok.sum()))
