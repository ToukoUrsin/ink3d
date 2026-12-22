import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import bench0841 as b
for seg in b.SEGMENTS:
    P = b.segment_points(seg, Path.home() / "runs/cache0841"); Z = P["zyx"]
    for crop, margin in ((256, 48), (256, 24)):
        inner = crop - 2 * margin
        lo = np.floor(Z.min(0)) - margin
        st = [np.arange(lo[i], Z[:, i].max() + 1, inner).astype(int) for i in range(3)]
        n = 0
        for z0 in st[0]:
            for y0 in st[1]:
                for x0 in st[2]:
                    l = np.array([z0, y0, x0]) + margin
                    if ((Z >= l).all(1) & (Z < l + inner).all(1)).any(): n += 1
        print(seg[:22], crop, margin, n, len(Z))
