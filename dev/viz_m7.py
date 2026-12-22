import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, numpy as np
import bench0841 as b
from ink3d.teachers import M7Surface, find_nnunet_dir, hf_file, HF
from ink3d.volume import Volume
from PIL import Image
dev = torch.device("cuda")
m7 = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, str(Path.home() / "runs/weights"))), dev)
P = b.segment_points("20260220213127-w00", Path.home() / "runs/cache0841")
c = P["zyx"][len(P["zyx"]) // 2].astype(int) - 128
ct = torch.from_numpy(Volume(b.VOL9_URL, 0).read(*c, 256, 256, 256)).to(dev).float()
prob = m7(ct).cpu().numpy()
h = np.histogram(prob, bins=10, range=(0, 1))[0]
print(json.dumps({"hist": (h / h.sum()).round(3).tolist(), "ct_mean": float(ct.mean())}))
z = 128
a = ct[z].cpu().numpy().astype(np.uint8); bimg = (prob[z] * 255).astype(np.uint8)
Image.fromarray(np.concatenate([a, bimg], 1)).save(str(Path.home() / "runs/m7_slice.png"))
