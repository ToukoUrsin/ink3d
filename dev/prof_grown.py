import sys, cProfile, pstats
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
import bench0841 as b
from dev.student.unroll import UnrollConfig, thin_surface, build_charts_grown
from ink3d.volume import Volume, umbilicus_xy_at
from ink3d.infer import load_umbilicus
from ink3d.teachers import M7Surface, find_nnunet_dir, hf_file, HF
dev = torch.device("cuda")
f = Path("prof_crop.pt")
if not f.exists():
    m7 = M7Surface(find_nnunet_dir(hf_file(HF["m7"][0], None, str(Path.home() / "runs/weights"))), dev)
    ct = torch.from_numpy(Volume(b.VOL9_URL, 0).read(14991, 3679, 3550, 256, 256, 256)).to(dev).float()
    torch.save({"prob": m7(ct).cpu()}, f)
prob = torch.load(f)["prob"].to(dev)
umb = load_umbilicus("umb0841.json"); uyx = umbilicus_xy_at(umb, 14991 + 128)
uy = torch.tensor([uyx[0] - 3679, uyx[1] - 3550], device=dev, dtype=torch.float32)
cfg = UnrollConfig(surface_mode="boundary", min_chart_points=300, charts="grown", link_radius=2)
pts, n = thin_surface(prob, cfg, uy)
cProfile.run("build_charts_grown(pts, n, prob.shape, cfg)", "prof.out")
pstats.Stats("prof.out").sort_stats("cumulative").print_stats(18)
