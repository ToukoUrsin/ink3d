"""Train the Track B student on prebuilt target shards (npz from targets.save_sample).

  torchrun --nproc_per_node=N -m dev.student.train --shards 'data/train/*.npz' --val 'data/val/*.npz' --out runs/s1
Single process works without torchrun. bf16 autocast on CUDA, EMA weights saved as 'ema'."""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from .model import Student3D, StudentConfig, save_student
from .targets import load_sample


class ShardCrops(IterableDataset):
    def __init__(self, files, crop=128, augment=True, seed=0, rank=0, world=1, zoom=(0.87, 1.15), extra=()):
        self.files, self.crop, self.augment, self.seed, self.extra = list(files), crop, augment, seed, tuple(extra)
        self.rank, self.world, self.zoom = rank, world, zoom

    def __iter__(self):
        wi = get_worker_info()
        wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
        rng = random.Random(self.seed + 1000 * self.rank + wid)
        files = self.files[self.rank::self.world][wid::nw] or self.files
        while True:
            f = rng.choice(files)
            try:
                s, meta = load_sample(f)
            except Exception:
                continue
            for _ in range(4):  # several sub-crops per loaded shard
                yield self._crop(s, meta, rng)

    def _crop(self, s, meta, rng):
        c = self.crop
        D, H, W = s["ct"].shape
        zoom = rng.uniform(*self.zoom) if self.augment else 1.0
        src = int(math.ceil(c * zoom))
        src = min(src, D, H, W)
        # bias crops towards charted (supervised) voxels
        wv = s["w_ink"]
        if rng.random() < 0.8 and wv.any():
            idx = np.flatnonzero(wv.reshape(-1) > 64)
            if idx.size:
                cz, cy, cx = np.unravel_index(idx[rng.randrange(idx.size)], wv.shape)
            else:
                cz, cy, cx = D // 2, H // 2, W // 2
        else:
            cz, cy, cx = rng.randrange(D), rng.randrange(H), rng.randrange(W)
        z0 = int(np.clip(cz - src // 2, 0, D - src)); y0 = int(np.clip(cy - src // 2, 0, H - src)); x0 = int(np.clip(cx - src // 2, 0, W - src))
        sl = (slice(z0, z0 + src), slice(y0, y0 + src), slice(x0, x0 + src))
        arr = np.stack([s[k][sl] for k in ("ct", "ink", "w_ink", "recto", "sheet") + self.extra]).astype(np.float32) / 255.0
        t = torch.from_numpy(arr)
        if src != c:
            t = F.interpolate(t[None], size=(c, c, c), mode="trilinear", align_corners=False)[0]
        if self.augment:
            for ax in (1, 2, 3):
                if rng.random() < 0.5:
                    t = t.flip(ax)
            if rng.random() < 0.5:  # swap Y/X only: keep z (scroll axis) semantics
                t = t.transpose(2, 3)
            g = rng.uniform(0.7, 1.4); a = rng.uniform(0.8, 1.2); b = rng.uniform(-0.08, 0.08)
            ct = t[0].clamp(0, 1) ** g * a + b
            ct = ct + torch.randn_like(ct) * rng.uniform(0, 0.04)
            t[0] = ct.clamp(0, 1)
        spacing = float(meta.get("spacing_um", 9.0)) * (src / c)
        return t, torch.tensor(spacing, dtype=torch.float32), torch.tensor(float(meta.get("has_sheet", True)))


REMAP = None   # (lo, hi): bridge prob -> target, baseline 'no ink' level -> 0, confident ink -> 1


def losses(out, t, w_recto=0.3, w_sheet=0.1, w_dice=0.5, has_sheet=None):
    ink_t, ink_w, recto_t, sheet_t = t[:, 1], t[:, 2], t[:, 3], t[:, 4]
    if REMAP is not None:
        charted = ink_t > 0.1
        ink_t = torch.where(charted, ((ink_t - REMAP[0]) / (REMAP[1] - REMAP[0])).clamp(0, 1), ink_t)
        ink_w = torch.where(charted, torch.ones_like(ink_w), ink_w)
    lo = out["ink"].float()
    bce = F.binary_cross_entropy_with_logits(lo, ink_t, reduction="none")
    l_ink = (bce * ink_w).sum() / ink_w.sum().clamp(min=1.0)
    p = torch.sigmoid(lo)
    inter = (p * ink_t * ink_w).sum(); den = ((p + ink_t) * ink_w).sum().clamp(min=1.0)
    l_dice = 1 - 2 * inter / den
    terms = {"ink": l_ink, "dice": l_dice}
    total = l_ink + w_dice * l_dice
    if "recto" in out:
        pos = recto_t.mean().clamp(min=1e-4)
        l_r = F.binary_cross_entropy_with_logits(out["recto"].float(), recto_t, pos_weight=((1 - pos) / pos).clamp(max=50))
        terms["recto"] = l_r; total = total + w_recto * l_r
    if "sheet" in out:
        l_s = F.binary_cross_entropy_with_logits(out["sheet"].float(), sheet_t, reduction="none").mean((1, 2, 3))
        hs = torch.ones_like(l_s) if has_sheet is None else has_sheet.to(l_s)
        l_s = (l_s * hs).sum() / hs.sum().clamp(min=1.0)
        terms["sheet"] = l_s; total = total + w_sheet * l_s
    terms["total"] = total
    return total, terms


@torch.no_grad()
def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from ink3d.evaluate import roc_auc
    return roc_auc(scores, labels)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--val", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--save-minutes", type=float, default=20.0, help="also checkpoint last.pt at least this often (wall clock)")
    ap.add_argument("--init", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--widths", default="24,48,96,192,320")
    ap.add_argument("--blocks", default="1,2,2,3,3")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--remap", default="", help="lo,hi: rescale charted teacher probs (D2: 0.26,0.6)")
    ap.add_argument("--in-ch", type=int, default=1, help="2 = CT + 'band' (atlas recto prob) from D2 shards")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop (and checkpoint) after this wall time")
    a = ap.parse_args(argv)
    global REMAP
    if a.remap:
        REMAP = tuple(float(v) for v in a.remap.split(","))

    ddp = "RANK" in os.environ
    if ddp:
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device(f"cuda:{local}"))
        rank, world = dist.get_rank(), dist.get_world_size()
        dev = torch.device(f"cuda:{local}")
    else:
        rank, world = 0, 1
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed + rank)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(a.shards))
    assert files, f"no shards match {a.shards}"
    cfg = StudentConfig(widths=tuple(int(v) for v in a.widths.split(",")), blocks=tuple(int(v) for v in a.blocks.split(",")), in_ch=a.in_ch)
    model = Student3D(cfg).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("ema", sd["state"]), strict=False)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    step = 0
    ck = out / "last.pt"
    if a.resume and ck.exists():
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["state"]); ema.load_state_dict(sd["ema"]); opt.load_state_dict(sd["opt"]); sched.load_state_dict(sd["sched"]); step = sd["step"]
    net = torch.compile(model) if a.compile else model
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[dev.index])
    extra = ("band",) if a.in_ch == 2 else ()
    inp_idx = [0] + list(range(5, 5 + len(extra)))
    dl = DataLoader(ShardCrops(files, a.crop, True, a.seed, rank, world, extra=extra), batch_size=a.batch, num_workers=a.workers,
                    pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    val_files = sorted(glob.glob(a.val)) if a.val else []
    log = open(out / "log.jsonl", "a") if rank == 0 else None
    t0 = time.time()
    last_save = time.time()
    t_wait = t_comp = 0.0; n_win = 0; t_mark = time.time()
    t_prev = time.time()
    for t, spacing, has_sheet in dl:
        t_got = time.time(); t_wait += t_got - t_prev
        if step >= a.steps:
            break
        if a.max_minutes and (time.time() - t0) > 60 * a.max_minutes:
            break
        t, spacing, has_sheet = t.to(dev, non_blocking=True), spacing.to(dev), has_sheet.to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = net(t[:, inp_idx], spacing)
        loss, terms = losses(o, t, has_sheet=has_sheet)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        if dev.type == "cuda" and step % 50 == 0:
            torch.cuda.synchronize(dev)
        t_prev = time.time(); t_comp += t_prev - t_got; n_win += 1
        with torch.no_grad():
            m = min(a.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(m).add_(pm.detach(), alpha=1 - m)
        if rank == 0 and (step % 50 == 0 or step == 1):
            dt = time.time() - t_mark
            rec = {"step": step, "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0, 1), "world": world,
                   "samples_per_s": round(n_win * a.batch * world / max(dt, 1e-6), 2),
                   "data_wait_frac": round(t_wait / max(t_wait + t_comp, 1e-6), 3),
                   **{k: round(float(v.detach()), 5) for k, v in terms.items()}}
            t_wait = t_comp = 0.0; n_win = 0; t_mark = time.time()
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
        if rank == 0 and val_files and step % a.val_every == 0:
            v = validate(ema, val_files, dev, a.crop)
            log.write(json.dumps({"step": step, "val": v}) + "\n"); log.flush(); print("val", v, flush=True)
        timed = (time.time() - last_save) > 60 * a.save_minutes
        if ddp:  # all ranks agree, so nobody blocks on a collective while rank 0 saves
            flag = torch.tensor([float(timed)], device=dev); dist.broadcast(flag, 0); timed = bool(flag.item())
        if timed and rank == 0 and step % a.save_every != 0:
            torch.save({"config": cfg.__dict__, "state": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, str(ck) + ".partial")
            Path(str(ck) + ".partial").replace(ck)
        if timed:
            last_save = time.time()
        if rank == 0 and (step % a.save_every == 0 or step == a.steps):
            torch.save({"config": cfg.__dict__, "state": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step}, ck)
            save_student(out / f"student_{step:06d}.pt", ema, {"step": step})
    if rank == 0:
        torch.save({"config": cfg.__dict__, "state": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step}, ck)
        save_student(out / "student_final.pt", ema, {"step": step})
    if ddp:
        dist.destroy_process_group()


@torch.no_grad()
def validate(model, files, dev, crop, max_files=16):
    """Teacher-agreement AUC on charted voxels of held-out shards (scroll-disjoint)."""
    model.eval()
    ss, ll, ww = [], [], []
    for f in files[:max_files]:
        s, meta = load_sample(f)
        D, H, W = s["ct"].shape
        c = min(crop, D, H, W) // 16 * 16
        z0, y0, x0 = (D - c) // 2, (H - c) // 2, (W - c) // 2
        sl = (slice(z0, z0 + c), slice(y0, y0 + c), slice(x0, x0 + c))
        x = torch.from_numpy(s["ct"][sl].astype(np.float32) / 255.0)[None, None].to(dev)
        if model.cfg.in_ch == 2:
            x = torch.cat([x, torch.from_numpy(s["band"][sl].astype(np.float32) / 255.0)[None, None].to(dev)], 1)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = model(x, torch.full((1,), float(meta.get("spacing_um", 9.0)), device=dev))
        p = torch.sigmoid(o["ink"][0].float()).cpu().numpy()
        # recto-slab voxels only (recto mask dilated by 2): easy interior/air negatives would inflate the AUC
        from scipy import ndimage as _nd
        slab = _nd.binary_dilation(s["recto"][sl] > 0, iterations=2)
        w = (s["w_ink"][sl] > 128) & slab; t = s["ink"][sl] > 127
        ss.append(p[w]); ll.append(t[w])
    model.train()
    sc = np.concatenate(ss) if ss else np.zeros(0); lb = np.concatenate(ll) if ll else np.zeros(0, bool)
    return {"auc_vs_teacher": auc(sc, lb) if lb.any() and (~lb).any() else None, "n": int(lb.size)}


if __name__ == "__main__":
    main()