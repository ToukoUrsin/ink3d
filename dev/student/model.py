"""Track B student: residual 3D U-Net with three heads (ink, recto surface, sheet occupancy).
Input: one CT crop (B,1,D,H,W) as raw/255 float. Output dict of logits at full crop resolution.
Optional spacing FiLM (log2(um/9)) so one model serves 7.9 / 8.64 / 9.36 um scans unchanged."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class StudentConfig:
    widths: tuple[int, ...] = (24, 48, 96, 192, 320)
    blocks: tuple[int, ...] = (1, 2, 2, 3, 3)
    groups: int = 8
    heads: tuple[str, ...] = ("ink", "recto", "sheet")
    film: bool = True
    in_ch: int = 1                    # 1 = CT; 2 = CT + atlas recto-band probability (predicted from the same crop)


class FiLMNorm(nn.Module):
    def __init__(self, ch: int, groups: int, film: bool):
        super().__init__()
        self.gn = nn.GroupNorm(min(groups, ch), ch, affine=not film)
        self.film = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 2 * ch)) if film else None
        if film:
            nn.init.zeros_(self.film[2].weight); nn.init.zeros_(self.film[2].bias)

    def forward(self, x, spacing):
        x = self.gn(x)
        if self.film is None:
            return x
        g, b = self.film(torch.log2(spacing / 9.0)[:, None].to(x.dtype)).chunk(2, 1)
        return x * (1 + g[:, :, None, None, None]) + b[:, :, None, None, None]


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride, groups, film):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = FiLMNorm(cout, groups, film)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = FiLMNorm(cout, groups, film)
        self.skip = None
        if stride != 1 or cin != cout:
            self.skip = nn.Conv3d(cin, cout, 1, stride, bias=False)

    def forward(self, x, s):
        h = F.leaky_relu(self.n1(self.c1(x), s), 0.01)
        h = self.n2(self.c2(h), s)
        return F.leaky_relu(h + (x if self.skip is None else self.skip(x)), 0.01)


class Stage(nn.Module):
    def __init__(self, cin, cout, n, stride, groups, film):
        super().__init__()
        self.blocks = nn.ModuleList([ResBlock(cin if i == 0 else cout, cout, stride if i == 0 else 1, groups, film)
                                     for i in range(n)])

    def forward(self, x, s):
        for b in self.blocks:
            x = b(x, s)
        return x


class Student3D(nn.Module):
    def __init__(self, cfg: StudentConfig = StudentConfig()):
        super().__init__()
        self.cfg = cfg
        w = cfg.widths
        self.enc = nn.ModuleList()
        cin = cfg.in_ch
        for i, (c, n) in enumerate(zip(w, cfg.blocks)):
            self.enc.append(Stage(cin, c, n, 1 if i == 0 else 2, cfg.groups, cfg.film))
            cin = c
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in range(len(w) - 1, 0, -1):
            self.up.append(nn.ConvTranspose3d(w[i], w[i - 1], 2, 2))
            self.dec.append(Stage(2 * w[i - 1], w[i - 1], 1, 1, cfg.groups, cfg.film))
        self.heads = nn.ModuleDict({h: nn.Conv3d(w[0], 1, 1) for h in cfg.heads})

    @property
    def multiple(self) -> int:
        return 2 ** (len(self.cfg.widths) - 1)

    def forward(self, x: torch.Tensor, spacing: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if spacing is None:
            spacing = torch.full((x.shape[0],), 9.0, device=x.device)
        skips = []
        for st in self.enc:
            x = st(x, spacing)
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1), spacing)
        return {h: head(x)[:, 0] for h, head in self.heads.items()}


def save_student(path, model: Student3D, extra: dict | None = None):
    payload = {"config": asdict(model.cfg), "state": model.state_dict()}
    payload.update(extra or {})
    torch.save(payload, path)


def load_student(path, device="cpu") -> Student3D:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cfg = StudentConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()})
    m = Student3D(cfg)
    m.load_state_dict(ck.get("ema", ck["state"]))
    return m.to(device).eval()


class StudentPredictor:
    """Crop -> ink prob, same contract as LocalUnroll (returns dict with 'ink' and 'weight')."""

    def __init__(self, model: Student3D, spacing_um: float = 9.0, amp: bool = True, band_fn=None):
        self.m, self.spacing, self.amp, self.band_fn = model.eval(), spacing_um, amp, band_fn

    @torch.no_grad()
    def __call__(self, ct: torch.Tensor, umb_yx=None, return_debug=False):
        D, H, W = ct.shape
        k = self.m.multiple
        pd, ph, pw = (-D) % k, (-H) % k, (-W) % k
        x = ct.float()[None, None] / 255.0
        if self.m.cfg.in_ch == 2:
            x = torch.cat([x, self.band_fn(ct).float()[None, None]], 1)
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
        dev = x.device
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp and dev.type == "cuda"):
            out = self.m(x, torch.full((1,), self.spacing, device=dev))
        ink = torch.sigmoid(out["ink"][0, :D, :H, :W].float())
        res = {"ink": ink, "weight": torch.ones_like(ink)}
        if "recto" in out:
            res["recto"] = torch.sigmoid(out["recto"][0, :D, :H, :W].float())
        return res
