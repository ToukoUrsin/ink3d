"""ink3d.umbilicus: --method core (branch lu) on a synthetic wound scroll with a dim mount next to it and a fragment-only
end; the legacy default is unchanged (the shipped estimated files and benchmarks depend on it)."""
import numpy as np

from ink3d import umbilicus as U


def _scroll(H=240, cy=130, cx=110, R=80):
    yy, xx = np.mgrid[:H, :H].astype(float)
    r = np.hypot(yy - cy, xx - cx); th = np.arctan2(yy - cy, xx - cx)
    img = (((np.sin((r - 8 * th / (2 * np.pi)) * 2 * np.pi / 8) > 0.3) * 150 + 60) * (r < R)).astype(np.uint8)
    img[(np.hypot(yy - 30, xx - 200) < 25)] = 25        # dim mount / support (non-zero in a masked volume)
    return img, xx


def test_core_finds_axis_and_ignores_mount_and_fragment_end():
    img, xx = _scroll()
    st = np.stack([img] * 30 + [img * (xx > 170)] * 4)   # last slices: only an outer fragment
    pts, rows = U.estimate_core(lambda k: st[k], len(st), 8, step=16)
    assert np.abs(pts[:, 1:] - np.array([130 * 8, 110 * 8])).max() < 4 * 8
    assert all(r["trusted"] == (r["z"] < 30 * 8) for r in rows), rows   # the fragment-only end is not trusted
    # the spread (normal lines from the core centre) is small on a clean spiral
    sp = [r["spread"] for r in rows if r["trusted"]]
    assert all(s is not None and s < 8 * 8 for s in sp), sp
    rec = U.core_record(pts, rows, "vol", 3, 16)
    assert rec["method"] == "core" and len(rec["spread"]) == len(rec["points"]) and rec["median_spread"] < 64


def test_legacy_default_unchanged():
    img, _ = _scroll()
    c, spread = U.slice_axis(img)
    assert np.abs(c - np.array([130, 110])).max() < 6
