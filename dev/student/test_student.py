"""CPU smoke tests of the abandoned Track-B path (mesh-free unroll teacher, 3D student, its targets and training CLI) on a
synthetic spiral phantom. Not part of the entry: the code lives in dev/student/ and env/repro.sh does not run this file
(run it from the repository root with 'python -m pytest -q dev/student', or 'docker run ... ink3d test')."""
import numpy as np
import torch

from dev.student.phantom import make_phantom, phantom_segment
from dev.student.unroll import LocalUnroll, UnrollConfig, ThresholdSurface, LayerMeanTeacher, build_charts, thin_surface  # noqa: F401
from ink3d.evaluate import roc_auc
from dev.student.evaluate_extra import score_segment
from dev.student.targets import from_unroll, save_sample, load_sample, segment_splat
from dev.student.model import Student3D, StudentConfig, StudentPredictor, save_student, load_student
from ink3d.volume import read_padded


def _ph():
    return make_phantom(shape=(48, 96, 96), seed=1)


def _unroll(shift):
    return LocalUnroll(ThresholdSurface(), [LayerMeanTeacher()],
                       UnrollConfig(surface_threshold=0.4, recto_shift=shift, min_chart_points=80, slab=(0, 1), surface_mode="nms"))


def test_unroll_recovers_recto_ink():
    ph = _ph()
    ct = torch.from_numpy(ph["ct"]).float()
    umb = torch.tensor(ph["umb_yx"])
    res = {}
    for shift in (0.0, 2.5):
        out = _unroll(shift)(ct, umb, return_debug=True)
        ink = out["ink"].numpy(); w = out["weight"].numpy() > 0
        sl = ph["recto_slab"] & w
        res[shift] = (roc_auc(ink[sl], ph["ink"][sl]), sl.sum(), len(out["charts"]))
    # mid-sheet surface + shift 2.5 (half thickness) must land on the recto face and read the ink
    auc, n, ncharts = res[2.5]
    assert ncharts >= 1 and n > 500, res
    assert auc > 0.85, res
    assert res[2.5][0] > res[0.0][0], res  # recto calibration matters


def test_boundary_mode_finds_recto_face():
    ph = _ph()
    ct = torch.from_numpy(ph["ct"]).float()
    occ = LocalUnroll(lambda c: (torch.from_numpy(ph["papyrus"]).float()), [LayerMeanTeacher()],
                      UnrollConfig(surface_threshold=0.5, min_chart_points=80, slab=(0, 1), surface_mode="boundary"))
    out = occ(ct, torch.tensor(ph["umb_yx"]), return_debug=True)
    q = out["pts"].round().long()
    d = ph["depth"][q[:, 0], q[:, 1], q[:, 2]]
    assert len(q) > 1000 and np.median(d) < 1.0, (len(q), np.median(d))
    sl = ph["recto_slab"] & (out["weight"].numpy() > 0)
    assert roc_auc(out["ink"].numpy()[sl], ph["ink"][sl]) > 0.85


def test_axis_estimate_signs_normals():
    ph = _ph()
    ct = torch.from_numpy(ph["ct"]).float()
    out_known = _unroll(2.0)(ct, torch.tensor(ph["umb_yx"]))
    out_est = _unroll(2.0)(ct, None)
    a = roc_auc(out_est["ink"].numpy()[ph["recto_slab"] & (out_est["weight"].numpy() > 0)],
                ph["ink"][ph["recto_slab"] & (out_est["weight"].numpy() > 0)])
    assert a > 0.85, a


def test_targets_and_student_overfit(tmp_path):
    ph = _ph()
    ct = torch.from_numpy(ph["ct"]).float()
    out = _unroll(2.5)(ct, torch.tensor(ph["umb_yx"]))
    s = from_unroll(ct, out)
    assert s["w_ink"].any() and s["ink"].max() > 128
    # explicit negatives exist away from the recto slab
    assert (s["w_ink"][~ph["recto_slab"]] > 0).mean() > 0.05
    save_sample(tmp_path / "a.npz", s, {"spacing_um": 9.0, "volume": "phantom", "bbox": [0, 0, 0, 48, 96, 96]})
    s2, meta = load_sample(tmp_path / "a.npz")
    assert meta["spacing_um"] == 9.0 and s2["ct"].shape == (48, 96, 96)
    # tiny student, a few steps on the full crop: loss must drop
    from dev.student.train import losses
    torch.manual_seed(0)
    m = Student3D(StudentConfig(widths=(8, 16, 24), blocks=(1, 1, 1), groups=4))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    t = torch.from_numpy(np.stack([s[k] for k in ("ct", "ink", "w_ink", "recto", "sheet")]).astype(np.float32) / 255)[None]
    t = t[:, :, :48, :48, :48]
    first = None
    for i in range(25):
        o = m(t[:, :1]); loss, terms = losses(o, t)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else float(loss.detach())
    assert float(loss) < first, (first, float(loss))
    save_student(tmp_path / "s.pt", m)
    m2 = load_student(tmp_path / "s.pt")
    pred = StudentPredictor(m2, amp=False)(ct[:40, :40, :40])
    assert pred["ink"].shape == (40, 40, 40)


def test_train_cli(tmp_path):
    ph = _ph()
    ct = torch.from_numpy(ph["ct"]).float()
    out = _unroll(2.5)(ct, torch.tensor(ph["umb_yx"]))
    save_sample(tmp_path / "a.npz", from_unroll(ct, out), {"spacing_um": 9.0})
    from dev.student.train import main
    main(["--shards", str(tmp_path / "*.npz"), "--val", str(tmp_path / "*.npz"), "--out", str(tmp_path / "run"),
          "--crop", "32", "--batch", "2", "--steps", "6", "--workers", "0", "--val-every", "3", "--save-every", "3",
          "--widths", "8,16,24", "--blocks", "1,1,1", "--warmup", "2"])
    assert (tmp_path / "run" / "student_final.pt").exists()
    log = (tmp_path / "run" / "log.jsonl").read_text()
    assert '"val"' in log


def test_eval_harness_on_phantom_segment():
    ph = make_phantom(shape=(48, 128, 128), seed=2)
    seg = phantom_segment(ph, winding=2)
    big = ph["ct"]
    read = lambda z0, y0, x0, c: read_padded(big, (z0, y0, x0, z0 + c, y0 + c, x0 + c))
    # oracle predictor: GT ink volume -> AUC must be ~1; unroll predictor must beat chance clearly
    oracle = lambda ct, umb=None: {"ink": torch.from_numpy(read_padded(ph["ink"].astype(np.float32), (0, 0, 0, 1, 1, 1)))}
    def oracle_crop_factory():
        state = {}
        def f(z0, y0, x0, c):
            state["o"] = (z0, y0, x0, c); return read(z0, y0, x0, c)
        def p(ct, umb=None):
            z0, y0, x0, c = state["o"]
            return {"ink": torch.from_numpy(read_padded(ph["ink"].astype(np.float32), (z0, y0, x0, z0 + c, y0 + c, x0 + c)))}
        return f, p
    f, p = oracle_crop_factory()
    r = score_segment(p, f, seg["positions"], seg["normals"], seg["label"], seg["valid"], crop=64, margin=8, band=2,
                      umbilicus_yx=ph["umb_yx"])
    assert r["auc_band_max"] > 0.95, r
    un = _unroll(2.5)
    r2 = score_segment(un, read, seg["positions"], seg["normals"], seg["label"], seg["valid"], crop=64, margin=8,
                       band=2, umbilicus_yx=ph["umb_yx"])
    assert r2["auc_band_max"] > 0.75, r2


def test_segment_splat():
    ph = make_phantom(shape=(48, 128, 128), seed=2)
    seg = phantom_segment(ph, winding=2)
    ink, w, rec = segment_splat((48, 128, 128), (0, 0, 0), seg["positions"], seg["normals"],
                                seg["label"].astype(np.float32), seg["valid"], slab=(0, 1))
    m = (w > 0).numpy()
    assert m.sum() > 1000
    assert roc_auc(ink.numpy()[m & ph["papyrus"]], ph["ink"][m & ph["papyrus"]]) > 0.9


def test_segment_targets_local_negatives():
    from dev.student.targets import segment_targets
    ph = make_phantom(shape=(48, 128, 128), seed=2)
    seg = phantom_segment(ph, winding=2)
    s = segment_targets(ph["ct"], (0, 0, 0), seg["positions"], seg["normals"], seg["label"].astype(np.float32),
                        seg["valid"], slab=(0, 1))
    w = s["w_ink"] > 0
    assert w.sum() > 2000
    # labelled slab: targets match GT ink; negatives never land on another winding's recto slab
    other = ph["recto_slab"] & (ph["winding"] != 2)
    assert (s["ink"][other & w] > 127).sum() == 0
    assert ((s["w_ink"] > 0) & other).sum() / max(other.sum(), 1) < 0.05


def test_infer_block():
    from ink3d.infer import run_block
    ph = _ph()
    class V:
        def read(self, z0, y0, x0, dz, dy, dx):
            return read_padded(ph["ct"], (z0, y0, x0, z0 + dz, y0 + dy, x0 + dx))
    un = _unroll(2.5)
    umb = np.array([[0, ph["umb_yx"][0], ph["umb_yx"][1]], [100, ph["umb_yx"][0], ph["umb_yx"][1]]])
    arr, n = run_block(un, V(), (0, 0, 0, 48, 96, 96), 48, 32, umb, torch.device("cpu"))
    assert n > 0 and arr.shape == (48, 96, 96)
    sl = ph["recto_slab"] & (arr > 0)
    assert roc_auc(arr[sl].astype(float), ph["ink"][sl]) > 0.8
