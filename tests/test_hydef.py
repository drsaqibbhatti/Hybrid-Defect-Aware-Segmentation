import numpy as np
import pytest
import torch

from hydef import prior as PR
from hydef.data import make_input
from hydef.infer import predict_adaptive, predict_dense
from hydef.loss import hydef_loss, size_weights
from hydef.metrics import GroundTruth
from hydef.model import HyDefNet, UNetBackbone, load_model, save_model, stride_for_defect
from hydef.synth.scene import FAMILIES, make_tile, size_class


@pytest.mark.parametrize("family", list(FAMILIES))
def test_every_family_makes_a_labelled_tile(family):
    t = make_tile(family, np.random.default_rng(3), 128, n_defects=2)
    assert t["image"].shape == (128, 128) and t["image"].dtype == np.uint8
    ids = sorted(set(np.unique(t["label"])) - {0})
    assert ids == [d["id"] for d in t["meta"]["defects"]]
    for d in t["meta"]["defects"]:
        assert d["area"] == int((t["label"] == d["id"]).sum()) and d["snr"] >= 8.0 and d["size"] == size_class(d["area"])
        # the label marks where the defect changed the noise-free image
        assert np.abs(t["clean"] - t["bg"])[t["label"] == d["id"]].min() >= 0.03


def test_generator_is_deterministic():
    a = make_tile("sem_lines", np.random.default_rng(11), 128); b = make_tile("sem_lines", np.random.default_rng(11), 128)
    assert np.array_equal(a["image"], b["image"]) and np.array_equal(a["label"], b["label"])


def test_sorting_network():
    x = np.random.default_rng(0).normal(size=(8, 40, 40)).astype(np.float32)
    assert np.allclose(np.stack(PR._sort8(x)), np.sort(x, 0))


def test_prior_finds_the_period_and_flags_a_defect():
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    img = 0.4 + 0.2 * np.sin(2 * np.pi * xx / 12.5) * np.sin(2 * np.pi * yy / 16.0)
    rng = np.random.default_rng(0); noisy = img + rng.normal(0, 0.02, img.shape).astype(np.float32)
    noisy[60:63, 70:73] += 0.25                                         # a 3x3 defect
    prior, info = PR.pattern_prior(np.clip(noisy, 0, 1).astype(np.float32))
    assert info["periodic"]
    assert any(abs(abs(dx) - 12.5) < 0.6 and abs(dy) < 0.6 for dy, dx in info["lags"]) or any(abs(abs(dy) - 16.0) < 0.6 and abs(dx) < 0.6 for dy, dx in info["lags"])
    z = np.abs(prior[0]); bg = z.copy(); bg[54:69, 64:79] = 0
    assert z[60:63, 70:73].mean() > 6 and np.percentile(bg, 99) < 4
    assert abs(info["sigma"] / 255.0 - 0.02) < 0.006


def test_prior_falls_back_on_unpatterned_images():
    rng = np.random.default_rng(1); img = np.clip(0.3 + rng.normal(0, 0.02, (96, 96)), 0, 1).astype(np.float32)
    prior, info = PR.pattern_prior(img)
    assert not info["periodic"] and np.allclose(prior[0], prior[2])


def test_stride_rule():
    assert [stride_for_defect(d) for d in (1, 2, 3, 4, 8, 16, 64)] == [1, 1, 1, 2, 4, 8, 8]


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_model_shapes(stride):
    ctx = {1: (32, 64, 96), 2: (32, 64, 96), 4: (32, 64)}[stride]
    m = HyDefNet(fine_stride=stride, ctx_ch=ctx).eval(); fine, coarse = m(torch.randn(2, 4, 96, 96))
    assert fine.shape == (2, 1, 96, 96) and coarse.shape == (2, 1, 96 // (4 * stride), 96 // (4 * stride)) and m.cell == 4 * stride


def test_adaptive_inference_equals_dense_inside_the_boxes():
    torch.manual_seed(0); m = HyDefNet().eval()
    with torch.no_grad():                                               # give the untrained coarse exit something to find
        m.coarse_head[-1].bias.fill_(0.0); m.fine_head[-1].bias.fill_(0.0)
        for bn in [mod for mod in m.modules() if isinstance(mod, torch.nn.BatchNorm2d)]:
            bn.running_mean.normal_(0, 0.1); bn.running_var.uniform_(0.5, 1.5)
    x = torch.randn(2, 4, 128, 160)
    dense, coarse = predict_dense(m, x)
    t = float(np.quantile(coarse, 0.9))
    adaptive, _, stats = predict_adaptive(m, x, t)
    inside = adaptive > 0
    assert 0.0 < stats["fine_share"] and inside.any() and not inside.all()
    assert np.abs(dense - adaptive)[inside].max() < 1e-5
    # every suspicious cell is inside a box
    up = np.repeat(np.repeat(coarse > t, 4, 1), 4, 2)
    assert inside[up].all()


def test_size_weights_and_loss():
    inst = torch.zeros(1, 32, 32, dtype=torch.long); inst[0, 2:4, 2:4] = 5; inst[0, 10:26, 10:26] = 9
    w, ids, inv = size_weights(inst, a_ref=64.0, w_max=6.0)
    assert float(w[0, 0, 0]) == 1.0 and abs(float(w[0, 2, 2]) - 4.0) < 1e-6 and float(w[0, 12, 12]) == 1.0
    fine = torch.full((1, 1, 32, 32), -2.0, requires_grad=True); coarse = torch.zeros(1, 1, 8, 8, requires_grad=True)
    loss, parts = hydef_loss(fine, coarse, inst)
    loss.backward()
    assert torch.isfinite(loss) and set(parts) == {"focal", "dice", "inst", "coarse"}
    # the small defect pulls harder per pixel than the large one
    g = -fine.grad[0, 0]
    assert g[2, 2] > g[12, 12] > 0


def test_metrics_escape_overkill_and_false_alarms():
    labels = np.zeros((3, 64, 64), np.uint8); labels[0, 10:13, 10:13] = 1; labels[0, 40:42, 40:42] = 2
    metas = [{"family": "a", "defects": [{"id": 1, "type": "x", "size": "tiny", "area": 9, "snr": 9.0, "bbox": [10, 10, 13, 13]}, {"id": 2, "type": "x", "size": "tiny", "area": 4, "snr": 30.0, "bbox": [40, 40, 42, 42]}]},
             {"family": "a", "defects": []}, {"family": "a", "defects": []}]
    gt = GroundTruth(labels, metas)
    prob = np.zeros((3, 64, 64), np.float32); prob[0, 10:13, 10:13] = 0.9          # finds defect 1, misses defect 2
    prob[1, 5:7, 5:7] = 0.9                                                         # one false alarm on a good tile
    r = gt.evaluate(prob, 0.5)
    assert r["n_defects"] == 2 and r["n_detected"] == 1 and abs(r["escape"] - 0.5) < 1e-9
    assert r["n_false_alarms"] == 1 and abs(r["overkill"] - 0.5) < 1e-9 and r["tile_escape"] == 0.0
    assert abs(r["iou"] - 9 / (9 + 4 + 4)) < 1e-9
    perfect = gt.evaluate((labels > 0).astype(np.float32), 0.5)
    assert perfect["escape"] == 0.0 and perfect["n_false_alarms"] == 0 and perfect["iou"] == 1.0 and perfect["overkill"] == 0.0
    # marking the whole tile does not count as finding its defects
    everything = gt.evaluate(np.ones((3, 64, 64), np.float32), 0.5)
    assert everything["escape"] == 1.0 and everything["n_false_alarms"] == 3 and everything["overkill"] == 1.0


def test_make_input_ranges():
    img = np.full((2, 8, 8), 102, np.uint8); pr = np.zeros((2, 3, 8, 8), np.int8); pr[:, 0] = 127
    x = make_input(img, pr)
    assert x.shape == (2, 4, 8, 8) and abs(float(x[0, 0, 0, 0])) < 1e-6 and float(x[0, 1, 0, 0]) == 3.0


def test_unet_backbone_and_checkpoint_round_trip(tmp_path):
    for model in (UNetBackbone().eval(), HyDefNet().eval()):
        x = torch.randn(1, 4, 64, 64); out = model(x); out = out[0] if isinstance(out, tuple) else out
        assert out.shape == (1, 1, 64, 64)
        path = str(tmp_path / "m.pt"); save_model(model, path, {"thr": 0.7})
        again, extra = load_model(path)
        assert type(again) is type(model) and extra["thr"] == 0.7
        out2 = again(x); out2 = out2[0] if isinstance(out2, tuple) else out2
        assert torch.allclose(out, out2)
