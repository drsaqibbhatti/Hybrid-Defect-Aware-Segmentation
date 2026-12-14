"""Command line.

    hydef gen-data  --out data/semi                       make the synthetic dataset
    hydef train     --data data/semi --out runs/hydef     train HyDef, choose thresholds on validation, save hydef.pt
                    (--backbone unet trains HyDef-U: the same prior and loss on a U-Net backbone)
    hydef eval      --data data/semi --weights runs/hydef/hydef.pt [--split test] [--dense]
    hydef predict   --weights runs/hydef/hydef.pt --input image_or_folder --out out
    hydef demo      --weights pretrained/hydef.pt --out demo     a few fresh synthetic tiles, segmented and drawn
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch
import yaml

from . import viz
from .api import HyDef
from .data import TileSet
from .evaluate import choose_thresholds, evaluate
from .model import HyDefNet, UNetBackbone, count_parameters, load_model, save_model, stride_for_defect
from .synth import build_dataset, make_tile
from .synth.scene import FAMILIES, TRAIN_FAMILIES
from .train import fit

DEFAULTS = dict(backbone="two_exit", iters=3000, batch=6, crop=128, lr=2e-3, weight_decay=1e-4, p_defect=0.6, loss_mode="size_aware", lam_inst=0.5, lam_coarse=0.5,
                with_prior=True, min_defect_px=2, fine_ch=16, stem_ch=16, fine_dilations=[1, 2, 1], ctx_ch=[32, 64, 96], seed=0, threads=0)


def _config(args):
    cfg = dict(DEFAULTS)
    if getattr(args, "config", None):
        with open(args.config) as f:
            cfg.update(yaml.safe_load(f) or {})
    for k in DEFAULTS:
        if getattr(args, k, None) is not None:
            cfg[k] = getattr(args, k)
    return cfg


def cmd_gen(a):
    print(build_dataset(a.out, a.train, a.val, a.test, a.unseen, a.size, a.seed, a.png))


def cmd_train(a):
    cfg = _config(a)
    if cfg["threads"]:
        torch.set_num_threads(cfg["threads"])
    os.makedirs(a.out, exist_ok=True)
    train, val = TileSet(a.data, "train", cfg["with_prior"], log=print), TileSet(a.data, "val", cfg["with_prior"], log=print)
    stride = stride_for_defect(cfg["min_defect_px"]); in_ch = 4 if cfg["with_prior"] else 1
    if cfg["backbone"] == "unet":                                       # HyDef-U
        model = UNetBackbone(in_ch=in_ch); print(f"HyDef-U (U-Net backbone): {count_parameters(model) / 1e6:.2f} M parameters, {len(train)} training tiles")
    else:
        model = HyDefNet(in_ch=in_ch, stem_ch=cfg["stem_ch"], fine_ch=cfg["fine_ch"], fine_dilations=cfg["fine_dilations"], ctx_ch=cfg["ctx_ch"], fine_stride=stride)
        print(f"HyDef-Net: {count_parameters(model) / 1e6:.2f} M parameters, fine stride {stride} (smallest defect {cfg['min_defect_px']} px), {len(train)} training tiles")
    hist = fit(model, train, val, iters=cfg["iters"], batch=cfg["batch"], crop=cfg["crop"], lr=cfg["lr"], weight_decay=cfg["weight_decay"], loss_mode=cfg["loss_mode"],
               p_defect=cfg["p_defect"], with_prior=cfg["with_prior"], seed=cfg["seed"], cell=getattr(model, "cell", 4), lam_inst=cfg["lam_inst"], lam_coarse=cfg["lam_coarse"])
    th = choose_thresholds(model, val, cfg["with_prior"])
    extra = {"thr": th["thr"], "t_coarse": th.get("t_coarse", 0.05), "with_prior": cfg["with_prior"], "config": cfg, "val": {k: v for k, v in th["val"].items()}}
    save_model(model, os.path.join(a.out, "hydef.pt"), extra)
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({"history": hist, "thresholds": {k: v for k, v in th.items() if k != "val"}, "val": th["val"], "config": cfg}, f, indent=1)
    v = th["val"]
    print(f"saved {a.out}/hydef.pt   threshold {th['thr']:.3f}   validation: F1 {v['f1']:.3f}  escape {v['escape']:.3f}  false alarms/tile {v['fa_per_tile']:.3f}  IoU {v['iou']:.3f}")


def cmd_eval(a):
    model, extra = load_model(a.weights); data = TileSet(a.data, a.split, extra.get("with_prior", True), log=print)
    res, _ = evaluate(model, data, extra["thr"], extra.get("with_prior", True), extra.get("t_coarse"), adaptive=not a.dense and isinstance(model, HyDefNet) and model.fine_stride == 1)
    keep = {k: v for k, v in res.items() if k != "sweep"}
    print(json.dumps(keep, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


def cmd_predict(a):
    det = HyDef.load(a.weights); os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.input, "*"))) if os.path.isdir(a.input) else [a.input]
    for p in paths:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        r = det.predict(img, adaptive=not a.dense); stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(a.out, stem + "_mask.png"), r.mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(a.out, stem + "_overlay.png"), viz.boxes(img, r.mask))
        print(f"{stem}: {'REJECT' if r.reject else 'pass'}  {len(r.defects)} defect(s)  " + "  ".join(f"[{d['bbox'][0]},{d['bbox'][1]} area {d['area']}]" for d in r.defects[:8]))


def cmd_demo(a):
    det = HyDef.load(a.weights); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(a.seed); rows = []
    for fam in TRAIN_FAMILIES:
        t = make_tile(fam, rng, 256, n_defects=3); r = det.predict(t["image"])
        rows.append(np.concatenate([viz.overlay(t["image"], None, t["label"]), viz.heat(r.prob), viz.overlay(t["image"], r.mask, t["label"])], 1))
        print(f"{fam:13s} labelled {len(t['meta']['defects'])}  predicted blobs {len(r.defects)}  full-resolution computation on {100 * r.info.get('fine_share', 1):.1f} % of the pixels")
    cv2.imwrite(os.path.join(a.out, "demo.png"), np.concatenate(rows, 0))
    print("wrote", os.path.join(a.out, "demo.png"), "(left: label in green; middle: probability; right: prediction in red). SYNTHETIC tiles.")


def main(argv=None):
    p = argparse.ArgumentParser(prog="hydef", description="HyDef: hybrid defect-aware segmentation of small defects")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-data"); g.add_argument("--out", required=True)
    for k, v in (("train", 200), ("val", 40), ("test", 100), ("unseen", 100), ("size", 256), ("seed", 2026)):   # tiles per family; the defaults give the dataset of the paper
        g.add_argument("--" + k, type=int, default=v)
    g.add_argument("--png", action="store_true"); g.set_defaults(fn=cmd_gen)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--out", required=True); t.add_argument("--config")
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            t.add_argument("--no-prior", dest="with_prior", action="store_false", default=None) if k == "with_prior" else None
        elif isinstance(v, (int, float, str)):
            t.add_argument("--" + k.replace("_", "-"), dest=k, type=type(v), default=None)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval"); e.add_argument("--data", required=True); e.add_argument("--weights", required=True); e.add_argument("--split", default="test")
    e.add_argument("--dense", action="store_true"); e.add_argument("--out"); e.set_defaults(fn=cmd_eval)
    r = sub.add_parser("predict"); r.add_argument("--weights", required=True); r.add_argument("--input", required=True); r.add_argument("--out", required=True)
    r.add_argument("--dense", action="store_true"); r.set_defaults(fn=cmd_predict)
    d = sub.add_parser("demo"); d.add_argument("--weights", required=True); d.add_argument("--out", default="demo"); d.add_argument("--seed", type=int, default=5); d.set_defaults(fn=cmd_demo)
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
