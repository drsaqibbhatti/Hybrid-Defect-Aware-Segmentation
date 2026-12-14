# HyDef: Hybrid Defect-Aware Segmentation of Small Semiconductor Defects

Segmentation networks that downsample early lose defects that are smaller than their stride. HyDef is built so that a defect of a few pixels survives from the input to the output mask, and it uses what semiconductor images offer for free: the pattern repeats.

> **All images in this repository are synthetic.** They are made by the generator in `hydef/synth`. No real wafer image and no customer data are included, and the numbers below have not been confirmed on real tool images.

![HyDef overview](docs/overview.png)

## The method in four parts

| Part | What it does | Training |
|---|---|---|
| **Pattern-reference prior** (`hydef/prior.py`) | Finds the lags at which the image repeats, builds a median reference from the shifted copies, and returns the residual and its reliability in units of the noise level. This is the cell-to-cell comparison of classical inspection tools, without a reference image. | none |
| **Two-exit network** (`hydef/model.py`) | A fine stream that is never downsampled, and a context stream that starts from a space-to-depth step (no value is dropped) and ends in a coarse exit: one "defect here?" answer per 4 x 4 cell. 0.69 M parameters. | yes |
| **Size-aware loss** (`hydef/loss.py`) | Focal + Dice, with defect pixels weighted by `sqrt(64 / area)` and a term in which every defect counts once, whatever its area. | yes |
| **Defect-adaptive stride** (`hydef/infer.py`) | The cheap coarse exit runs on the whole frame; the full-resolution fine stream runs only in boxes around suspicious cells. Inside the boxes the result is identical to the dense result (unit-tested). | none |

The stride of the fine stream follows one rule: **stride <= smallest defect side / 2**. `min_defect_px: 2` in the config gives stride 1.

Two networks are provided:

- **HyDef** (default, `pretrained/hydef.pt`): the two-exit network. Small, and the only one that supports the adaptive mode.
- **HyDef-U** (`--backbone unet`, `pretrained/hydef_u.pt`): the same prior and loss on a U-Net backbone. The most accurate variant in the measurements below; it runs densely on every pixel.

## Measured results (synthetic benchmark)

Test split: 600 tiles of six pattern families, 906 labelled defects, 48 % of them at most 16 pixels in area. Every network was trained from scratch with the same data and schedule (3000 iterations, CPU only). A defect is *detected* when a predicted blob touches it and is not oversized; *escape* is the share of defects missed; *overkill* is the share of defect-free tiles rejected. Thresholds were chosen on the validation split.

| Method | Finest stride | F1 | Escape % | Escape, tiny defects % | False alarms / tile | Overkill % | IoU |
|---|---|---|---|---|---|---|---|
| Cell-to-cell reference (prior alone) | - | 0.177 | 56.5 | 62.0 | 6.15 | 23.6 | 0.114 |
| DeepLabV3+ (ResNet-18) | 4 | 0.376 | 70.9 | 83.9 | 0.41 | 15.3 | 0.034 |
| FPN (ResNet-18) | 4 | 0.593 | 52.4 | 77.6 | 0.20 | 14.6 | 0.322 |
| SegFormer-B0 | 4 | 0.424 | 68.8 | 88.5 | 0.27 | 16.6 | 0.285 |
| U-Net (ResNet-18 encoder) | 2 | 0.604 | 52.2 | 69.4 | 0.18 | 3.8 | 0.340 |
| U-Net | 1 | 0.701 | 42.7 | 59.2 | 0.10 | 1.9 | 0.386 |
| U-Net++ | 1 | 0.602 | 52.4 | 66.4 | 0.17 | 3.2 | 0.311 |
| **HyDef (ours, two-exit network)** | 1 | **0.793** | **32.5** | **38.7** | 0.06 | 6.4 | 0.353 |
| **HyDef-U (ours, U-Net backbone)** | 1 | **0.849** | **21.7** | **28.3** | 0.11 | 9.6 | 0.493 |

What the measurements show:

- **Both HyDef variants miss fewer defects than every conventional network trained the same way.** HyDef-U (U-Net backbone with the HyDef prior and loss) misses 21.7 % of the defects, the two-exit HyDef 32.5 %, the best conventional network (U-Net) 42.7 %. For defects of at most 16 pixels: 28.3 %, 38.7 % and 59.2 %.
- **Most of the gain comes from the classical prior.** Without it the two-exit network misses 52.4 % of the defects.
- **Unseen patterns.** On two pattern families never used in training, the image-only networks fail (U-Net: 16.3 false alarms per tile). HyDef misses 40.2 % at 0.05 false alarms per tile, HyDef-U 20.3 % at 0.65.
- **Three times longer training (9000 iterations)** lowers the escape rate to 22.3 % (HyDef), 14.3 % (HyDef-U) and 28.0 % (U-Net). No training curve had flattened when training stopped.
- **Adaptive inference** runs the full-resolution stream on 15 to 40 % of the pixels, depending on the training run, and raises the escape rate by at most 0.9 points. On one CPU thread the network takes 32 ms per 256 x 256 tile instead of 59 ms.
- **Three runs** of the two-exit HyDef with different seeds: 26.7 +- 5.0 % escape, F1 0.811 +- 0.016. The table shows seed 0. The other networks were trained once.
- **The shipped models** are the 9000-iteration ones: `pretrained/hydef.pt` (22.3 % escape, 0.04 false alarms per tile) and `pretrained/hydef_u.pt` (14.3 %, 0.08).

Where HyDef is **not** better, stated plainly:

- Given the same prior and loss, U-Net is more accurate than the two-exit network (21.7 % against 32.5 % escape). The two-exit network is 2.8 times smaller and is the only one that supports the adaptive mode; choose by what matters more.
- At its own threshold U-Net rejects fewer defect-free tiles than HyDef (1.9 % against 6.4 % overkill) while missing more defects, and its masks have a higher IoU at that threshold (0.386 against 0.353). Over all thresholds HyDef has the higher best IoU and average precision.
- In the stride study, a fine stride of 2 was as accurate as a stride of 1 at this training budget; strides 4 and 8 were clearly worse. The size-aware loss finds more tiny defects and fewer medium ones than the plain loss: an exchange, not a gain in every size class.

The comparison networks were trained and measured with the same protocol to obtain this table. Their code is not part of this repository; the repository contains HyDef only. Full tables are in [`docs/RESULTS.md`](docs/RESULTS.md).

![Escape rate against false alarms](docs/curves.png)

## Install

```bash
git clone https://github.com/drsaqibbhatti/Semiconductor-Small-Defect-Segmentation-HyDef.git
cd Semiconductor-Small-Defect-Segmentation-HyDef
pip install -e .          # numpy, scipy, opencv, torch, pyyaml
pytest -q                 # 21 tests, a few seconds
```

## Quick start

```bash
# 1. look at the trained model on fresh synthetic tiles (writes demo/demo.png)
hydef demo --weights pretrained/hydef.pt

# 2. make the dataset (about 1 minute; add --png to also write viewable PNG files)
hydef gen-data --out data/semi

# 3. evaluate the trained model: escape, overkill, false alarms, IoU, per family / type / size
hydef eval --data data/semi --weights pretrained/hydef.pt

# 4. train from scratch (about 18 minutes on two CPU threads for 3000 iterations; much faster on a GPU)
hydef train --data data/semi --out runs/hydef --config configs/default.yaml

#    HyDef-U (U-Net backbone, most accurate in the paper):
hydef train --data data/semi --out runs/hydef_u --backbone unet

# 5. segment your own grayscale images (PNG, 8 bit)
hydef predict --weights pretrained/hydef.pt --input path/to/images --out out
```

`hydef train --config configs/smoke.yaml` is a two-minute run that only checks that everything works.

## Use from Python

```python
import cv2
from hydef.api import HyDef

det = HyDef.load("pretrained/hydef.pt")
image = cv2.imread("tile.png", cv2.IMREAD_GRAYSCALE)        # uint8, any size
result = det.predict(image)                                  # adaptive mode by default

result.mask        # bool [H, W]
result.prob        # float [H, W]
result.defects     # [{"bbox": (x0, y0, x1, y1), "area": ..., "score": ...}, ...]
result.reject      # True when any defect was found
result.info        # noise level, repetition lags found, share of pixels given to the fine stream
```

The pretrained model was trained on the synthetic families only. On real images it has to be retrained: put your tiles and instance masks in the layout that `hydef/synth/dataset.py` writes (`tiles.npz` with `images` and `labels`, and `meta.json`) and run `hydef train`.

## The synthetic data

![Pattern families](docs/dataset.png)

Eight pattern families (six for training, two held out), eleven defect types, three imaging styles, shot and read noise. Geometric defects (bridge, open, mouse bite, spur, pinhole, island, missing or undersized element) edit the layout before imaging; particles, scratches and stains are added to the image. The label of a defect is its footprint at half maximum. A defect is kept only if it can be detected in principle (matched-filter SNR of at least 8 and a contrast of at least six times the surface texture).

## Repository layout

```
hydef/
  synth/         synthetic pattern families, defects, dataset writer
  prior.py       pattern-reference prior (classical, no training)
  model.py       HyDef-Net (stem, context stream, coarse exit, fine stream, fine exit), the U-Net backbone of HyDef-U, stride rule
  loss.py        focal + Dice base loss and the size-aware loss
  data.py        tiles in memory, cached prior, crop sampler
  train.py       training loop
  infer.py       dense and defect-adaptive inference
  metrics.py     escape, overkill, false alarms, IoU, per-size / family / type break-down
  evaluate.py    threshold selection on validation, full report
  api.py         HyDef.load(...).predict(image)
  cli.py         hydef gen-data | train | eval | predict | demo
configs/         default.yaml (the paper setting), smoke.yaml
pretrained/      hydef.pt (two-exit network) and hydef_u.pt (U-Net backbone), both trained on the synthetic benchmark
tests/           21 unit tests
docs/            figures and the full result tables
```

## Limits

- **Synthetic data only.** Nothing here has been confirmed on real tool images. Retrain and re-measure on your own data before relying on any number.
- **Short training on a CPU.** 3000 iterations (9000 in one check), from scratch, no pre-trained weights. The comparison networks may improve more than HyDef with longer training, pre-training or more width.
- **One run per comparison method**; three runs for the two-exit HyDef.
- **The prior needs repetition.** On patterns that do not repeat (random routing) it gives little, and a die-to-die reference is not implemented.
- **The prior is not free**: about 12 ms per 256 x 256 tile in this NumPy/OpenCV implementation.
- **The pretrained models know only the synthetic families.**

## Citation

```
D. M. S. Bhatti, "HyDef: Hybrid Defect-Aware Segmentation of Small Defects in Semiconductor Inspection Images,
With a Stride Set by the Defect Size," manuscript, 2026.
```

## Licence

See `LICENSE`. Replace it with the licence of your choice before publishing.
