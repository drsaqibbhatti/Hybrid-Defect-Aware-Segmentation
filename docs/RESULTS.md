# Measured results

Synthetic benchmark of this repository. Every image is synthetic. All networks were trained from scratch with the same data and schedule
(3000 iterations, 6 crops of 128 x 128, AdamW, CPU only). Thresholds were chosen on the validation split and applied unchanged to the test split.
The comparison methods were trained and measured to obtain these numbers; their code is not part of this repository.

## Test split (600 tiles, six pattern families)

| Method | Finest stride | Params (M) | IoU | F1 | Escape % | Escape tiny % | Escape small % | Escape medium+large % | False alarms / tile | Overkill % |
|---|---|---|---|---|---|---|---|---|---|---|
| White/black top-hat | - | 0.00 | 0.002 | 0.010 | 65.8 | 68.2 | 64.1 | 62.2 | 160.58 | 70.7 |
| Difference of Gaussians | - | 0.00 | 0.001 | 0.007 | 49.9 | 43.3 | 59.0 | 49.0 | 329.81 | 74.5 |
| Cell-to-cell reference (prior alone) | - | 0.00 | 0.114 | 0.177 | 56.5 | 62.0 | 48.6 | 58.0 | 6.15 | 23.6 |
| DeepLabV3+ (ResNet-18) | 4 | 16.60 | 0.034 | 0.376 | 70.9 | 83.9 | 67.5 | 39.2 | 0.41 | 15.3 |
| FPN (ResNet-18) | 4 | 13.04 | 0.322 | 0.593 | 52.4 | 77.6 | 34.0 | 18.2 | 0.20 | 14.6 |
| SegFormer-B0 | 4 | 3.71 | 0.285 | 0.424 | 68.8 | 88.5 | 59.9 | 29.4 | 0.27 | 16.6 |
| U-Net (ResNet-18 encoder) | 2 | 14.32 | 0.340 | 0.604 | 52.2 | 69.4 | 38.3 | 32.2 | 0.18 | 3.8 |
| U-Net | 1 | 1.94 | 0.386 | 0.701 | 42.7 | 59.2 | 28.9 | 24.5 | 0.10 | 1.9 |
| U-Net++ | 1 | 2.29 | 0.311 | 0.602 | 52.4 | 66.4 | 44.1 | 29.4 | 0.17 | 3.2 |
| **HyDef (ours, two-exit network)** | 1 | 0.69 | 0.353 | 0.793 | 32.5 | 38.7 | 30.1 | 18.9 | 0.06 | 6.4 |
| **HyDef-U (ours, U-Net backbone)** | 1 | 1.94 | 0.493 | 0.849 | 21.7 | 28.3 | 17.6 | 11.2 | 0.11 | 9.6 |
| **HyDef, adaptive inference** | 1 | 0.69 | 0.353 | 0.792 | 32.7 | 39.2 | 30.1 | 18.9 | 0.05 | 6.4 |

## Three times longer training (9000 iterations)

| Method | Iterations | IoU | F1 | Escape % | Escape tiny % | False alarms / tile | Overkill % | Escape on unseen families % |
|---|---|---|---|---|---|---|---|---|
| HyDef | 3000 | 0.353 | 0.793 | 32.5 | 38.7 | 0.06 | 6.4 | 40.2 |
| HyDef | 9000 | 0.446 | 0.863 | 22.3 | 30.4 | 0.04 | 5.7 | 31.4 |
| HyDef-U | 3000 | 0.493 | 0.849 | 21.7 | 28.3 | 0.11 | 9.6 | 20.3 |
| HyDef-U | 9000 | 0.639 | 0.900 | 14.3 | 21.7 | 0.08 | 7.6 | 20.9 |
| U-Net | 3000 | 0.386 | 0.701 | 42.7 | 59.2 | 0.10 | 1.9 | 78.0 |
| U-Net | 9000 | 0.513 | 0.807 | 28.0 | 41.2 | 0.11 | 5.7 | 67.9 |

## Ablation and stride study (test split)

| Variant | IoU | F1 | Escape % | Escape tiny % | False alarms / tile | Overkill % |
|---|---|---|---|---|---|---|
| HyDef | 0.353 | 0.793 | 32.5 | 38.7 | 0.06 | 6.4 |
| HyDef, plain loss | 0.494 | 0.763 | 33.1 | 43.8 | 0.17 | 13.4 |
| HyDef, no prior | 0.225 | 0.607 | 52.4 | 59.4 | 0.18 | 5.7 |
| HyDef, fine stride 2 | 0.420 | 0.810 | 25.9 | 31.3 | 0.17 | 14.0 |
| HyDef, fine stride 4 | 0.364 | 0.724 | 34.5 | 46.3 | 0.29 | 18.5 |
| HyDef, fine stride 8 | 0.237 | 0.590 | 51.1 | 70.0 | 0.28 | 27.4 |
| HyDef-U (U-Net backbone with the HyDef prior and loss) | 0.493 | 0.849 | 21.7 | 28.3 | 0.11 | 9.6 |

## Unseen pattern families (200 tiles: hexagonal SEM pillars, diagonal lines)

| Method | IoU | F1 | Escape % | False alarms / tile | Overkill % |
|---|---|---|---|---|---|
| Cell-to-cell reference (prior alone) | 0.395 | 0.469 | 37.8 | 1.58 | 37.5 |
| DeepLabV3+ (ResNet-18) | 0.047 | 0.074 | 87.5 | 3.35 | 43.8 |
| FPN (ResNet-18) | 0.141 | 0.234 | 83.8 | 0.33 | 31.2 |
| SegFormer-B0 | 0.045 | 0.183 | 85.5 | 0.77 | 25.0 |
| U-Net (ResNet-18 encoder) | 0.047 | 0.084 | 83.8 | 4.02 | 10.4 |
| U-Net | 0.037 | 0.041 | 78.0 | 16.28 | 45.8 |
| U-Net++ | 0.032 | 0.160 | 86.8 | 0.76 | 8.3 |
| HyDef (ours, two-exit network) | 0.237 | 0.733 | 40.2 | 0.05 | 2.1 |
| HyDef-U (ours, U-Net backbone) | 0.412 | 0.722 | 20.3 | 0.65 | 18.8 |

## Speed (one CPU thread, 256 x 256 tile)

| Method | Network ms | Prior ms |
|---|---|---|
| DeepLabV3+ (ResNet-18) | 160 | - |
| FPN (ResNet-18) | 121 | - |
| SegFormer-B0 | 90 | - |
| U-Net (ResNet-18 encoder) | 113 | - |
| U-Net | 73 | - |
| U-Net++ | 213 | - |
| HyDef (ours, two-exit network), dense | 59 | 12 |
| HyDef-U (ours, U-Net backbone) | 75 | - |
| HyDef, adaptive (test mix) | 32 | 12 |
| HyDef, adaptive (defect-free tiles) | 35 | 12 |
