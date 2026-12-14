#!/usr/bin/env bash
# Rebuild the dataset of the paper and retrain both HyDef variants (CPU: about 20 minutes each for 3000 iterations).
# All data are synthetic.
set -e
hydef gen-data --out data/semi                                   # 1200 / 240 / 600 / 200 tiles, fixed seed
hydef train --data data/semi --out runs/hydef   --config configs/default.yaml
hydef train --data data/semi --out runs/hydef_u --config configs/default.yaml --backbone unet
hydef eval  --data data/semi --weights runs/hydef/hydef.pt   --out runs/hydef/test.json
hydef eval  --data data/semi --weights runs/hydef_u/hydef.pt --out runs/hydef_u/test.json
hydef eval  --data data/semi --weights runs/hydef/hydef.pt   --split unseen
# the shipped models were trained with --iters 9000
