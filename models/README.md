# Checkpoints

The source repository does not include trained weights. For the original trained demo, copy these files from the original project into this directory:

- `optimized.pt` — optimized CNN
- `resnet.pt` — ResNet-18 V1
- `resnet_v2.pt` — ResNet-18 V2 (required for the three-model ensemble)

The two-model demo needs only the first two checkpoints. The live demo uses the recorded weights for each ensemble directly; no serialized config is required.

Only load checkpoints you trust. Use the training and evaluation commands in the main README to reproduce experiments. Newly generated checkpoints, histories and reports are written here and ignored by Git. The archived measured results are in `results/reported/`.
