# Train the Pets classifier.
#
#     python train.py --data ../../data --epochs-head 2 --epochs-full 4
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn

from data import MEAN, STD, make_loaders
from model import build_model, set_backbone_trainable

# Write parse_args() with argparse. Arguments (with defaults):
#   --data (str, "../../data"), --out (str, "../../checkpoints/pets_script.pt"), --image-size (160),
#   --batch-size (64), --epochs-head (2), --epochs-full (4), --lr-head (1e-3), --lr-full (1e-4),
#   --val-fraction (0.1), --seed (0), --workers (4)

# Write get_device(): cuda, then mps, then cpu.

# Write run_epoch(model, loader, loss_fn, device, optimizer=None) -> (loss, acc):
# trains when an optimizer is given, otherwise evaluates under no_grad.

# Write main():
#   1. args, seed, device; loaders and class_names from make_loaders
#   2. model = build_model(len(class_names)) on device; loss with label smoothing 0.1
#   3. stages: [("head", epochs_head, lr_head, backbone frozen), ("full", epochs_full, lr_full, backbone trainable)]
#      for each: set_backbone_trainable, AdamW over trainable params, cosine schedule per epoch, train the epochs
#   4. whenever val accuracy is the best so far, save {"model", "class_names", "image_size", "mean", "std"} to args.out
#   5. at the end: load the best weights, print test accuracy

if __name__ == "__main__":
    main()
