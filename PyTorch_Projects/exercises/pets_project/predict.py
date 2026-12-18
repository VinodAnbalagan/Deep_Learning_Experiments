# Predict the breed of one or more images from a saved checkpoint.
#
#     python predict.py path/to/image.jpg [more.jpg ...] --checkpoint ../../checkpoints/pets_script.pt
import argparse

import torch
import torch.nn.functional as F
from PIL import Image

from data import eval_transform
from model import build_model

# Write load_predictor(checkpoint_path) -> (model, transform, class_names):
# load on CPU with weights_only=True, build_model(..., pretrained=False), load weights, eval(),
# transform = eval_transform(saved image_size, saved mean, saved std).

# Write predict(image_path, model, transform, class_names, k=3) -> list of (breed, probability).

# Write main(): argparse with positional "images" (nargs="+") and --checkpoint
# (default "../../checkpoints/pets_script.pt"); load the predictor once, print the top 3 for each image.

if __name__ == "__main__":
    main()
