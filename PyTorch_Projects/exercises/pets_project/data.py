# Data for the Oxford-IIIT Pets project: parse the raw files, split, transform, load.
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# Write download(data_dir): use datasets.OxfordIIITPet(data_dir, split="trainval", download=True) once,
# and return the folder data_dir / "oxford-iiit-pet".

# Write read_split(root, name) -> list of (image_path, class_index) from root / "annotations" / f"{name}.txt".
# Skip blank lines; class index = column 2 minus 1; image = root / "images" / (column 1 + ".jpg").

# Write get_class_names(items) -> list of breed names ordered by class index
# (breed = file stem without the trailing "_number").

# Write split_items(items, val_fraction, seed) -> (train_items, val_items) using a seeded random.Random shuffle.

# Write train_transform(size) and eval_transform(size, mean=MEAN, std=STD) returning v2.Compose pipelines
# (train: RandomResizedCrop(size, scale=(0.5, 1.0)) + flip; eval: Resize(int(size * 1.14)) + CenterCrop(size);
# both end with ToImage, ToDtype(float32, scale=True), Normalize).

# Write class PetsDataset(Dataset): items + transform; __getitem__ opens the image, converts to RGB,
# applies the transform, returns (tensor, label).

# Write make_loaders(data_dir, image_size, batch_size, val_fraction, seed, num_workers)
#   -> (train_loader, val_loader, test_loader, class_names).
# Use persistent_workers=num_workers > 0 so worker processes are not restarted every epoch.
