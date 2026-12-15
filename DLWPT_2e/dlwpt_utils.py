"""
Small helpers shared by every notebook in this course.

Each notebook starts with:

    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))   # the DLWPT_2e/ folder
    from dlwpt_utils import *

so notebooks in exercises/part1/ and solutions/part1/ both find this file.
"""
from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

COURSE_DIR = Path(__file__).resolve().parent

# Flags read by the notebooks.
#   DLWPT_FAST=1     shrink epochs / dataset sizes (used for smoke tests; leave unset when studying)
#   DLWPT_SKIP_HF=1  skip the Hugging Face demos (transformers / diffusers downloads)
FAST = os.environ.get("DLWPT_FAST") == "1"
SKIP_HF = os.environ.get("DLWPT_SKIP_HF") == "1"

# Big downloads we do NOT commit (CIFAR-10, checkpoints, TensorBoard runs). Listed in .gitignore.
DATA_UNV = COURSE_DIR / "data-unversioned"
DATA_UNV.mkdir(exist_ok=True)

REF_REPO_URL = "https://github.com/deep-learning-with-pytorch/dlwpt-code-2e.git"


def find_book_data() -> Path:
    """Locate the `data/` folder of the book's reference repo (dlwpt-code-2e).

    Search order:
      1. the DLWPT_DATA environment variable
      2. a `dlwpt-code-2e/data` folder next to this repo or one/two levels up
         (e.g. ~/Skills/Pytorch/dlwpt-code-2e when this repo is ~/Skills/Pytorch/Deep_Learning_Experiments)
      3. otherwise: shallow-clone the reference repo into data-unversioned/ (≈ 240 MB, once)
    """
    env = os.environ.get("DLWPT_DATA")
    if env and Path(env).is_dir():
        return Path(env)
    for up in [COURSE_DIR.parent, COURSE_DIR.parent.parent, COURSE_DIR.parent.parent.parent]:
        for name in ("dlwpt-code-2e", "dlwpt-code-2e-main"):
            cand = up / name / "data"
            if cand.is_dir():
                return cand
    target = DATA_UNV / "dlwpt-code-2e"
    if not (target / "data").is_dir():
        print(f"Book data not found; cloning {REF_REPO_URL} into {target} (one time) ...")
        subprocess.run(["git", "clone", "--depth", "1", REF_REPO_URL, str(target)], check=True)
    return target / "data"


def get_device(prefer_mps: bool = True) -> torch.device:
    """cuda (NVIDIA / RunPod) > mps (Apple Silicon) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if prefer_mps and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 0) -> None:
    """Seed Python, NumPy and PyTorch (CPU + all GPUs) so runs are repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds cuda and mps


def count_params(model: torch.nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


__all__ = ["COURSE_DIR", "FAST", "SKIP_HF", "DATA_UNV", "find_book_data", "get_device",
           "seed_everything", "count_params"]
