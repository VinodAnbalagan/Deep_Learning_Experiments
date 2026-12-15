# %% [markdown]
# # 00 · Setup and roadmap
# **Deep Learning with PyTorch, 2nd ed.** (Viehmann, Stevens, Antiga, Huang) · a full course built around the book
#
# This folder turns the book's scattered reference notebooks into **one continuous course**: one notebook per
# chapter, each one long enough to be a sitting, plus ★ sections that go beyond the book with things you will
# need as a researcher.
#
# **How to use it**
# 1. Read the chapter in the book.
# 2. Open the matching notebook in `exercises/`. Markdown explains the idea; every code cell is a `TODO`
#    comment telling you what to write. Write it yourself.
# 3. Stuck, or done and want to compare? Open the same notebook in `solutions/`.
# 4. Each chapter ends with a **Challenge** written as *hypothesis → experiment → failure criterion*. Write
#    your prediction down **before** running it. That habit is the difference between tinkering and research.
#
# **Legend**: 📖 = in the book · ★ = beyond the book · 💻 = laptop OK (CPU / Apple `mps`) · 🔶 = GPU (RunPod)
#
# | # | Notebook | Book chapter | ★ Extras |
# |---|---|---|---|
# | 00 | Setup and roadmap | – | device check, data locations |
# | 02 | Pretrained networks | Ch 2 | weights API & `weights.transforms()`, `torch.hub` |
# | 03 | Tensors | Ch 3 | views vs copies, gather/scatter, `einsum`, dtype promotion, memory layout |
# | 04 | Real-world data as tensors | Ch 4 | `torchvision.io`, `nn.Embedding`, pandas → tensor |
# | 05 | The mechanics of learning | Ch 5 | computation graph, `autograd.grad`, custom `autograd.Function`, `torch.func`, schedulers |
# | 06 | Neural networks with `torch.nn` | Ch 6 | Linear from scratch, init, buffers, hooks, `state_dict` |
# | 07 | Datasets & classifying birds vs airplanes | Ch 7 | custom `Dataset`, `collate_fn`, samplers, confusion matrix |
# | 08 | Convolutions | Ch 8 | conv as `unfold`+matmul, augmentation, transfer learning |
# | 09 | ★ Training toolkit | – | reusable Trainer, AMP, `torch.compile`, TensorBoard, checkpoints, LR finder, profiling, debugging recipes |
#
# Part 2 of the book (ch 9–17: attention, diffusion, the CT project, distributed training, deployment)
# gets the same treatment in `part2/`, run on a RunPod GPU.

# %% [markdown]
# ## 1 · Environment
# With `uv` (from the repo root, where `pyproject.toml` lives):
# ```bash
# uv add torch torchvision matplotlib numpy pandas scipy h5py "imageio[ffmpeg]" torchinfo tensorboard tqdm jupyterlab
# uv add transformers diffusers accelerate      # only for the ch 2 model-zoo demos
# uv run jupyter lab
# ```
# Everything in Part 1 runs on a MacBook. Apple Silicon gives you the `mps` device: a GPU backend that is
# usually 3–10× faster than CPU for convolutions, but has a few unsupported ops (PyTorch falls back or errors;
# set `PYTORCH_ENABLE_MPS_FALLBACK=1` if you hit one).

# %%
import sys, pathlib, platform
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import torch, torchvision
print("python      ", platform.python_version())
print("torch       ", torch.__version__)
print("torchvision ", torchvision.__version__)

# %% [markdown]
# ## 2 · Which device do I have? 📖
# The book's first notebook checks that `a + b` works on `cuda`. On a Mac you have `mps` instead. Write
# device-agnostic code from day one: pick a `device` once, then always `.to(device)`.

# %%
# TODO-BEGIN
# TODO: report which accelerators exist: torch.cuda.is_available(), torch.backends.mps.is_available().
#   Then use get_device() from dlwpt_utils to pick one, create two 3x3 tensors of ones ON that device,
#   add them, and print the result and its .device.
print("cuda available:", torch.cuda.is_available())
print("mps available: ", torch.backends.mps.is_available())
device = get_device()
a = torch.ones(3, 3, device=device)
b = torch.ones(3, 3, device=device)
print(a + b, (a + b).device)
#STUB device = torch.device("cpu")
# TODO-END

# %% [markdown]
# ## 3 · Where the data comes from
# | Data | Source | How you get it |
# |---|---|---|
# | Book images, CSVs, CT scan, text, audio, video | `data/` of [dlwpt-code-2e](https://github.com/deep-learning-with-pytorch/dlwpt-code-2e) | You already cloned it. `find_book_data()` looks for it next to this repo, or clones it |
# | MNIST | torchvision (`download=True`) | auto |
# | CIFAR-10 | torchvision (`download=True`, 170 MB) | auto, into `DLWPT_2e/data-unversioned/` (git-ignored) |
# | Pretrained ImageNet weights | torchvision weights API | auto, cached in `~/.cache/torch` |
# | CycleGAN horse→zebra weights | [1st-edition repo](https://github.com/deep-learning-with-pytorch/dlwpt-code/tree/master/data/p1ch2) | auto (ch 2 downloads it) |
# | GPT-2, BLIP, SAM, Stable Diffusion inpainting | Hugging Face Hub | auto, ch 2 optional demos |

# %%
# TODO-BEGIN
# TODO: call find_book_data(), print the path, and list its sub-folders (p1ch2, p1ch3, p1ch4, ...).
#   If it says "cloning", that is fine: it happens once.
BOOK_DATA = find_book_data()
print(BOOK_DATA)
print(sorted(p.name for p in BOOK_DATA.iterdir()))
# TODO-END

# %% [markdown]
# ## 4 · A study plan for two days
# | Block | Notebooks | Rough time |
# |---|---|---|
# | Day 1 morning | 02, 03 | 3–4 h (03 is long: tensors are *the* foundation) |
# | Day 1 afternoon | 04, 05 | 3–4 h |
# | Day 1 evening | 06 | 2 h |
# | Day 2 morning | 07, 08 | 4 h (CIFAR training runs in the background while you read) |
# | Day 2 afternoon | 09 + Part 1 challenge | 3 h |
#
# **Rule of thumb when you are stuck:** print `.shape`, `.dtype`, `.device`. 80% of PyTorch bugs are one of those three.
