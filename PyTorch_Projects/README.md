# PyTorch through projects

Nine short projects that take you from tensors to a full train-and-predict pipeline. The goal is
to be able to open a blank file and write PyTorch end to end without help: load data, train,
read the curves, build a transformer and a ViT, use other people's models, and ship a project.

| # | Notebook | You build | Time |
|---|---|---|---|
| 01 | Tensors and autograd | curve fit by hand, then the standard training step | 1 h |
| 02 | Datasets and DataLoaders | a `Dataset` for files + CSV, splits, padding `collate_fn` | 1–1.5 h |
| 03 | Training loop | train / eval, sanity checks, best checkpoint, resume | 1.5 h |
| 04 | Reading training curves | LR too high / too low, overfitting, underfitting, mystery runs | 1.5 h |
| 05 | CNN on CIFAR-10 | augmentation, BatchNorm, OneCycle, confusion matrix, mistakes | 2 h |
| 06 | Transformer from scratch | character-level GPT: attention, blocks, sampling | 2.5 h |
| 07 | ViT from scratch | patch tokens, class token, warmup + cosine, ViT vs CNN | 2 h |
| 08 | Pretrained models | torchvision + timm, foreign checkpoints, `strict=False`, features, safetensors | 1.5–2 h |
| 09 | End-to-end project | raw files → fine-tuned ResNet → `predict()`, then as scripts | 3 h |

## How to use it

- `exercises/` has the explanations and code cells with **step-by-step comments only**. Write the code under the comments.
- `solutions/` has the same notebooks with readable reference code. Look there when stuck, then close it and write it yourself.
- Cells marked as given (imports, downloads, plotting you've already done) are filled in for you in both.
- Notebook 09 ends with `exercises/pets_project/`: four `.py` files (`data.py`, `model.py`, `train.py`, `predict.py`) to write from the comments.

Datasets and weights download into `data/` and checkpoints go to `checkpoints/` (both git-ignored).

## Setup

From the repo root (`Deep_Learning_Experiments/`):

```bash
uv sync
uv run jupyter lab
```

Everything runs on a Mac (`mps`) or CPU. Rough training times on an Apple-silicon Mac: 03 and 04 under
2 minutes each, 05 about 5–10 minutes, 06 a few minutes, 07 about 10–20 minutes, 09 about 5–10 minutes.
