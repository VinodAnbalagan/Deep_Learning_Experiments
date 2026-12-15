# %% [markdown]
# # 07 · Telling birds from airplanes: learning from images
# **Book chapter 7** · 💻 laptop (CPU ≈ a few minutes per run) · ⏱ ~3 h
#
# First real dataset: **CIFAR-10**, 60 000 tiny 32×32 colour images in 10 classes. The book narrows it to two
# classes, **airplane vs bird**, and builds a fully connected classifier. Along the way you meet the data
# pipeline you will use forever: `Dataset` → `transforms` → `DataLoader`, plus the right loss for classification.
#
# | Part | Topic | |
# |---|---|---|
# | 7.1 | `torchvision.datasets.CIFAR10`, the `Dataset` protocol | 📖 |
# | 7.2 | Transforms: `ToTensor`, computing mean/std, `Normalize` | 📖 |
# | 7.3 | Building CIFAR-2; a fully connected model | 📖 |
# | 7.4 | Outputs as probabilities: softmax | 📖 |
# | 7.5 | The loss for classification: NLL, LogSoftmax, CrossEntropy | 📖 |
# | 7.6 | Training: per-sample, then mini-batches with `DataLoader` | 📖 |
# | 7.7 | Validation accuracy, a bigger model, counting parameters | 📖 |
# | 7.8 | The limits of fully connected layers | 📖 |
# | 7.9 | ★ Write your own `Dataset`; `random_split`; DataLoader knobs | ★ |
# | 7.10 | ★ `transforms.v2` and data augmentation | ★ |
# | 7.11 | ★ Confusion matrix, precision/recall; class imbalance with `WeightedRandomSampler` | ★ |
# | Challenge | Does the MLP survive a 3-pixel shift? | ★ |

# %%
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from torchvision import datasets, transforms
torch.set_printoptions(edgeitems=2, linewidth=75)
seed_everything(123)
device = get_device()
data_path = DATA_UNV / "cifar"
class_names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
print(device)

# %% [markdown]
# ## 7.1 The dataset 📖
# A PyTorch `Dataset` is anything with `__len__` and `__getitem__`. That's the whole contract. `CIFAR10`
# downloads the files once (170 MB) and returns `(PIL image, label)` pairs.

# %%
# TODO-BEGIN
# TODO: cifar10 = datasets.CIFAR10(data_path, train=True, download=True); cifar10_val = (... train=False ...).
#   Print type(cifar10).__mro__ (it IS a torch Dataset), len(cifar10), and cifar10[99] with its class name.
#   Show a grid of 2 examples per class (use the PIL images directly with plt.imshow).
cifar10 = datasets.CIFAR10(data_path, train=True, download=True)
cifar10_val = datasets.CIFAR10(data_path, train=False, download=True)
print(type(cifar10).__mro__)
print(len(cifar10), len(cifar10_val))
img, label = cifar10[99]
print(img, label, class_names[label])
fig, axes = plt.subplots(2, 10, figsize=(15, 3.5))
targets = np.array(cifar10.targets)
for c in range(10):
    for r, i in enumerate(np.where(targets == c)[0][:2]):
        axes[r, c].imshow(cifar10[i][0]); axes[r, c].axis("off")
    axes[0, c].set_title(class_names[c], fontsize=9)
plt.show()
#STUB cifar10 = cifar10_val = None
# TODO-END

# %% [markdown]
# ## 7.2 Transforms 📖
# `ToTensor()` converts a PIL image (H×W×C, uint8 0–255) into a float tensor C×H×W in [0, 1]. To plot a tensor,
# permute back to H×W×C.
#
# Then normalise each channel to mean 0 / std 1, with stats computed on the **training set**. The book stacks all
# 50 000 images into one tensor `3 × 32 × 32 × 50000` (≈ 600 MB) and reduces over everything but the channel.

# %%
# TODO-BEGIN
# TODO: print the public names in dir(transforms) (skip those starting with '_').
#   to_tensor = transforms.ToTensor(); img_t = to_tensor(img); print shape, dtype, min, max; show it with permute.
#   tensor_cifar10 = CIFAR10(..., transform=transforms.ToTensor()). imgs = torch.stack([img for img, _ in tensor_cifar10], dim=3).
#   mean = imgs.view(3, -1).mean(dim=1); std = imgs.view(3, -1).std(dim=1). Print both.
print([n for n in dir(transforms) if not n.startswith("_")])
img_t = transforms.ToTensor()(img)
print(img_t.shape, img_t.dtype, img_t.min(), img_t.max())
plt.imshow(img_t.permute(1, 2, 0)); plt.show()
tensor_cifar10 = datasets.CIFAR10(data_path, train=True, download=False, transform=transforms.ToTensor())
imgs = torch.stack([img_t for img_t, _ in tensor_cifar10], dim=3)
print(imgs.shape)
mean = imgs.view(3, -1).mean(dim=1)
std = imgs.view(3, -1).std(dim=1)
print(mean, std)
del imgs
#STUB mean, std = torch.tensor([0.4915, 0.4823, 0.4468]), torch.tensor([0.2470, 0.2435, 0.2616])
# TODO-END

# %%
# TODO-BEGIN
# TODO: build transformed_cifar10 and transformed_cifar10_val with Compose([ToTensor(), Normalize(mean, std)]).
#   (Use the TRAIN mean/std for the val set too.) Show transformed_cifar10[99]: why does it look strange?
norm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
transformed_cifar10 = datasets.CIFAR10(data_path, train=True, download=False, transform=norm_tf)
transformed_cifar10_val = datasets.CIFAR10(data_path, train=False, download=False, transform=norm_tf)
img_t, _ = transformed_cifar10[99]
plt.imshow(img_t.permute(1, 2, 0).clamp(0, 1)); plt.title("normalised: values outside [0,1] get clipped"); plt.show()
# TODO-END

# %% [markdown]
# ## 7.3 CIFAR-2 and a fully connected model 📖
# Keep only airplanes (label 0) and birds (label 2), relabelled to 0 and 1. The book uses a plain list of
# `(tensor, label)` pairs: a list already satisfies the Dataset contract.
#
# The model flattens each 3×32×32 image into a 3 072-vector: `Linear(3072, 512) → Tanh → Linear(512, 2)`.

# %%
# TODO-BEGIN
# TODO: label_map = {0: 0, 2: 1}; class_names2 = ['airplane', 'bird'].
#   cifar2 = [(img, label_map[label]) for img, label in transformed_cifar10 if label in [0, 2]]; same for cifar2_val.
#   If FAST, keep only the first 2000 / 500. Print lengths.
label_map = {0: 0, 2: 1}
class_names2 = ["airplane", "bird"]
cifar2 = [(img, label_map[label]) for img, label in transformed_cifar10 if label in [0, 2]]
cifar2_val = [(img, label_map[label]) for img, label in transformed_cifar10_val if label in [0, 2]]
if FAST:
    cifar2, cifar2_val = cifar2[:2000], cifar2_val[:500]
print(len(cifar2), len(cifar2_val))
#STUB cifar2 = cifar2_val = []
# TODO-END

# %% [markdown]
# ## 7.4 Softmax 📖
# We want the outputs to read as probabilities: positive and summing to 1. Softmax does that, and it is
# **monotone** (bigger logit → bigger probability), so it keeps the ranking.
#
# ★ Numerical stability: `exp(1000)` overflows to `inf`. Since softmax(x) = softmax(x − c) for any constant c,
# implementations subtract `max(x)` first.

# %%
# TODO-BEGIN
# TODO: write softmax(x) = exp(x)/exp(x).sum(); apply to [1., 2., 3.] and check the sum is 1.
#   Compare with nn.Softmax(dim=1) on a 2x3 batch. Show your naive version gives nan on [1000., 1001.] and a
#   stable version (subtract the max) does not.
def softmax(x):
    return torch.exp(x) / torch.exp(x).sum()

x = torch.tensor([1.0, 2.0, 3.0])
print(softmax(x), softmax(x).sum())
print(nn.Softmax(dim=1)(torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])))
big = torch.tensor([1000.0, 1001.0])
stable = lambda x: torch.exp(x - x.max()) / torch.exp(x - x.max()).sum()
print("naive:", softmax(big), " stable:", stable(big))
# TODO-END

# %% [markdown]
# ## 7.5 A loss for classification 📖
# MSE between probabilities and one-hot targets is a poor loss: once the right class wins, the gradient flattens
# even if the probability is only 0.6. What we want: **push up the probability of the correct class**, with a
# strong push when it is low. That is the **negative log-likelihood**: `−log p(correct)`. At p = 1 the loss is 0;
# as p → 0 the loss → ∞.
#
# In PyTorch: `nn.LogSoftmax` + `nn.NLLLoss` = `nn.CrossEntropyLoss` (which takes raw logits). Prefer
# CrossEntropy: computing log-softmax in one go is more numerically stable than log(softmax(x)).

# %%
# TODO-BEGIN
# TODO: model = Sequential(Linear(3072, 512), Tanh(), Linear(512, 2), LogSoftmax(dim=1)).
#   img, label = cifar2[0]; out = model(img.view(-1).unsqueeze(0)); loss = nn.NLLLoss()(out, torch.tensor([label])).
#   Show that nn.CrossEntropyLoss on the logits (model without the last layer, i.e. model[:-1]) gives the same value.
model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.LogSoftmax(dim=1))
img, label = cifar2[0]
out = model(img.view(-1).unsqueeze(0))
print(out, nn.NLLLoss()(out, torch.tensor([label])))
logits = model[:-1](img.view(-1).unsqueeze(0))
print(nn.CrossEntropyLoss()(logits, torch.tensor([label])))
# TODO-END

# %% [markdown]
# ## 7.6 Training 📖
# The book first updates after **every single sample** (pure SGD), then switches to **mini-batches**: average
# the loss over 64 samples, then step. Mini-batches give a less noisy gradient, and the hardware processes 64
# images in parallel nearly as fast as one.
#
# `DataLoader(dataset, batch_size=64, shuffle=True)` handles batching and reshuffles each epoch. Shuffling matters:
# without it, the network sees the same order every epoch and can learn the order.

# %%
# TODO-BEGIN
# TODO: per-sample training for 1 epoch (FAST: first 500 samples): for img, label in cifar2: out = model(img.view(-1).unsqueeze(0));
#   NLL loss; zero_grad; backward; step (SGD lr=1e-2). Print the last loss and the elapsed time.
model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.LogSoftmax(dim=1))
optimizer = optim.SGD(model.parameters(), lr=1e-2)
loss_fn = nn.NLLLoss()
t0 = time.time()
for img, label in cifar2[:500] if FAST else cifar2:
    out = model(img.view(-1).unsqueeze(0))
    loss = loss_fn(out, torch.tensor([label]))
    optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"per-sample epoch: loss {loss.item():.3f}, {time.time() - t0:.1f}s")
# TODO-END

# %%
# TODO-BEGIN
# TODO: train_loader = DataLoader(cifar2, batch_size=64, shuffle=True). Train a fresh model for n_epochs
#   (100 in the book; use 20 here, 2 if FAST) with mini-batches: imgs.view(batch_size, -1). Print epoch loss.
#   Use `device` (move model and batches). Time it.
train_loader = DataLoader(cifar2, batch_size=64, shuffle=True)
model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2), nn.LogSoftmax(dim=1)).to(device)
optimizer = optim.SGD(model.parameters(), lr=1e-2)
n_epochs = 2 if FAST else 20
t0 = time.time()
for epoch in range(n_epochs):
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        loss = loss_fn(model(imgs.view(imgs.shape[0], -1)), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"Epoch {epoch}, Loss {loss.item():.4f}")
print(f"{time.time() - t0:.1f}s")
# TODO-END

# %% [markdown]
# ## 7.7 How good is it? 📖

# %%
# TODO-BEGIN
# TODO: write accuracy(model, dataset) using a DataLoader(batch_size=64, shuffle=False), torch.no_grad(),
#   argmax over dim 1. Print train and val accuracy. (The book sees ~100% train vs ~80% val: overfitting.)
def accuracy(model, dataset, flatten=True):
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    correct = total = 0
    model.eval()
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            x = imgs.view(imgs.shape[0], -1) if flatten else imgs
            correct += (model(x).argmax(1) == labels).sum().item(); total += labels.shape[0]
    model.train()
    return correct / total

print(f"train {accuracy(model, cifar2):.3f}  val {accuracy(model, cifar2_val):.3f}")
#STUB def accuracy(model, dataset, flatten=True): ...
# TODO-END

# %% [markdown]
# The book then tries a deeper model `3072→1024→512→128→2` with `CrossEntropyLoss` (no LogSoftmax at the end), and
# counts parameters: a fully connected layer from 3 072 inputs to 1 024 outputs alone has **3.1 million** weights.

# %%
# TODO-BEGIN
# TODO: model = Sequential(Linear(3072,1024), Tanh(), Linear(1024,512), Tanh(), Linear(512,128), Tanh(), Linear(128,2)).
#   Train with CrossEntropyLoss, SGD lr=1e-2, same epochs. Print train/val accuracy.
#   Print the parameter count of this model and of the first one (3072→512→2), and of a single Linear(3072, 1024).
model = nn.Sequential(nn.Linear(3072, 1024), nn.Tanh(), nn.Linear(1024, 512), nn.Tanh(),
                      nn.Linear(512, 128), nn.Tanh(), nn.Linear(128, 2)).to(device)
optimizer = optim.SGD(model.parameters(), lr=1e-2)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(n_epochs):
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        loss = loss_fn(model(imgs.view(imgs.shape[0], -1)), labels)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
print(f"deep MLP: train {accuracy(model, cifar2):.3f}  val {accuracy(model, cifar2_val):.3f}")
first_model = nn.Sequential(nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2))
print(f"params: deep {count_params(model):,}  first {count_params(first_model):,}  "
      f"Linear(3072,1024) {count_params(nn.Linear(3072, 1024)):,}")
mlp = model
# TODO-END

# %% [markdown]
# ## 7.8 The limits of going fully connected 📖
# A fully connected layer treats every pixel as an unrelated input. It has no idea that pixel (5,5) is next to
# (5,6), and a bird in the top-left corner and a bird in the bottom-right are, to it, *completely different
# inputs*. It must learn every position separately: no **translation invariance**, and millions of parameters.
# Chapter 8's convolutions fix both. The challenge below measures the problem.

# %% [markdown]
# ## 7.9 ★ Your own `Dataset`
# Real projects rarely fit `torchvision.datasets`. Write a class with `__len__` / `__getitem__` that reads lazily
# (load in `__getitem__`, not in `__init__`, so memory stays small). Then:
# - `random_split(ds, [n1, n2], generator=...)` → reproducible train/val split
# - `Subset(ds, indices)` → a view on some indices
# - DataLoader knobs: `num_workers` (parallel loading processes; on macOS notebooks keep 0 or use
#   `persistent_workers=True` in scripts), `pin_memory=True` (faster CPU→CUDA copies), `drop_last=True` (no tiny
#   final batch, matters for BatchNorm), `collate_fn` (how a list of samples becomes a batch)

# %%
# TODO-BEGIN
# TODO: class Cifar2(Dataset): __init__(base_dataset, keep=(0, 2)) stores only the INDICES whose label is in keep
#   and a label map; __getitem__ fetches from the base dataset lazily and remaps the label.
#   Build Cifar2(transformed_cifar10), split it 90/10 with random_split + a seeded Generator.
#   Write a collate_fn that returns (imgs flattened to [B, 3072], labels) and use it in a DataLoader;
#   print one batch's shapes.
class Cifar2(Dataset):
    def __init__(self, base, keep=(0, 2)):
        self.base = base
        self.map = {c: i for i, c in enumerate(keep)}
        self.idx = [i for i, t in enumerate(base.targets) if t in self.map]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img, label = self.base[self.idx[i]]
        return img, self.map[label]

ds = Cifar2(transformed_cifar10)
tr_ds, va_ds = random_split(ds, [0.9, 0.1], generator=torch.Generator().manual_seed(0))
print(len(ds), len(tr_ds), len(va_ds))

def flatten_collate(batch):
    imgs, labels = zip(*batch)
    return torch.stack(imgs).flatten(1), torch.tensor(labels)

xb, yb = next(iter(DataLoader(tr_ds, batch_size=32, shuffle=True, collate_fn=flatten_collate)))
print(xb.shape, yb.shape, yb[:10])
# TODO-END

# %% [markdown]
# ## 7.10 ★ `transforms.v2` and augmentation
# `torchvision.transforms.v2` is the current API: works on tensors and PIL, handles boxes/masks for detection
# (your CV course uses it). **Augmentation** = random, label-preserving changes at training time (flips, crops,
# colour jitter). The model never sees the exact same image twice, which is a cheap, strong regulariser.
# Augment the **training** set only.

# %%
# TODO-BEGIN
# TODO: from torchvision.transforms import v2. train_tf = v2.Compose([v2.ToImage(), v2.RandomHorizontalFlip(),
#   v2.RandomCrop(32, padding=4), v2.ColorJitter(0.2, 0.2, 0.2), v2.ToDtype(torch.float32, scale=True),
#   v2.Normalize(mean.tolist(), std.tolist())]).
#   Apply it 8 times to the same PIL image cifar10[99][0] and show the results (un-normalise for display).
from torchvision.transforms import v2
train_tf = v2.Compose([v2.ToImage(), v2.RandomHorizontalFlip(), v2.RandomCrop(32, padding=4),
                       v2.ColorJitter(0.2, 0.2, 0.2), v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize(mean.tolist(), std.tolist())])
pil = cifar10[99][0]
fig, axes = plt.subplots(1, 8, figsize=(14, 2))
for a in axes:
    t = train_tf(pil) * std[:, None, None] + mean[:, None, None]
    a.imshow(t.permute(1, 2, 0).clamp(0, 1)); a.axis("off")
plt.show()
# TODO-END

# %% [markdown]
# ## 7.11 ★ Beyond accuracy: confusion matrix and imbalance
# Accuracy hides *which* mistakes you make. A **confusion matrix** `C[true, pred]` shows them. From it:
# precision = TP / (TP + FP) ("when I say bird, how often am I right?"), recall = TP / (TP + FN) ("of all birds,
# how many did I find?").
#
# With imbalanced classes (say 95% airplanes), a model can score 95% by always saying "airplane".
# `WeightedRandomSampler` draws rare classes more often so each batch is balanced.

# %%
# TODO-BEGIN
# TODO: compute the 2x2 confusion matrix of `mlp` on cifar2_val (index with C[y, pred] += 1 or torch.bincount(2*y+pred)).
#   Print precision and recall for "bird".
#   Imbalance: make an imbalanced list keeping all airplanes and only 5% of birds from cifar2. Build per-sample weights
#   = 1 / class_count[label]; WeightedRandomSampler(weights, num_samples=len(list), replacement=True).
#   Draw 20 batches and print the fraction of birds with and without the sampler.
mlp.eval()
ys, ps = [], []
with torch.no_grad():
    for imgs, labels in DataLoader(cifar2_val, batch_size=256):
        ps.append(mlp(imgs.to(device).flatten(1)).argmax(1).cpu()); ys.append(labels)
y, p = torch.cat(ys), torch.cat(ps)
C = torch.bincount(2 * y + p, minlength=4).view(2, 2)
print("confusion [true, pred]:\n", C)
tp, fp, fn = C[1, 1].item(), C[0, 1].item(), C[1, 0].item()
print(f"bird precision {tp / max(tp + fp, 1):.3f}  recall {tp / max(tp + fn, 1):.3f}")

from torch.utils.data import WeightedRandomSampler
rng = np.random.default_rng(0)
imb = [s for s in cifar2 if s[1] == 0 or rng.random() < 0.05]
labels_imb = torch.tensor([s[1] for s in imb])
counts = torch.bincount(labels_imb)
weights = 1.0 / counts[labels_imb].float()
sampler = WeightedRandomSampler(weights, num_samples=len(imb), replacement=True)
for name, dl in [("plain", DataLoader(imb, batch_size=64, shuffle=True)), ("weighted", DataLoader(imb, batch_size=64, sampler=sampler))]:
    fr = [b[1].float().mean().item() for _, b in zip(range(20), dl)]
    print(f"{name:9s} bird fraction per batch ≈ {np.mean(fr):.3f}")
# TODO-END

# %% [markdown]
# ## Challenge: does the MLP survive a 3-pixel shift? ★
# **Hypothesis:** shifting validation images by 3 pixels (with `torch.roll` along width) drops the fully
# connected model's validation accuracy by **more than 5 points**, because it has no translation invariance.
#
# **Experiment:** evaluate the deep MLP from 7.7 on `cifar2_val` shifted by 0, 1, 2, 3, 4 pixels. As a control,
# also measure a horizontal *flip* (a change a human would also ignore).
#
# **Failure criterion:** reject if accuracy at a 3-pixel shift is within 5 points of the unshifted accuracy.
#
# Keep the number: you will run the same test on a CNN in chapter 8. (Your CV course found that CNN shift-robustness
# mostly comes from global pooling. See whether the book's CNN, which has no global pooling, agrees.)

# %%
# TODO-BEGIN
# TODO: def shifted(ds, k): return [(torch.roll(img, shifts=k, dims=2), l) for img, l in ds].
#   For k in 0..4 print accuracy(mlp, shifted(cifar2_val, k)). Also accuracy on flipped images (img.flip(2)).
#   Print whether the hypothesis survived and store results in mlp_shift_acc (dict) for later.
def shifted(ds, k):
    return [(torch.roll(img, shifts=k, dims=2), l) for img, l in ds]

mlp_shift_acc = {k: accuracy(mlp, shifted(cifar2_val, k)) for k in range(5)}
for k, a in mlp_shift_acc.items():
    print(f"shift {k}px: {a:.3f}")
print(f"flip: {accuracy(mlp, [(img.flip(2), l) for img, l in cifar2_val]):.3f}")
print("hypothesis survived:", mlp_shift_acc[0] - mlp_shift_acc[3] > 0.05)
# TODO-END
