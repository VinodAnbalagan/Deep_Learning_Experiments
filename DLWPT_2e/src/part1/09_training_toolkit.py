# %% [markdown]
# # 09 · ★ The training toolkit (beyond the book)
# 💻 laptop for everything; 🔶 GPU makes the capstone fast · ⏱ ~3 h + capstone training time
#
# The book's Part 1 teaches the *ideas*. This notebook collects the *engineering* that every research codebase
# has and that nobody teaches in one place: the things that decide whether an experiment takes an afternoon or a
# week, and whether you can trust its result.
#
# | Part | Tool | Why you need it |
# |---|---|---|
# | 9.1 | Overfit one batch | the fastest bug detector there is |
# | 9.2 | A reusable `fit()` with history, early stopping, checkpoint & resume | stop rewriting the loop |
# | 9.3 | Learning-rate finder | pick lr in 1 minute instead of 10 runs |
# | 9.4 | Gradient norms and clipping | see training blow up before it does |
# | 9.5 | Mixed precision (`autocast`, `GradScaler`) | ~2× faster, half the memory |
# | 9.6 | `torch.compile` | free speed on CUDA |
# | 9.7 | TensorBoard | look at curves while training |
# | 9.8 | Profiling | find where the time actually goes |
# | 9.9 | Reproducibility | so a result can be re-run |
# | 9.10 | Debugging recipes: NaNs, shapes, silent bugs | |
# | Capstone | CIFAR-10, all 10 classes, ≥ 85% test accuracy | puts Part 1 together |

# %%
import sys, pathlib, time, math, copy, os
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import v2

seed_everything(0)
device = get_device()
CKPT = DATA_UNV / "checkpoints"; CKPT.mkdir(exist_ok=True)
print(device)

# %% [markdown]
# Data: full CIFAR-10 (10 classes), with augmentation on the training split only, and a 45k/5k train/val split.
# The **test set is touched once**, at the very end of the capstone.

# %%
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
train_tf = v2.Compose([v2.ToImage(), v2.RandomCrop(32, padding=4, padding_mode="reflect"), v2.RandomHorizontalFlip(),
                       v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
eval_tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])
root = DATA_UNV / "cifar"
full_train_aug = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
full_train_eval = datasets.CIFAR10(root, train=True, download=True, transform=eval_tf)
test_ds = datasets.CIFAR10(root, train=False, download=True, transform=eval_tf)
perm = torch.randperm(50_000, generator=torch.Generator().manual_seed(0)).tolist()
tr_idx, va_idx = perm[:45_000], perm[45_000:]
if FAST:
    tr_idx, va_idx = tr_idx[:2000], va_idx[:500]
    test_ds = Subset(test_ds, range(500))
train_ds, val_ds = Subset(full_train_aug, tr_idx), Subset(full_train_eval, va_idx)
loader_kw = dict(num_workers=2 if device.type == "cuda" else 0, pin_memory=device.type == "cuda")
train_dl = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=True, **loader_kw)
val_dl = DataLoader(val_ds, batch_size=512, **loader_kw)
test_dl = DataLoader(test_ds, batch_size=512, **loader_kw)
print(len(train_ds), len(val_ds), len(test_ds))

# %% [markdown]
# A compact ResNet ("ResNet-9", from the DAWNBench speed competition): conv-BN-ReLU blocks, two residual
# stages, global max pooling. ~6.5 M parameters; reaches 90%+ on CIFAR-10 in ~20 epochs on a GPU.

# %%
def cbr(c_in, c_out, pool=False):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(cbr(c, c), cbr(c, c))

    def forward(self, x):
        return x + self.body(x)

def resnet9(n_classes=10, w=64):
    return nn.Sequential(
        cbr(3, w), cbr(w, 2 * w, pool=True), Residual(2 * w),
        cbr(2 * w, 4 * w, pool=True), cbr(4 * w, 8 * w, pool=True), Residual(8 * w),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(8 * w, n_classes))

print(f"{count_params(resnet9()):,} params")

# %% [markdown]
# ## 9.1 Overfit one batch
# Before a long run, train on **one fixed batch** for ~100 steps. A correct model + loss + optimizer drives the
# loss to ~0 (it can memorise 128 images). If it can't, something is broken: labels misaligned, a missing
# `zero_grad`, wrong loss for the output, lr far off, a `detach` in the wrong place. Takes 20 seconds; saves days.

# %%
# TODO-BEGIN
# TODO: xb, yb = next(iter(train_dl)) moved to device. model = resnet9().to(device), Adam lr=1e-3.
#   200 steps (50 if FAST) on that single batch; record the loss; plot it (log y). Assert final loss < 0.1 (not in FAST).
#   Then break something on purpose (e.g. shuffle yb so labels no longer match: yb[torch.randperm(len(yb))]) — it can
#   still memorise! What does that tell you about what this test can and cannot catch?
xb, yb = next(iter(train_dl)); xb, yb = xb.to(device), yb.to(device)
model = resnet9().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
losses = []
for step in range(50 if FAST else 200):
    loss = F.cross_entropy(model(xb), yb)
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
plt.semilogy(losses); plt.xlabel("step"); plt.ylabel("loss on one batch"); plt.show()
print("final loss", losses[-1])
if not FAST:
    assert losses[-1] < 0.1, "could not overfit one batch: something is wrong"
# TODO-END

# %% [markdown]
# ## 9.2 A reusable `fit()`
# One function you can carry from project to project. It should:
# - run train and val epochs, recording loss and accuracy in a `history` dict
# - step a scheduler (per batch for OneCycle)
# - keep the **best** weights by val accuracy and save a **checkpoint** (model + optimizer + scheduler + epoch + history)
#   so a crashed or interrupted run can **resume**
# - stop early when val accuracy hasn't improved for `patience` epochs
# - optionally: AMP (9.5), gradient clipping (9.4), a TensorBoard writer (9.7)

# %%
def evaluate(model, loader, amp_dtype=None):
    model.eval(); tot_loss = correct = n = 0
    with torch.no_grad(), torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            tot_loss += F.cross_entropy(out, y, reduction="sum").item()
            correct += (out.argmax(1) == y).sum().item(); n += len(y)
    return tot_loss / n, correct / n

# TODO-BEGIN
# TODO: write fit(model, train_dl, val_dl, epochs, lr, wd=5e-4, ckpt_path=None, resume=False, patience=None,
#   clip=None, amp_dtype=None, writer=None, label_smoothing=0.1):
#   - optimizer SGD(momentum=0.9, nesterov=True, weight_decay=wd); scheduler OneCycleLR(max_lr=lr, epochs, steps_per_epoch)
#   - if resume and ckpt exists: load model/opt/sched state, start_epoch, history, best
#   - per epoch: train loop with autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None) and a GradScaler
#     (enabled only for float16 on cuda); optional clip_grad_norm_ (record the norm); scheduler.step() per batch
#   - evaluate on val; append to history; if best, keep a deepcopy of state_dict; save checkpoint dict
#   - early-stop if no improvement for `patience` epochs; log to writer if given; print one line per epoch
#   - at the end load the best weights into the model and return history
def fit(model, train_dl, val_dl, epochs, lr, wd=5e-4, ckpt_path=None, resume=False, patience=None,
        clip=None, amp_dtype=None, writer=None, label_smoothing=0.1):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl))
    scaler = torch.amp.GradScaler(device.type, enabled=(amp_dtype == torch.float16 and device.type == "cuda"))
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "grad_norm": [], "lr": []}
    start, best_acc, best_state, bad = 0, -1.0, None, 0
    if resume and ckpt_path and pathlib.Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, hist, best_acc, best_state = ck["epoch"] + 1, ck["hist"], ck["best_acc"], ck["best_state"]
        print(f"resumed from epoch {start}")
    for ep in range(start, epochs):
        model.train(); t0 = time.time(); tl = tc = tn = 0; norms = []
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                out = model(x)
                loss = F.cross_entropy(out, y, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if clip is not None:
                scaler.unscale_(opt)
                norms.append(nn.utils.clip_grad_norm_(model.parameters(), clip).item())
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (out.argmax(1) == y).sum().item(); tn += len(y)
            hist["lr"].append(sched.get_last_lr()[0])
        vl, va = evaluate(model, val_dl, amp_dtype)
        for k, v in [("train_loss", tl / tn), ("train_acc", tc / tn), ("val_loss", vl), ("val_acc", va),
                     ("grad_norm", float(np.mean(norms)) if norms else float("nan"))]:
            hist[k].append(v)
        if writer is not None:
            for k in ("train_loss", "val_loss", "train_acc", "val_acc"):
                writer.add_scalar(k, hist[k][-1], ep)
        improved = va > best_acc
        if improved:
            best_acc, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if ckpt_path:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep, "hist": hist, "best_acc": best_acc, "best_state": best_state}, ckpt_path)
        print(f"ep {ep + 1:2d}/{epochs}  train {tl / tn:.3f}/{tc / tn:.3f}  val {vl:.3f}/{va:.3f}"
              f"{'  *' if improved else ''}  {time.time() - t0:.0f}s")
        if patience is not None and bad >= patience:
            print("early stop"); break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist
#STUB def fit(*args, **kwargs): ...
# TODO-END

# %%
# TODO-BEGIN
# TODO: quick check of resume: fit a fresh resnet9 for 2 epochs with ckpt_path=CKPT/"demo.pt"; then call fit again with
#   epochs=3, resume=True, same ckpt. It should print "resumed from epoch 2" and run only the 3rd epoch.
#   (Small lr=0.05 for the demo.) Note: the OneCycle schedule is defined by `epochs`, so resume with the same total.
demo_ckpt = CKPT / "demo.pt"
demo_ckpt.unlink(missing_ok=True)
m = resnet9().to(device)
fit(m, train_dl, val_dl, epochs=3, lr=0.05, ckpt_path=demo_ckpt, patience=1)  # may stop early: fine for a demo
m2 = resnet9().to(device)
hist_demo = fit(m2, train_dl, val_dl, epochs=3, lr=0.05, ckpt_path=demo_ckpt, resume=True)
# TODO-END

# %% [markdown]
# ## 9.3 Learning-rate finder (Smith 2015, popularised by fast.ai)
# Train for ~100 steps while increasing lr exponentially from 1e-6 to 1. Plot loss vs lr. Loss falls, flattens,
# then explodes. A good max lr is roughly where loss is still falling steeply, about **10× below** the minimum.
# It is a heuristic, not a law, but it beats guessing.

# %%
# TODO-BEGIN
# TODO: def lr_find(make_model, dl, lr_min=1e-6, lr_max=1, steps=100): fresh model, SGD momentum 0.9; at step i set
#   lr = lr_min * (lr_max/lr_min)**(i/steps) in every param_group; record smoothed loss (EMA, beta=0.9);
#   stop if loss > 4x the best. Plot on log-x. (FAST: steps=20.)
def lr_find(make_model, dl, lr_min=1e-6, lr_max=1.0, steps=100):
    model = make_model().to(device); opt = torch.optim.SGD(model.parameters(), lr=lr_min, momentum=0.9)
    lrs, losses, avg, best = [], [], 0.0, float("inf")
    it = iter(dl)
    for i in range(steps):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl); x, y = next(it)
        lr = lr_min * (lr_max / lr_min) ** (i / steps)
        for g in opt.param_groups:
            g["lr"] = lr
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        opt.zero_grad(); loss.backward(); opt.step()
        avg = 0.9 * avg + 0.1 * loss.item(); sm = avg / (1 - 0.9 ** (i + 1))
        lrs.append(lr); losses.append(sm); best = min(best, sm)
        if sm > 4 * best:
            break
    plt.semilogx(lrs, losses); plt.xlabel("lr"); plt.ylabel("smoothed loss"); plt.show()
    return lrs, losses

lrs, lf_losses = lr_find(resnet9, train_dl, steps=20 if FAST else 100)
print("lr at minimum loss:", lrs[int(np.argmin(lf_losses))])
# TODO-END

# %% [markdown]
# ## 9.4 Gradient norms and clipping
# The global gradient norm `‖∇θ L‖` is a vital sign. Healthy training: noisy but bounded. A sudden spike precedes
# a loss spike or NaNs. `clip_grad_norm_(params, max_norm)` rescales the whole gradient when its norm exceeds
# `max_norm` (direction kept, step size capped). Standard in transformers and RNNs; you'll use it in Part 2.

# %%
# TODO-BEGIN
# TODO: write norm_trace(lr, steps=50): fresh resnet9, SGD momentum 0.9; each step compute the loss, backward, then
#   total_norm = nn.utils.clip_grad_norm_(model.parameters(), float("inf"))  (max_norm=inf measures without clipping),
#   record it, step. Plot the traces for lr=0.05 and lr=1.0 on a log y-axis. Which one would you clip?
def norm_trace(lr, steps=50):
    model = resnet9().to(device); opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    norms = []
    for (x, y), _ in zip(train_dl, range(steps)):
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        opt.zero_grad(); loss.backward()
        norms.append(nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item())
        opt.step()
    return norms

for lr in (0.05, 1.0):
    plt.semilogy(norm_trace(lr, 15 if FAST else 50), label=f"lr={lr}")
plt.xlabel("step"); plt.ylabel("grad norm"); plt.legend(); plt.show()
# TODO-END

# %% [markdown]
# ## 9.5 Mixed precision
# Most of a network's math tolerates 16-bit floats. `torch.autocast` runs matmuls/convs in 16-bit and keeps
# sensitive ops (softmax, losses, reductions) in float32. With **float16** small gradients can underflow to 0, so a
# `GradScaler` multiplies the loss by a big factor before `backward` and divides it back before the step.
# **bfloat16** has float32's range, so no scaler is needed (ch 3.14).
#
# | device | use |
# |---|---|
# | NVIDIA Ampere+ (RunPod A100/H100/4090) | `bfloat16`, no scaler |
# | older NVIDIA | `float16` + `GradScaler` |
# | Apple `mps` | `float16` autocast works in recent PyTorch; speedups vary, measure |
# | CPU | `bfloat16` autocast; mostly for memory |

# %%
# TODO-BEGIN
# TODO: pick amp_dtype: bfloat16 on cuda if torch.cuda.is_bf16_supported(), float16 on cuda otherwise, float16 on mps,
#   bfloat16 on cpu. Time 20 training steps of resnet9 with and without autocast (sync the device before reading the
#   clock: torch.cuda.synchronize() / torch.mps.synchronize()). Print both times. Wrap in try/except and report if
#   autocast is not supported here.
def sync():
    if device.type == "cuda": torch.cuda.synchronize()
    elif device.type == "mps": torch.mps.synchronize()

if device.type == "cuda":
    AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
elif device.type == "mps":
    AMP = torch.float16
else:
    AMP = torch.bfloat16

def time_steps(amp_dtype, steps=20):
    model = resnet9().to(device); opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x, y = xb, yb
    for i in range(steps + 3):
        if i == 3: sync(); t0 = time.time()
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    sync(); return time.time() - t0

try:
    n = 3 if FAST else 20
    print(f"fp32: {time_steps(None, n):.2f}s   autocast {AMP}: {time_steps(AMP, n):.2f}s  ({n} steps)")
except Exception as e:
    print("autocast not usable here:", str(e)[:120]); AMP = None
# TODO-END

# %% [markdown]
# ## 9.6 `torch.compile`
# `torch.compile(model)` traces your Python into a graph and generates fused kernels. On CUDA it often gives
# 1.3–2× on training. First call is slow (compilation); the speedup shows after. Support on `mps` is still
# limited, so on a Mac treat it as an experiment. You'll use it properly in Part 2 (ch 17) on RunPod.

# %%
# TODO-BEGIN
# TODO: if device is cuda (or set TRY_COMPILE=True): compiled = torch.compile(resnet9().to(device)); time first call
#   and 20 following training steps vs eager. Otherwise print a note and skip.
TRY_COMPILE = device.type == "cuda"
if TRY_COMPILE:
    try:
        cm = torch.compile(resnet9().to(device)); opt = torch.optim.SGD(cm.parameters(), lr=0.01)
        t0 = time.time(); F.cross_entropy(cm(xb), yb).backward(); sync(); print(f"first (compile) step {time.time() - t0:.1f}s")
        t0 = time.time()
        for _ in range(20):
            loss = F.cross_entropy(cm(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
        sync(); print(f"20 compiled steps {time.time() - t0:.2f}s vs eager {time_steps(None, 20):.2f}s")
    except Exception as e:
        print("compile failed:", str(e)[:200])
else:
    print("skipping torch.compile on", device)
# TODO-END

# %% [markdown]
# ## 9.7 TensorBoard
# `SummaryWriter(log_dir)` writes event files; run `uv run tensorboard --logdir DLWPT_2e/data-unversioned/runs` in a
# terminal and open http://localhost:6006 to watch curves live. `fit()` above logs if you pass `writer=`. Also try
# `writer.add_graph(model, xb)` and `writer.add_histogram("conv1", weights, step)`. (Weights & Biases is the hosted
# alternative most labs use.)

# %%
# TODO-BEGIN
# TODO: from torch.utils.tensorboard import SummaryWriter; writer = SummaryWriter(DATA_UNV/"runs"/"demo").
#   Log a scalar curve (e.g. hist_demo["val_acc"]), a histogram of resnet9()[0][0].weight, and an image grid of 16
#   training images (torchvision.utils.make_grid). Close the writer and print the log dir.
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid
writer = SummaryWriter(DATA_UNV / "runs" / "demo")
for i, a in enumerate(hist_demo["val_acc"]):
    writer.add_scalar("demo/val_acc", a, i)
writer.add_histogram("demo/conv1", resnet9()[0][0].weight, 0)
imgs = xb[:16].cpu() * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)
writer.add_image("demo/batch", make_grid(imgs.clamp(0, 1), nrow=8), 0)
writer.close()
print("logs in", DATA_UNV / "runs")
# TODO-END

# %% [markdown]
# ## 9.8 Profiling
# Intuition about where time goes is usually wrong. Common surprise: the GPU idles while the **DataLoader** decodes
# and augments images on one CPU core. `torch.profiler` shows per-op time; a simpler first check is timing the
# loader alone vs the model alone.

# %%
# TODO-BEGIN
# TODO: (a) time iterating 20 batches of train_dl without the model; time 20 forward+backward steps on a cached batch.
#   Which dominates? (b) with torch.profiler.profile(activities=[ProfilerActivity.CPU] (+CUDA if available)) as prof:
#   run 5 training steps; print prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10).
from torch.profiler import profile, ProfilerActivity
n = 5 if FAST else 20
t0 = time.time()
for (x, y), _ in zip(train_dl, range(n)):
    pass
t_load = time.time() - t0
t_model = time_steps(None, n)
print(f"loader {t_load:.2f}s vs model {t_model:.2f}s for {n} batches")
acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
model = resnet9().to(device); opt = torch.optim.SGD(model.parameters(), lr=0.01)
with profile(activities=acts) as prof:
    for _ in range(5):
        loss = F.cross_entropy(model(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
# TODO-END

# %% [markdown]
# ## 9.9 Reproducibility
# Sources of run-to-run variation: weight init, data order, augmentation randomness, DataLoader workers, and
# non-deterministic GPU kernels. To make a run repeatable:
# - `seed_everything(seed)` before building the model and loaders
# - give the DataLoader a seeded `generator=` and a `worker_init_fn` that seeds NumPy/random per worker
# - `torch.use_deterministic_algorithms(True)` (CUDA also needs `CUBLAS_WORKSPACE_CONFIG=:4096:8`) — slower
#
# And the research habit: **report mean ± std over ≥ 3 seeds**. A single run is an anecdote.

# %%
# TODO-BEGIN
# TODO: write seed_worker(worker_id) seeding numpy and random from torch.initial_seed() % 2**32.
#   Show that two DataLoaders built with generator=torch.Generator().manual_seed(0) yield identical first-batch labels,
#   and that two seeded resnet9 inits are identical (compare first conv weights).
import random
def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)

def first_labels():
    dl = DataLoader(train_ds, batch_size=8, shuffle=True, generator=torch.Generator().manual_seed(0),
                    worker_init_fn=seed_worker)
    return next(iter(dl))[1]

print(first_labels(), first_labels())
assert torch.equal(first_labels(), first_labels())
seed_everything(1); a = resnet9()[0][0].weight.clone()
seed_everything(1); b = resnet9()[0][0].weight.clone()
assert torch.equal(a, b); print("seeded inits identical")
# TODO-END

# %% [markdown]
# ## 9.10 Debugging recipes
# | Symptom | Usual causes | First check |
# |---|---|---|
# | loss is NaN/inf | lr too high, log(0), division by ~0, fp16 overflow | `torch.autograd.set_detect_anomaly(True)` for one step; grad norms |
# | loss flat from step 0 | `zero_grad` missing/misplaced, wrong param list in optimizer, frozen params, lr tiny | overfit one batch; check `p.grad` is not None |
# | val acc ≈ chance but train fine | val preprocessing differs from train; labels shuffled; `eval()` missing | eval the *train* set through the val pipeline |
# | great val, poor in "real life" | leakage: duplicates across splits, test used for tuning | dedupe; fresh hold-out |
# | `RuntimeError: shape mismatch` | flatten size wrong after changing input size | print shapes with a forward hook (ch 6) |
# | `Expected all tensors on same device` | data or a new buffer left on CPU | `register_buffer` for constants; move batches |
# | out of memory | batch too big, keeping graph via `loss` in a list | store `loss.item()`, not `loss`; smaller batch; AMP |
#
# Below: reproduce a NaN that hides in the backward pass and catch it with anomaly detection.

# %%
# TODO-BEGIN
# TODO: the classic "torch.where NaN" bug: x = torch.tensor([0.0, 1.0], requires_grad=True);
#   loss = torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x)).sum(). The forward is fine (0 and 1), but backward
#   multiplies sqrt's infinite slope at 0 by where's zero mask → 0 * inf = NaN in x.grad.
#   Show x.grad has a NaN. Then rerun inside torch.autograd.detect_anomaly(), catch the RuntimeError and print its first line
#   (it names the op: SqrtBackward0). Fix: compute sqrt on a safe input, torch.sqrt(x.clamp_min(1e-12)), inside the where.
x = torch.tensor([0.0, 1.0], requires_grad=True)
torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x)).sum().backward()
print("grad with the bug:", x.grad)
x.grad = None
try:
    with torch.autograd.detect_anomaly():
        torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x)).sum().backward()
except RuntimeError as e:
    print("caught:", str(e).splitlines()[0][:120])
x.grad = None
torch.where(x > 0, torch.sqrt(x.clamp_min(1e-12)), torch.zeros_like(x)).sum().backward()
print("fixed grad:", x.grad)
# TODO-END

# %% [markdown]
# ## Capstone: CIFAR-10 to 85% ★
# Everything in Part 1 in one run: data pipeline + augmentation (ch 7), a residual CNN with batch norm (ch 8),
# OneCycle + SGD momentum + weight decay + label smoothing (ch 5 & 9), AMP, checkpointing.
#
# **Hypothesis:** ResNet-9 trained for 20 epochs with the recipe in `fit()` reaches **≥ 85% test accuracy**
# on all 10 CIFAR-10 classes.
#
# **Protocol:** choose everything (lr from 9.3, epochs, augmentation) using the **validation** split only. Then
# evaluate the best checkpoint on the test set **once**. Write the number down even if you don't like it.
#
# **Failure criterion:** reject if test accuracy < 85%.
#
# Budget: ~20 epochs ≈ 15–40 min on an M-series `mps`, ~3 min on a RunPod GPU. If it's slow on your Mac, this is a
# nice first RunPod job (copy this folder, `uv sync`, run the notebook).
#
# Extension for the blog: rerun with 3 seeds and report mean ± std; then ablate one ingredient at a time
# (no augmentation / no label smoothing / no OneCycle) and make a table. That table *is* a Substack post.

# %%
# TODO-BEGIN
# TODO: seed_everything(0); model = resnet9().to(device). Optionally model = model.to(memory_format=torch.channels_last)
#   on cuda. hist = fit(model, train_dl, val_dl, epochs=EPOCHS (20; 2 if FAST), lr=0.2 (or your lr-finder pick),
#   ckpt_path=CKPT/"resnet9_cifar10.pt", amp_dtype=AMP). Plot train/val loss and acc curves.
#   Then test_loss, test_acc = evaluate(model, test_dl). Print and state whether the hypothesis survived.
EPOCHS = 2 if FAST else 20
seed_everything(0)
model = resnet9().to(device)
hist = fit(model, train_dl, val_dl, epochs=EPOCHS, lr=0.2, ckpt_path=CKPT / "resnet9_cifar10.pt", amp_dtype=AMP)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="val"); ax[0].set_title("loss")
ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="val"); ax[1].set_title("accuracy")
for a in ax: a.legend(); a.set_xlabel("epoch")
plt.show()
test_loss, test_acc = evaluate(model, test_dl)
print(f"TEST accuracy {test_acc:.4f}  →  hypothesis survived: {test_acc >= 0.85}")
# TODO-END
