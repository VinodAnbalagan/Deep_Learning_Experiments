# %% [markdown]
# # 08 · Using convolutions to generalise
# **Book chapter 8** · 💻 laptop (Apple `mps` strongly recommended; each model run takes minutes) · ⏱ ~4 h
#
# Chapter 7 ended with a model that memorised its training set and had no sense of *where* things are.
# Convolutions fix this by building two assumptions into the architecture:
# - **locality**: a pixel is mostly related to its neighbours → small kernels (3×3)
# - **translation equivariance**: a bird detector should work anywhere → reuse the same kernel at every position
#
# Result: far fewer parameters and much better generalisation.
#
# | Part | Topic | |
# |---|---|---|
# | 8.1 | `nn.Conv2d`: weights, shapes, padding | 📖 |
# | 8.2 | Detecting features by hand: blur and edge kernels | 📖 |
# | 8.3 | Downsampling with max pooling; receptive fields | 📖 |
# | 8.4 | A CNN as `nn.Sequential`, then as an `nn.Module` subclass, then functional | 📖 |
# | 8.5 | Training on CIFAR-2, measuring accuracy, saving / loading | 📖 |
# | 8.6 | Training on the GPU (here: `mps` / `cuda`) | 📖 |
# | 8.7 | Model design: width, L2 regularisation, dropout, batch norm, depth, skip connections, a 100-block ResNet | 📖 |
# | 8.8 | Comparing all designs | 📖 |
# | 8.9 | ★ Spot the bug: the shared ResBlock | ★ |
# | 8.10 | ★ Conv from scratch with `unfold` + matmul; the output-size formula | ★ |
# | 8.11 | ★ Look inside: learned filters and feature maps | ★ |
# | 8.12 | ★ Transfer learning: a pretrained ResNet-18 on CIFAR-2 | ★ |
# | Challenge | CNN vs MLP under a 3-pixel shift (continues ch 7) | ★ |

# %%
import sys, pathlib, time, datetime, collections
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
torch.set_printoptions(edgeitems=2, linewidth=75)
seed_everything(123)
device = get_device()

# How long to train each model. The book uses 100 epochs; 30 shows the same ranking in a third of the time.
N_EPOCHS = 2 if FAST else 30
print(f"device {device}, {N_EPOCHS} epochs per model")

# %%
data_path = DATA_UNV / "cifar"
mean, std = (0.4915, 0.4823, 0.4468), (0.2470, 0.2435, 0.2616)  # computed in ch 7
norm_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
cifar10 = datasets.CIFAR10(data_path, train=True, download=True, transform=norm_tf)
cifar10_val = datasets.CIFAR10(data_path, train=False, download=True, transform=norm_tf)
label_map = {0: 0, 2: 1}
class_names = ["airplane", "bird"]

def make_cifar2(ds, limit=None):
    idx = [i for i, t in enumerate(ds.targets) if t in label_map][:limit]
    return [(ds[i][0], label_map[ds.targets[i]]) for i in idx]

cifar2 = make_cifar2(cifar10, 2000 if FAST else None)
cifar2_val = make_cifar2(cifar10_val, 500 if FAST else None)
print(len(cifar2), len(cifar2_val))

# %% [markdown]
# ## 8.1 `nn.Conv2d` 📖
# `nn.Conv2d(in_ch, out_ch, kernel_size)` holds `out_ch` kernels, each of shape `in_ch × k × k`, plus one bias per
# output channel. Compare the parameter count with `nn.Linear(3072, 1024)` (3.1 M).
#
# Without padding, a 3×3 kernel cannot be centred on border pixels, so the output shrinks by 2. `padding=1` adds a
# ring of zeros and keeps the size.

# %%
# TODO-BEGIN
# TODO: conv = nn.Conv2d(3, 16, kernel_size=3); print conv, weight and bias shapes, and count_params(conv)
#   vs count_params(nn.Linear(3072, 1024)).
#   img, _ = cifar2[0]; output = conv(img.unsqueeze(0)); print input/output shapes (30x30).
#   Repeat with padding=1 (32x32). Show img.mean(0) and output[0, 0] side by side in gray.
conv = nn.Conv2d(3, 16, kernel_size=3)
print(conv, conv.weight.shape, conv.bias.shape, count_params(conv), "vs", count_params(nn.Linear(3072, 1024)))
img, _ = cifar2[0]
output = conv(img.unsqueeze(0))
print(img.unsqueeze(0).shape, output.shape)
conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)
output = conv(img.unsqueeze(0))
print(output.shape)
fig, ax = plt.subplots(1, 2, figsize=(7, 3.5))
ax[0].imshow(img.mean(0), cmap="gray"); ax[1].imshow(output[0, 0].detach(), cmap="gray"); plt.show()
# TODO-END

# %% [markdown]
# ## 8.2 Hand-made kernels 📖
# Set weights by hand to see what a kernel *does*:
# - all weights = 1/9 → each output pixel is the average of its 3×3 neighbourhood → **blur**
# - left column −1, right column +1 → responds where brightness changes left→right → **vertical edge detector**
#
# A CNN *learns* kernels like these (and stranger ones) from data, instead of us designing them.

# %%
def plot_images(input_img, outputs, titles):
    fig, axes = plt.subplots(1, len(outputs) + 1, figsize=(3.5 * (len(outputs) + 1), 3.5))
    axes[0].imshow(input_img.mean(0), cmap="gray"); axes[0].set_title("input")
    for a, o, t in zip(axes[1:], outputs, titles):
        a.imshow(o[0, 0].detach(), cmap="gray"); a.set_title(t)
    for a in axes: a.axis("off")
    plt.show()

# TODO-BEGIN
# TODO: (a) blur: conv = Conv2d(3, 1, 3, padding=1); under torch.no_grad(): conv.bias.zero_(); conv.weight.fill_(1/9).
#   (b) vertical edges: weight[:] = tensor([[-1, 0, 1]]*3) for every input channel.
#   (c) horizontal edges: the transpose of (b). (d) ★ Laplacian [[0,1,0],[1,-4,1],[0,1,0]] (all edges).
#   Plot all four outputs with plot_images.
def make_conv(kernel):
    c = nn.Conv2d(3, 1, kernel_size=3, padding=1)
    with torch.no_grad():
        c.bias.zero_(); c.weight[:] = torch.as_tensor(kernel, dtype=torch.float32)
    return c

blur = make_conv(torch.full((3, 3), 1 / 9))
vert = make_conv([[-1.0, 0.0, 1.0]] * 3)
horiz = make_conv(torch.tensor([[-1.0, 0.0, 1.0]] * 3).T)
lap = make_conv([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
x = img.unsqueeze(0)
plot_images(img, [blur(x), vert(x), horiz(x), lap(x)], ["blur", "vertical edges", "horizontal edges", "laplacian"])
# TODO-END

# %% [markdown]
# ## 8.3 Pooling and receptive fields 📖
# A 3×3 kernel only sees 3×3 pixels. To recognise a whole bird, later layers must see more of the image. Two ways:
# bigger kernels (expensive), or **downsample** between conv layers. `MaxPool2d(2)` keeps the max of each 2×2
# block: half the resolution, so the next 3×3 kernel covers 6×6 of the original.
#
# The **receptive field** grows layer by layer: conv3 → 3, pool → 4, conv3 → 8, pool → 10 … (★ compute it below.)

# %%
# TODO-BEGIN
# TODO: pool = nn.MaxPool2d(2); print img.unsqueeze(0).shape → pool output shape.
#   ★ Write receptive_field(layers) where layers is a list of (kernel, stride): r = 1, j = 1 (jump);
#   for each: r += (k - 1) * j; j *= s. Print the RF for [(3,1),(2,2),(3,1),(2,2)] (the book's Net) and for
#   [(3,1),(2,2)]*3 + [(3,1)].
pool = nn.MaxPool2d(2)
print(img.unsqueeze(0).shape, pool(img.unsqueeze(0)).shape)

def receptive_field(layers):
    r, j = 1, 1
    for k, s in layers:
        r += (k - 1) * j; j *= s
    return r

print("book Net RF:", receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]))
print("deeper RF:  ", receptive_field([(3, 1), (2, 2)] * 3 + [(3, 1)]))
# TODO-END

# %% [markdown]
# ## 8.4 Building the network 📖
# conv(3→16) → tanh → pool → conv(16→8) → tanh → pool → **flatten** → linear(512→32) → tanh → linear(32→2).
#
# `nn.Sequential` has no flatten step in the book's version (newer PyTorch has `nn.Flatten`), which is why the book
# moves to subclassing. Shapes: 32×32 → pool → 16×16 → pool → 8×8, with 8 channels: 8·8·8 = 512.

# %%
# TODO-BEGIN
# TODO: (a) Sequential version WITH nn.Flatten(); print the param count (book: 18 090) and run it on img.unsqueeze(0).
#   (b) class Net(nn.Module) with conv1, act1, pool1, conv2, act2, pool2, fc1, act3, fc2 as attributes;
#       forward uses out.view(-1, 8*8*8).
#   (c) class NetF(nn.Module): only conv1, conv2, fc1, fc2 as attributes; use F.max_pool2d and torch.tanh in forward.
#   Check all three have 18 090 parameters.
seq = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.Tanh(), nn.MaxPool2d(2),
                    nn.Conv2d(16, 8, 3, padding=1), nn.Tanh(), nn.MaxPool2d(2),
                    nn.Flatten(), nn.Linear(8 * 8 * 8, 32), nn.Tanh(), nn.Linear(32, 2))
print(count_params(seq), seq(img.unsqueeze(0)))

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.act1 = nn.Tanh()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.act2 = nn.Tanh()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        self.act3 = nn.Tanh()
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = self.pool1(self.act1(self.conv1(x)))
        out = self.pool2(self.act2(self.conv2(out)))
        out = out.view(-1, 8 * 8 * 8)
        out = self.act3(self.fc1(out))
        return self.fc2(out)

class NetF(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 8 * 8, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = out.view(-1, 8 * 8 * 8)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)

print([count_params(m) for m in (seq, Net(), NetF())])
#STUB class NetF(nn.Module): ...
# TODO-END

# %% [markdown]
# ## 8.5 / 8.6 Training, on the device 📖
# The book's training loop, with batches moved to `device`. Then `validate` computes train and val accuracy.
# Model weights must be on the same device as the data: `model.to(device)` moves the module **in place** (unlike
# tensors, where `.to` returns a copy).

# %%
# TODO-BEGIN
# TODO: training_loop(n_epochs, optimizer, model, loss_fn, train_loader): per epoch accumulate loss_train,
#   move imgs/labels to device, the usual 4 steps; print epoch, mean loss, and epoch time at epoch 1 and every 10
#   (and the last). validate(model, train_loader, val_loader) → dict {"train": acc, "val": acc} (no_grad, eval mode).
#   Train NetF with SGD lr=1e-2, CrossEntropyLoss for N_EPOCHS; store in all_acc_dict["baseline"].
def training_loop(n_epochs, optimizer, model, loss_fn, train_loader, l2_lambda=0.0):
    for epoch in range(1, n_epochs + 1):
        t0 = time.time(); loss_train = 0.0
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            loss = loss_fn(model(imgs), labels)
            if l2_lambda:
                loss = loss + l2_lambda * sum(p.pow(2.0).sum() for p in model.parameters())
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_train += loss.item()
        if epoch == 1 or epoch % 10 == 0 or epoch == n_epochs:
            print(f"{datetime.datetime.now():%H:%M:%S} Epoch {epoch}, Training loss {loss_train / len(train_loader):.4f}, "
                  f"{time.time() - t0:.1f}s")

def validate(model, train_loader, val_loader):
    accdict = {}
    model.eval()
    for name, loader in [("train", train_loader), ("val", val_loader)]:
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in loader:
                imgs, labels = imgs.to(device), labels.to(device)
                predicted = model(imgs).argmax(dim=1)
                total += labels.shape[0]; correct += int((predicted == labels).sum())
        accdict[name] = correct / total
        print(f"Accuracy {name}: {accdict[name]:.3f}")
    return accdict

train_loader = DataLoader(cifar2, batch_size=64, shuffle=True)
train_eval_loader = DataLoader(cifar2, batch_size=256, shuffle=False)
val_loader = DataLoader(cifar2_val, batch_size=256, shuffle=False)
all_acc_dict = collections.OrderedDict()

model = NetF().to(device)
training_loop(N_EPOCHS, optim.SGD(model.parameters(), lr=1e-2), model, nn.CrossEntropyLoss(), train_loader)
all_acc_dict["baseline"] = validate(model, train_eval_loader, val_loader)
baseline_cnn = model
#STUB all_acc_dict = collections.OrderedDict()
# TODO-END

# %% [markdown]
# Save and load. `map_location=device` lets you load weights saved on a CUDA machine (RunPod) onto your Mac.

# %%
# TODO-BEGIN
# TODO: torch.save(model.state_dict(), DATA_UNV/"birds_vs_airplanes.pt"); loaded_model = NetF().to(device);
#   load_state_dict(torch.load(..., map_location=device, weights_only=True)); validate it (same numbers).
torch.save(model.state_dict(), DATA_UNV / "birds_vs_airplanes.pt")
loaded_model = NetF().to(device)
loaded_model.load_state_dict(torch.load(DATA_UNV / "birds_vs_airplanes.pt", map_location=device, weights_only=True))
validate(loaded_model, train_eval_loader, val_loader)
# TODO-END

# %% [markdown]
# ## 8.7 Model design 📖
# The book now explores the design space one dimension at a time, keeping everything else fixed. That is a
# **controlled experiment**: change one thing, measure, record. Each model below goes into `all_acc_dict`.
#
# | Variant | Idea | What to watch |
# |---|---|---|
# | width | more channels (32 → 16) | more capacity, more overfitting? |
# | L2 | add `λ Σ w²` to the loss ("weight decay") | smaller weights, smoother function |
# | dropout | randomly zero 40% of channels during training | can't rely on any single feature |
# | batch norm | normalise activations per batch | trains faster, tolerates higher lr |
# | depth | a 3rd conv layer, ReLU | more abstraction, harder to train |
# | res | a skip connection around conv3 | gradient has a highway back |
# | res deep | 100 residual blocks | does depth help on this tiny problem? |

# %%
# TODO-BEGIN
# TODO: class NetWidth(n_chans1=32): conv1 3→n, conv2 n→n//2, fc1 (8*8*n//2 → 32), fc2 32→2; tanh + max_pool like NetF.
#   Train and store all_acc_dict["width"]. Print its param count.
#   Then "l2 reg": NetF trained with training_loop(..., l2_lambda=0.001); store all_acc_dict["l2 reg"].
#   ★ Note: SGD(weight_decay=λ) does the same thing more efficiently (adds λ·w to the gradient; the gradient of
#   λΣw² is 2λw, so weight_decay=2λ matches the book exactly).
class NetWidth(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1(x)), 2)
        out = F.max_pool2d(torch.tanh(self.conv2(out)), 2)
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        out = torch.tanh(self.fc1(out))
        return self.fc2(out)

def run(name, model, lr=1e-2, **kw):
    print(f"--- {name}: {count_params(model):,} params")
    model = model.to(device)
    training_loop(N_EPOCHS, optim.SGD(model.parameters(), lr=lr), model, nn.CrossEntropyLoss(), train_loader, **kw)
    all_acc_dict[name] = validate(model, train_eval_loader, val_loader)
    return model

run("width", NetWidth(32))
run("l2 reg", NetF(), l2_lambda=0.001)
#STUB def run(name, model, lr=1e-2, **kw): ...
# TODO-END

# %%
# TODO-BEGIN
# TODO: NetDropout(n_chans1=32): like NetWidth plus nn.Dropout2d(p=0.4) after each pooled conv block.
#   NetBatchNorm(n_chans1=32): conv → BatchNorm2d → tanh → pool for both conv layers.
#   Run both. Remember: dropout and batchnorm behave differently in train() and eval() mode; validate() calls eval().
class NetDropout(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv1_dropout = nn.Dropout2d(p=0.4)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv2_dropout = nn.Dropout2d(p=0.4)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = self.conv1_dropout(F.max_pool2d(torch.tanh(self.conv1(x)), 2))
        out = self.conv2_dropout(F.max_pool2d(torch.tanh(self.conv2(out)), 2))
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        return self.fc2(torch.tanh(self.fc1(out)))

class NetBatchNorm(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv1_batchnorm = nn.BatchNorm2d(num_features=n_chans1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv2_batchnorm = nn.BatchNorm2d(num_features=n_chans1 // 2)
        self.fc1 = nn.Linear(8 * 8 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.tanh(self.conv1_batchnorm(self.conv1(x))), 2)
        out = F.max_pool2d(torch.tanh(self.conv2_batchnorm(self.conv2(out))), 2)
        out = out.view(-1, 8 * 8 * self.n_chans1 // 2)
        return self.fc2(torch.tanh(self.fc1(out)))

run("dropout", NetDropout(32))
run("batch_norm", NetBatchNorm(32))
# TODO-END

# %% [markdown]
# ### Depth and skip connections 📖
# Deeper nets can represent more, but the gradient has to travel back through every layer. Each layer multiplies
# it by its local derivative; many factors < 1 → **vanishing gradients**, the early layers stop learning.
#
# A **skip connection** `out = f(x) + x` gives the gradient a path that skips `f` entirely (the derivative of `+ x`
# is 1). This is the idea behind ResNet (2015), and it is everywhere now, including every transformer block.

# %%
# TODO-BEGIN
# TODO: NetDepth(n_chans1=32): conv1 3→n, conv2 n→n//2, conv3 n//2→n//2, each relu + max_pool(2);
#   fc1 (4*4*n//2 → 32), fc2. NetRes: same but conv3's block is relu(conv3(out)) + out1 (out1 = input to conv3)
#   BEFORE the pooling. Run both.
class NetDepth(nn.Module):
    def __init__(self, n_chans1=32):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(n_chans1, n_chans1 // 2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(n_chans1 // 2, n_chans1 // 2, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(4 * 4 * n_chans1 // 2, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = F.max_pool2d(torch.relu(self.conv2(out)), 2)
        out = F.max_pool2d(torch.relu(self.conv3(out)), 2)
        out = out.view(-1, 4 * 4 * self.n_chans1 // 2)
        return self.fc2(torch.relu(self.fc1(out)))

class NetRes(NetDepth):
    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = F.max_pool2d(torch.relu(self.conv2(out)), 2)
        out1 = out
        out = F.max_pool2d(torch.relu(self.conv3(out)) + out1, 2)
        out = out.view(-1, 4 * 4 * self.n_chans1 // 2)
        return self.fc2(torch.relu(self.fc1(out)))

run("depth", NetDepth(32))
run("res", NetRes(32))
# TODO-END

# %% [markdown]
# ### 100 residual blocks 📖
# Each `ResBlock` is conv (no bias, because BatchNorm adds one) → BatchNorm → ReLU, plus the skip. The book
# initialises the conv with Kaiming (ch 6) and the BatchNorm scale at 0.5 so each block starts close to the
# identity: 100 near-identity blocks are trainable; 100 random blocks are not.
#
# The book builds the stack with `nn.Sequential(*(n_blocks * [ResBlock(n_chans)]))`. Copy it exactly as written
# for now; section 8.9 asks you to look at it again.

# %%
class ResBlock(nn.Module):
    def __init__(self, n_chans):
        super().__init__()
        self.conv = nn.Conv2d(n_chans, n_chans, kernel_size=3, padding=1, bias=False)
        self.batch_norm = nn.BatchNorm2d(num_features=n_chans)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
        nn.init.constant_(self.batch_norm.weight, 0.5)
        nn.init.zeros_(self.batch_norm.bias)

    def forward(self, x):
        return torch.relu(self.batch_norm(self.conv(x))) + x

# TODO-BEGIN
# TODO: class NetResDeep(n_chans1=32, n_blocks=100): conv1 3→n, then self.resblocks = nn.Sequential(*(n_blocks * [ResBlock(n_chans1)]))
#   (exactly as the book), forward: max_pool(relu(conv1)), resblocks, max_pool, view(-1, 8*8*n), relu(fc1), fc2.
#   Run it with lr=3e-3 (book value). (FAST: n_blocks=10.)
class NetResDeep(nn.Module):
    def __init__(self, n_chans1=32, n_blocks=100):
        super().__init__()
        self.n_chans1 = n_chans1
        self.conv1 = nn.Conv2d(3, n_chans1, kernel_size=3, padding=1)
        self.resblocks = nn.Sequential(*(n_blocks * [ResBlock(n_chans=n_chans1)]))
        self.fc1 = nn.Linear(8 * 8 * n_chans1, 32)
        self.fc2 = nn.Linear(32, 2)

    def forward(self, x):
        out = F.max_pool2d(torch.relu(self.conv1(x)), 2)
        out = self.resblocks(out)
        out = F.max_pool2d(out, 2)
        out = out.view(-1, 8 * 8 * self.n_chans1)
        return self.fc2(torch.relu(self.fc1(out)))

N_BLOCKS = 10 if FAST else 100
res_deep = run("res deep", NetResDeep(32, N_BLOCKS), lr=3e-3)
#STUB class NetResDeep(nn.Module): ...
# TODO-END

# %% [markdown]
# ## 8.8 Compare 📖

# %%
# TODO-BEGIN
# TODO: bar chart of train vs val accuracy for every entry of all_acc_dict (two bars per model, rotated labels).
#   Then, in a markdown note to yourself: which change helped VAL accuracy most? Which only helped train?
trn_acc = [v["train"] for v in all_acc_dict.values()]
val_acc = [v["val"] for v in all_acc_dict.values()]
width = 0.3
plt.bar(np.arange(len(trn_acc)), trn_acc, width=width, label="train")
plt.bar(np.arange(len(val_acc)) + width, val_acc, width=width, label="val")
plt.xticks(np.arange(len(val_acc)) + width / 2, list(all_acc_dict.keys()), rotation=60)
plt.ylabel("accuracy"); plt.legend(loc="lower right"); plt.ylim(0.5, 1); plt.show()
for k, v in all_acc_dict.items():
    print(f"{k:12s} train {v['train']:.3f}  val {v['val']:.3f}  gap {v['train'] - v['val']:+.3f}")
# TODO-END

# %% [markdown]
# **Be careful what you conclude.** Each bar is one run with one seed, on 2 000 validation images: a difference
# of 1–2 points is within run-to-run noise. Rerun your favourite pair with 3 seeds before believing it. (This is
# the single most common flaw in blog-post ML comparisons.)

# %% [markdown]
# ## 8.9 ★ Spot the bug: the shared ResBlock
# `n_blocks * [ResBlock(n_chans1)]` builds **one** `ResBlock` and puts the *same object* in the list 100 times.
# Python list multiplication copies references, not objects. So the "100-block" network has the parameters of a
# single block, applied 100 times (weight tying, like an unrolled recurrent net).
#
# That is not necessarily *wrong* (weight-tied deep nets are a real research topic: see Deep Equilibrium Models,
# Bai et al. 2019, and "universal transformers"), but it is not what "ResNet with 100 blocks" usually means.
# Prove it and fix it.

# %%
# TODO-BEGIN
# TODO: print count_params(NetResDeep(32, 100)) vs count_params(NetResDeep(32, 1)) (equal!) and
#   `m.resblocks[0] is m.resblocks[1]`.
#   Write NetResDeepUntied where resblocks = nn.Sequential(*[ResBlock(n_chans1) for _ in range(n_blocks)]).
#   Print its parameter count. Optionally (RUN_UNTIED = True) train it and add "res deep untied" to all_acc_dict.
m = NetResDeep(32, 100)
print("tied:", count_params(m), " one block:", count_params(NetResDeep(32, 1)), " same object:", m.resblocks[0] is m.resblocks[1])

class NetResDeepUntied(NetResDeep):
    def __init__(self, n_chans1=32, n_blocks=100):
        super().__init__(n_chans1, 1)
        self.resblocks = nn.Sequential(*[ResBlock(n_chans1) for _ in range(n_blocks)])

print("untied:", count_params(NetResDeepUntied(32, 100)))
RUN_UNTIED = False
if RUN_UNTIED:
    run("res deep untied", NetResDeepUntied(32, N_BLOCKS), lr=3e-3)
# TODO-END

# %% [markdown]
# ## 8.10 ★ Convolution from scratch
# A convolution is a matrix multiply in disguise. `F.unfold` cuts every k×k patch out of the image into a column
# ("im2col"): shape `[N, C·k·k, L]` with L = number of positions. Multiply by the kernels flattened to
# `[out_ch, C·k·k]`, add bias, reshape to the output grid. This is how many libraries actually implement it.
#
# Output size: `H_out = floor((H + 2·padding − dilation·(k − 1) − 1) / stride) + 1`.

# %%
# TODO-BEGIN
# TODO: def conv_out(h, k, s=1, p=0, d=1) implementing the formula. Check against nn.Conv2d for a few configs.
#   def my_conv2d(x, weight, bias, padding): cols = F.unfold(x, kernel_size=k, padding=padding);
#   out = weight.view(out_ch, -1) @ cols + bias.view(1, -1, 1); reshape to [N, out_ch, H_out, W_out].
#   Assert it matches F.conv2d for random x [2,3,32,32], weight [16,3,3,3], padding=1.
def conv_out(h, k, s=1, p=0, d=1):
    return (h + 2 * p - d * (k - 1) - 1) // s + 1

for k, s, p, d in [(3, 1, 1, 1), (5, 2, 0, 1), (3, 2, 1, 2)]:
    real = nn.Conv2d(3, 4, k, stride=s, padding=p, dilation=d)(torch.zeros(1, 3, 32, 32)).shape[-1]
    assert conv_out(32, k, s, p, d) == real, (k, s, p, d)

def my_conv2d(x, weight, bias, padding=0):
    n, _, h, w = x.shape
    out_ch, _, k, _ = weight.shape
    cols = F.unfold(x, kernel_size=k, padding=padding)
    out = weight.view(out_ch, -1) @ cols + bias.view(1, -1, 1)
    return out.view(n, out_ch, conv_out(h, k, p=padding), conv_out(w, k, p=padding))

x = torch.randn(2, 3, 32, 32); W = torch.randn(16, 3, 3, 3); bvec = torch.randn(16)
assert torch.allclose(my_conv2d(x, W, bvec, 1), F.conv2d(x, W, bvec, padding=1), atol=1e-4)
print("my_conv2d matches F.conv2d")
# TODO-END

# %% [markdown]
# ## 8.11 ★ Look inside the trained network
# Two cheap, revealing visualisations: the first-layer kernels themselves (3×3 is tiny, but you'll see colour and
# edge detectors), and the feature maps a forward hook captures for one image.

# %%
# TODO-BEGIN
# TODO: take baseline_cnn.conv1.weight (16x3x3x3); min-max normalise each kernel to [0,1] and show as 16 tiny RGB images.
#   Register a forward hook on baseline_cnn.conv1 to capture its output for one bird image; show the 16 maps.
wts = baseline_cnn.conv1.weight.detach().cpu()
wn = (wts - wts.amin((1, 2, 3), keepdim=True)) / (wts.amax((1, 2, 3), keepdim=True) - wts.amin((1, 2, 3), keepdim=True))
fig, axes = plt.subplots(2, 16, figsize=(16, 2.4))
for i in range(16):
    axes[0, i].imshow(wn[i].permute(1, 2, 0)); axes[0, i].axis("off")
feats = {}
h = baseline_cnn.conv1.register_forward_hook(lambda m, i, o: feats.update(out=o.detach().cpu()))
bird = next(im for im, l in cifar2_val if l == 1)
baseline_cnn.eval(); baseline_cnn(bird.unsqueeze(0).to(device)); h.remove()
for i in range(16):
    axes[1, i].imshow(feats["out"][0, i], cmap="gray"); axes[1, i].axis("off")
plt.show()
# TODO-END

# %% [markdown]
# ## 8.12 ★ Transfer learning
# You almost never train vision models from scratch in practice. Take a network pretrained on ImageNet (ch 2), and
#
# - **linear probe**: freeze everything, train a new last layer: seconds, a strong baseline
# - **fine-tune**: unfreeze all (or the last block) with a small lr: best accuracy, costs more
#
# ResNet-18 expects ImageNet-normalised inputs; CIFAR images are 32×32, so upsample to 64 (or more on a GPU).
# Your CV course (3.2) goes deeper; here is the minimal version.

# %%
# TODO-BEGIN
# TODO: from torchvision import models; net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).
#   Freeze all params (requires_grad_(False)), replace net.fc with nn.Linear(512, 2) (trainable).
#   Build an input adapter: un-normalise CIFAR stats, re-normalise with ImageNet stats, F.interpolate to 64x64.
#   Train only fc with Adam(lr=1e-3) for a few epochs (3; 1 if FAST) and validate. Compare with your best CNN.
from torchvision import models
net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
net.requires_grad_(False)
net.fc = nn.Linear(512, 2)
c_mean, c_std = torch.tensor(mean).view(1, 3, 1, 1), torch.tensor(std).view(1, 3, 1, 1)
i_mean, i_std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

class Adapter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("cm", c_mean); self.register_buffer("cs", c_std)
        self.register_buffer("im", i_mean); self.register_buffer("is_", i_std)

    def forward(self, x):
        x = (x * self.cs + self.cm - self.im) / self.is_
        return self.backbone(F.interpolate(x, size=64, mode="bilinear", align_corners=False))

probe = Adapter(net).to(device)
opt = optim.Adam(net.fc.parameters(), lr=1e-3)
n_ep = 1 if FAST else 3
for ep in range(n_ep):
    probe.train()
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        loss = F.cross_entropy(probe(imgs), labels)
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"probe epoch {ep}: loss {loss.item():.3f}")
all_acc_dict["resnet18 probe"] = validate(probe, train_eval_loader, val_loader)
# TODO-END

# %% [markdown]
# ## Challenge: CNN vs MLP under a 3-pixel shift ★
# In ch 7 you measured how much a 3-pixel shift hurt the fully connected model.
#
# **Hypothesis:** the baseline CNN (`NetF`) loses **less than half** as many accuracy points from a 3-pixel shift as
# an MLP trained on the same data for the same number of epochs.
#
# **Why it might fail:** convolutions are translation-*equivariant*, but the book's CNN ends with a flatten +
# fully connected layer, which is position-specific. Only two 2× poolings provide a little invariance. (Your CV
# course found global pooling was what really bought shift robustness.)
#
# **Failure criterion:** reject if `drop_cnn ≥ 0.5 · drop_mlp`, where `drop = acc(shift 0) − acc(shift 3)`.
#
# Extension: add `nn.AdaptiveAvgPool2d(1)` before the classifier and repeat. Does it change the verdict?

# %%
# TODO-BEGIN
# TODO: train an MLP (3072→512→2, tanh) for N_EPOCHS with SGD lr=1e-2 on flattened images (wrap it:
#   nn.Sequential(nn.Flatten(), ...)). def shifted_loader(k): DataLoader of [(torch.roll(img, k, dims=2), l) ...].
#   For both models and k in 0..4 compute val accuracy (use validate's logic or a small helper). Print a table,
#   the two drops, and whether the hypothesis survived.
mlp = nn.Sequential(nn.Flatten(), nn.Linear(3072, 512), nn.Tanh(), nn.Linear(512, 2)).to(device)
print("--- MLP")
training_loop(N_EPOCHS, optim.SGD(mlp.parameters(), lr=1e-2), mlp, nn.CrossEntropyLoss(), train_loader)

def acc_on(model, data):
    model.eval(); correct = 0
    with torch.no_grad():
        for imgs, labels in DataLoader(data, batch_size=256):
            correct += (model(imgs.to(device)).argmax(1).cpu() == labels).sum().item()
    return correct / len(data)

table = {}
for k in range(5):
    data_k = [(torch.roll(im, k, dims=2), l) for im, l in cifar2_val]
    table[k] = (acc_on(mlp, data_k), acc_on(baseline_cnn, data_k))
    print(f"shift {k}px   MLP {table[k][0]:.3f}   CNN {table[k][1]:.3f}")
drop_mlp, drop_cnn = table[0][0] - table[3][0], table[0][1] - table[3][1]
print(f"drop MLP {drop_mlp:.3f}  drop CNN {drop_cnn:.3f}  hypothesis survived: {drop_cnn < 0.5 * drop_mlp}")
# TODO-END
