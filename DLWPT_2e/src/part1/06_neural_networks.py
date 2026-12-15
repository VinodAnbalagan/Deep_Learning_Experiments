# %% [markdown]
# # 06 · Using a neural network to fit the data
# **Book chapter 6** · 💻 laptop · ⏱ ~2.5 h
#
# Same thermometer, but now the model is a small neural network built from `torch.nn`. The chapter teaches the
# building blocks you will use for everything else: `nn.Module`, `nn.Linear`, activation functions,
# `nn.Sequential`, parameters, and subclassing.
#
# | Part | Topic | |
# |---|---|---|
# | 6.1 | Artificial neurons and activation functions | 📖 |
# | 6.2 | `nn.Linear`, `__call__` vs `forward`, batching | 📖 |
# | 6.3 | Training an `nn` model with `nn.MSELoss` | 📖 |
# | 6.4 | `nn.Sequential`, inspecting parameters, naming layers | 📖 |
# | 6.5 | Comparing to the linear model; the hidden-size exercise | 📖 |
# | 6.6 | Subclassing `nn.Module`; the functional API | 📖 |
# | 6.7 | ★ Build `Linear` from scratch with `nn.Parameter` | ★ |
# | 6.8 | ★ Parameters vs buffers; `ModuleList` (and the plain-list bug) | ★ |
# | 6.9 | ★ Initialisation and why it matters for deep nets | ★ |
# | 6.10 | ★ `state_dict`, hooks, `torchinfo` summaries | ★ |
# | Challenge | How many hidden neurons? | 📖 |

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

from collections import OrderedDict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
torch.set_printoptions(edgeitems=2, linewidth=75)
seed_everything(0)

t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0]).unsqueeze(1)
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]).unsqueeze(1)
# The unsqueeze(1) gives shape [11, 1]: 11 samples (batch dim) x 1 feature. nn layers ALWAYS expect a batch dim.

n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)
shuffled = torch.randperm(n_samples)
train_indices, val_indices = shuffled[:-n_val], shuffled[-n_val:]
t_u_train, t_c_train = t_u[train_indices], t_c[train_indices]
t_u_val, t_c_val = t_u[val_indices], t_c[val_indices]
t_un_train, t_un_val = 0.1 * t_u_train, 0.1 * t_u_val

# %% [markdown]
# ## 6.1 Activation functions 📖
# A neuron computes `o = f(w·x + b)`. Without the non-linearity `f`, stacking layers is pointless: a linear function
# of a linear function is still linear. With it, enough neurons can approximate any continuous function.
#
# Good activations are (a) non-linear, (b) differentiable almost everywhere, (c) have a region where the gradient
# is not tiny. Sigmoid/Tanh *saturate* (flat tails, gradient ≈ 0); ReLU doesn't for positive inputs, which is a big
# reason deep nets became trainable.

# %%
# TODO-BEGIN
# TODO: input_t = torch.arange(-3, 3.1, 0.1). Plot, in a grid of subplots, these activations:
#   Tanh, Hardtanh, Sigmoid, Softplus, ReLU, ReLU6, LeakyReLU(0.1), ELU, and ★ modern ones GELU, SiLU.
#   Then plot their derivatives too (use autograd: x.requires_grad_(), y.sum().backward(), x.grad).
input_t = torch.arange(-3, 3.1, 0.1)
activation_list = [nn.Tanh(), nn.Hardtanh(), nn.Sigmoid(), nn.Softplus(), nn.ReLU(), nn.ReLU6(),
                   nn.LeakyReLU(0.1), nn.ELU(), nn.GELU(), nn.SiLU()]
fig, axes = plt.subplots(2, 5, figsize=(16, 6))
for ax, act in zip(axes.flat, activation_list):
    x = input_t.clone().requires_grad_()
    y = act(x); y.sum().backward()
    ax.plot(input_t, y.detach(), label="f(x)"); ax.plot(input_t, x.grad, "--", label="f'(x)")
    ax.set_title(type(act).__name__); ax.grid(True)
axes[0, 0].legend(); plt.tight_layout(); plt.show()
# TODO-END

# %% [markdown]
# The book's intuition for why a few tanh units can fit almost anything: each unit is a smoothed step you can
# shift (bias), stretch (weight) and flip (sign). Adding them builds bumps, and bumps build any shape.

# %%
# TODO-BEGIN
# TODO: a = tanh(-2x - 1.25), b = tanh(x + 0.75), c = tanh(4x + 0.3), d = tanh(-3x - 1.5).
#   Plot a, b, c, d and the combinations a+b, c+d, a+b-c-d on input_t.
a = lambda x: torch.tanh(-2 * x - 1.25)
b = lambda x: torch.tanh(1 * x + 0.75)
c = lambda x: torch.tanh(4 * x + 0.3)
d = lambda x: torch.tanh(-3 * x - 1.5)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for f, n in [(a, "a"), (b, "b"), (c, "c"), (d, "d")]:
    ax[0].plot(input_t, f(input_t), label=n)
ax[1].plot(input_t, a(input_t) + b(input_t), label="a+b")
ax[1].plot(input_t, c(input_t) + d(input_t), label="c+d")
ax[1].plot(input_t, a(input_t) + b(input_t) - c(input_t) - d(input_t), label="a+b-c-d")
for x_ in ax: x_.legend(); x_.grid(True)
plt.show()
# TODO-END

# %% [markdown]
# ## 6.2 `nn.Linear` 📖
# Every `nn.Module` is callable: `module(x)` runs `__call__`, which runs hooks and then `forward`. **Never call
# `.forward(x)` directly**: you'd silently skip hooks.

# %%
# TODO-BEGIN
# TODO: linear_model = nn.Linear(1, 1); call it on t_un_val; print .weight and .bias.
#   Call it on torch.ones(1) and on torch.ones(10, 1) (a batch of 10). Print list(linear_model.parameters()).
linear_model = nn.Linear(1, 1)
print(linear_model(t_un_val))
print(linear_model.weight, linear_model.bias)
print(linear_model(torch.ones(1)), linear_model(torch.ones(10, 1)).shape)
print(list(linear_model.parameters()))
# TODO-END

# %% [markdown]
# ## 6.3 Training an `nn` model 📖

# %%
# TODO-BEGIN
# TODO: training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val, t_c_train, t_c_val): train step on
#   train data, val loss under no_grad; print at epoch 1 and every 1000. Return the model.
#   Train nn.Linear(1,1) with SGD lr=1e-2 for 3000 epochs using nn.MSELoss(). Print weight and bias
#   (should be close to ch 5's w≈5.4, b≈-17).
def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val, t_c_train, t_c_val, verbose=True):
    for epoch in range(1, n_epochs + 1):
        loss_train = loss_fn(model(t_u_train), t_c_train)
        with torch.no_grad():
            loss_val = loss_fn(model(t_u_val), t_c_val)
        optimizer.zero_grad()
        loss_train.backward()
        optimizer.step()
        if verbose and (epoch == 1 or epoch % 1000 == 0):
            print(f"Epoch {epoch}, Training loss {loss_train.item():.4f}, Validation loss {loss_val.item():.4f}")
    return model

linear_model = nn.Linear(1, 1)
training_loop(3000, optim.SGD(linear_model.parameters(), lr=1e-2), linear_model, nn.MSELoss(),
              t_un_train, t_un_val, t_c_train, t_c_val)
print(linear_model.weight, linear_model.bias)
#STUB def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val, t_c_train, t_c_val, verbose=True): ...
# TODO-END

# %% [markdown]
# ## 6.4 `nn.Sequential` 📖
# 1 input → 13 hidden tanh units → 1 output. Name the layers with an `OrderedDict` so you can refer to them.

# %%
# TODO-BEGIN
# TODO: seq_model = nn.Sequential(nn.Linear(1, 13), nn.Tanh(), nn.Linear(13, 1)); print it and the shapes of its params.
#   Print named_parameters(). Rebuild it with OrderedDict names: hidden_linear, hidden_activation, output_linear
#   (the book uses 8 hidden units in this version).
#   Access seq_model.output_linear.bias.
#   Train with SGD lr=1e-3 for 5000 epochs; print output and hidden_linear.weight.grad at the end.
seq_model = nn.Sequential(nn.Linear(1, 13), nn.Tanh(), nn.Linear(13, 1))
print(seq_model)
print([p.shape for p in seq_model.parameters()])
for name, param in seq_model.named_parameters():
    print(name, param.shape)
seq_model = nn.Sequential(OrderedDict([
    ("hidden_linear", nn.Linear(1, 8)),
    ("hidden_activation", nn.Tanh()),
    ("output_linear", nn.Linear(8, 1)),
]))
print(seq_model.output_linear.bias)
training_loop(5000, optim.SGD(seq_model.parameters(), lr=1e-3), seq_model, nn.MSELoss(),
              t_un_train, t_un_val, t_c_train, t_c_val)
print("output", seq_model(t_un_val))
print("answer", t_c_val)
print("hidden", seq_model.hidden_linear.weight.grad)
# TODO-END

# %% [markdown]
# ## 6.5 Compare with the linear model 📖
# Plot the data, the network's predictions over a range, and the linear fit.

# %%
# TODO-BEGIN
# TODO: t_range = torch.arange(20., 90.).unsqueeze(1). Plot t_u vs t_c (circles), seq_model(0.1*t_range) as a line,
#   and seq_model(0.1*t_u) as crosses, plus the linear model's line.
t_range = torch.arange(20.0, 90.0).unsqueeze(1)
plt.xlabel("Fahrenheit"); plt.ylabel("Celsius")
plt.plot(t_u.numpy(), t_c.numpy(), "o")
plt.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), "c-", label="MLP")
plt.plot(t_range.numpy(), linear_model(0.1 * t_range).detach().numpy(), "k--", label="linear")
plt.plot(t_u.numpy(), seq_model(0.1 * t_u).detach().numpy(), "kx")
plt.legend(); plt.show()
# TODO-END

# %% [markdown]
# ## 6.6 Subclassing `nn.Module` 📖
# `nn.Sequential` is enough for a straight pipe. As soon as you need branches, skip connections, or two inputs,
# you subclass `nn.Module`: create submodules in `__init__`, wire them in `forward`. Any `nn.Module` assigned as
# an attribute is **registered** automatically, so `.parameters()` finds it.
#
# Layers without parameters (activations, pooling) can be called from `torch.nn.functional` in `forward`
# instead of being created as modules.

# %%
# TODO-BEGIN
# TODO: class SubclassModel(nn.Module) with hidden_linear (1→13), hidden_activation (Tanh), output_linear (13→1).
#   class SubclassFunctionalModel(nn.Module): same but calls torch.tanh in forward (no activation module).
#   For seq/namedseq/subclass/functional versions, print the param shapes and check all have the same count.
class SubclassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_linear = nn.Linear(1, 13)
        self.hidden_activation = nn.Tanh()
        self.output_linear = nn.Linear(13, 1)

    def forward(self, x):
        return self.output_linear(self.hidden_activation(self.hidden_linear(x)))

class SubclassFunctionalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_linear = nn.Linear(1, 14)
        self.output_linear = nn.Linear(14, 1)

    def forward(self, x):
        return self.output_linear(torch.tanh(self.hidden_linear(x)))

models_ = {
    "seq": nn.Sequential(nn.Linear(1, 13), nn.Tanh(), nn.Linear(13, 1)),
    "namedseq": nn.Sequential(OrderedDict([("hidden_linear", nn.Linear(1, 13)), ("hidden_activation", nn.Tanh()),
                                           ("output_linear", nn.Linear(13, 1))])),
    "subclass": SubclassModel(),
    "functional": SubclassFunctionalModel(),
}
for name, m in models_.items():
    print(f"{name:10s}", [(n, tuple(p.shape)) for n, p in m.named_parameters()], count_params(m))
# TODO-END

# %% [markdown]
# (Note `SubclassFunctionalModel` uses 14 hidden units, as in the book, so its count differs by design.)
#
# ## 6.7 ★ `Linear` from scratch
# A layer is just tensors wrapped in `nn.Parameter` (which marks them as learnable and registers them) plus a
# `forward`. `nn.Linear` computes `x @ W.T + b` with `W` of shape `[out, in]`. Initialise like PyTorch does:
# uniform in ±1/√in.

# %%
# TODO-BEGIN
# TODO: class MyLinear(nn.Module): __init__(in_f, out_f): self.weight = nn.Parameter(torch.empty(out_f, in_f)),
#   self.bias = nn.Parameter(torch.empty(out_f)); init both with uniform_(-k, k), k = 1/sqrt(in_f).
#   forward: x @ self.weight.T + self.bias.
#   Copy weights from an nn.Linear(4, 3) (with torch.no_grad(): copy_) and assert outputs match on randn(5, 4).
class MyLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        k = 1 / in_features ** 0.5
        nn.init.uniform_(self.weight, -k, k); nn.init.uniform_(self.bias, -k, k)

    def forward(self, x):
        return x @ self.weight.T + self.bias

ref, mine = nn.Linear(4, 3), MyLinear(4, 3)
with torch.no_grad():
    mine.weight.copy_(ref.weight); mine.bias.copy_(ref.bias)
x = torch.randn(5, 4)
assert torch.allclose(ref(x), mine(x))
print([n for n, _ in mine.named_parameters()])
# TODO-END

# %% [markdown]
# ## 6.8 ★ Parameters, buffers, and the plain-list bug
# - **Parameter**: learnable, returned by `.parameters()`, saved in `state_dict`.
# - **Buffer** (`register_buffer`): *not* learnable but part of the model's state, saved in `state_dict` and moved
#   by `.to(device)`. Example: BatchNorm's running mean.
# - Submodules stored in a **plain Python list** are invisible to PyTorch (no parameters, not moved to GPU, not
#   saved). Use `nn.ModuleList` / `nn.ModuleDict`.

# %%
# TODO-BEGIN
# TODO: class Broken(nn.Module) storing [nn.Linear(4,4) for _ in range(3)] in a plain list;
#   class Fixed(nn.Module) storing them in nn.ModuleList. Print count_params of both.
#   class Normalizer(nn.Module) with register_buffer("mean", torch.zeros(4)) and forward x - self.mean;
#   print its parameters (none) and its state_dict keys (has mean).
class Broken(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(3)]

class Fixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(3))

class Normalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(4))

    def forward(self, x):
        return x - self.mean

print("Broken params:", count_params(Broken()), " Fixed params:", count_params(Fixed()))
nrm = Normalizer()
print(list(nrm.parameters()), list(nrm.state_dict().keys()))
# TODO-END

# %% [markdown]
# ## 6.9 ★ Initialisation
# Each layer multiplies the signal by its weights. If weights are a bit too big, activations grow layer by layer
# and explode; too small, they shrink to zero and gradients vanish. Good init keeps the activation variance ≈
# constant through depth:
# - **Xavier/Glorot** (for tanh/sigmoid): `Var(W) = 2/(fan_in + fan_out)`
# - **Kaiming/He** (for ReLU, which zeroes half the signal): `Var(W) = 2/fan_in`
#
# Experiment: push random data through 50 layers and watch the activation std per layer.

# %%
# TODO-BEGIN
# TODO: def act_stds(init, nonlin, depth=50, width=256): x = randn(1024, width); for each layer make
#   W = torch.empty(width, width), apply init (a function), x = nonlin(x @ W.T); record x.std().
#   Compare: N(0,1) init with tanh, N(0, 0.01) with tanh, xavier_normal_ with tanh, kaiming_normal_ (relu) with relu,
#   N(0, 0.01) with relu. Plot std vs layer on a log y-axis.
def act_stds(init, nonlin, depth=50, width=256):
    x = torch.randn(1024, width); stds = []
    for _ in range(depth):
        W = torch.empty(width, width); init(W)
        x = nonlin(x @ W.T); stds.append(x.std().item())
    return stds

configs = {
    "N(0,1) + tanh": (lambda W: nn.init.normal_(W, 0, 1), torch.tanh),
    "N(0,0.01) + tanh": (lambda W: nn.init.normal_(W, 0, 0.01), torch.tanh),
    "xavier + tanh": (lambda W: nn.init.xavier_normal_(W, gain=nn.init.calculate_gain("tanh")), torch.tanh),
    "N(0,0.01) + relu": (lambda W: nn.init.normal_(W, 0, 0.01), torch.relu),
    "kaiming + relu": (lambda W: nn.init.kaiming_normal_(W, nonlinearity="relu"), torch.relu),
}
for name, (init, nl) in configs.items():
    plt.semilogy(np.maximum(act_stds(init, nl), 1e-30), label=name)
plt.xlabel("layer"); plt.ylabel("activation std"); plt.legend(); plt.show()
# TODO-END

# %% [markdown]
# ## 6.10 ★ `state_dict`, hooks, summaries
# - `model.state_dict()` is an ordered dict `name → tensor` (parameters + buffers). That is what you save.
# - A **forward hook** `module.register_forward_hook(fn)` runs `fn(module, input, output)` after each forward:
#   perfect for inspecting activations without editing the model. Remove it with the returned handle.
# - `torchinfo.summary(model, input_size=...)` prints a layer table with output shapes and parameter counts.

# %%
# TODO-BEGIN
# TODO: print seq_model.state_dict() keys and shapes. Register a forward hook on seq_model.hidden_activation that
#   stores the output's mean and std in a dict; run the model on t_un_val; print; remove the hook.
#   from torchinfo import summary; summary(SubclassModel(), input_size=(11, 1)).
for k, v in seq_model.state_dict().items():
    print(k, tuple(v.shape))
stats = {}
h = seq_model.hidden_activation.register_forward_hook(
    lambda mod, inp, out: stats.update(mean=out.mean().item(), std=out.std().item()))
seq_model(t_un_val)
h.remove()
print("hidden activation stats:", stats)
from torchinfo import summary
print(summary(SubclassModel(), input_size=(11, 1), verbose=0))
# TODO-END

# %% [markdown]
# ## Challenge: how many hidden neurons? 📖 (the book's exercise)
# The book suggests varying the hidden layer size and seeing what happens.
#
# **Hypothesis:** for this 11-point, essentially-linear dataset, validation loss *does not* improve as the hidden
# layer grows beyond 8 units; with 200 units the model fits noise, so its mean leave-one-out validation loss is
# **higher** than with 8 units.
#
# **Experiment:** hidden sizes [1, 2, 8, 32, 200]. Adam lr 1e-2, 3000 epochs, inputs `0.1·t_u`. Leave-one-out over
# the 11 points (FAST: 3 folds).
#
# **Failure criterion:** reject if the 200-unit model's mean LOO validation loss is ≤ the 8-unit model's.
#
# Before running, also predict: does training loss keep falling with size? What would *change* the answer
# (more data, weight decay, early stopping)?

# %%
# TODO-BEGIN
# TODO: make_mlp(h) = Sequential(Linear(1,h), Tanh(), Linear(h,1)). For each size and each LOO fold: seed, fit
#   with Adam (use your training_loop with verbose=False), record final train loss and the squared error on the
#   held-out point. Print a table (size, mean train, mean val) and whether the hypothesis survived.
#   Plot all fitted curves for one fold over t_range.
t_un = 0.1 * t_u
folds = range(3) if FAST else range(n_samples)
epochs = 500 if FAST else 3000
res, curves = {}, {}
for h in [1, 2, 8, 32, 200]:
    tr, va = [], []
    for i in folds:
        torch.manual_seed(i)
        m = torch.arange(n_samples) != i
        net = nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, 1))
        training_loop(epochs, optim.Adam(net.parameters(), lr=1e-2), net, nn.MSELoss(),
                      t_un[m], t_un[~m], t_c[m], t_c[~m], verbose=False)
        with torch.no_grad():
            tr.append(F.mse_loss(net(t_un[m]), t_c[m]).item()); va.append(F.mse_loss(net(t_un[~m]), t_c[~m]).item())
        if i == 0:
            curves[h] = net(0.1 * t_range).detach()
    res[h] = (np.mean(tr), np.mean(va))
    print(f"hidden {h:4d}  train {res[h][0]:7.3f}  LOO val {res[h][1]:7.3f}")
print("hypothesis survived:", res[200][1] > res[8][1])
plt.plot(t_u, t_c, "ko")
for h, cv in curves.items():
    plt.plot(t_range, cv, label=f"h={h}")
plt.legend(); plt.show()
# TODO-END
