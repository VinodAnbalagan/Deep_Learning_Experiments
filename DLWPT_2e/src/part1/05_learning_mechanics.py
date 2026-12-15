# %% [markdown]
# # 05 · The mechanics of learning
# **Book chapter 5** · 💻 laptop · ⏱ ~3 h
#
# The whole of deep learning in one chapter, on a problem with **two** parameters. You find an unknown
# thermometer's units by fitting `t_c = w · t_u + b` to 11 readings. Every big model you will ever train uses the
# same loop; only the model and the data get larger.
#
# | Part | Topic | |
# |---|---|---|
# | 5.1 | The data, the model, the loss | 📖 |
# | 5.2 | Gradient by finite differences, then by the chain rule | 📖 |
# | 5.3 | The training loop; learning rate too big / too small | 📖 |
# | 5.4 | Normalising inputs, and *why* it helps (★ loss-landscape plot) | 📖+★ |
# | 5.5 | Autograd: `requires_grad`, `backward`, accumulation, `no_grad` | 📖 |
# | 5.6 | Optimizers: SGD, Adam | 📖 |
# | 5.7 | Train / validation split and overfitting; `set_grad_enabled` | 📖 |
# | 5.8 | ★ The computation graph: `grad_fn`, `detach`, `retain_graph`, `autograd.grad` | ★ |
# | 5.9 | ★ Write SGD-with-momentum yourself; learning-rate schedulers | ★ |
# | 5.10 | ★ Custom `autograd.Function` and `gradcheck` | ★ |
# | 5.11 | ★ `torch.func`: `grad`, `vmap`, Jacobians, forward-mode `jvp` | ★ |
# | Challenge | Linear vs quadratic thermometer (the book's exercise) | 📖 |

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
torch.set_printoptions(edgeitems=2, linewidth=75)
seed_everything(0)

# %% [markdown]
# ## 5.1 Data, model, loss 📖
# `t_c` are Celsius readings; `t_u` the same moments in unknown units. Model: a line. Loss: **mean squared
# error**. Squaring punishes big errors more than small ones and is smooth everywhere (unlike `|x|` at 0), which
# gradient descent likes.

# %%
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0, 8.0, 3.0, -4.0, 6.0, 13.0, 21.0])
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4])

# TODO-BEGIN
# TODO: define model(t_u, w, b) = w * t_u + b and loss_fn(t_p, t_c) = mean of squared differences.
#   With w = torch.ones(()), b = torch.zeros(()) (0-dim scalars), compute predictions and the loss.
#   Scatter-plot t_u vs t_c.
def model(t_u, w, b):
    return w * t_u + b

def loss_fn(t_p, t_c):
    squared_diffs = (t_p - t_c) ** 2
    return squared_diffs.mean()

w, b = torch.ones(()), torch.zeros(())
t_p = model(t_u, w, b)
print(t_p, loss_fn(t_p, t_c))
plt.scatter(t_u, t_c); plt.xlabel("unknown units"); plt.ylabel("Celsius"); plt.show()
#STUB def model(t_u, w, b): ...
#STUB def loss_fn(t_p, t_c): ...
# TODO-END

# %% [markdown]
# ## 5.2 Which way is downhill? 📖
# **Finite differences:** nudge `w` by ±δ and see how the loss changes: `(L(w+δ) − L(w−δ)) / 2δ`. Works, but needs
# 2 forward passes *per parameter*: hopeless for a million parameters.
#
# **Chain rule:** `dL/dw = dL/dt_p · dt_p/dw`. With `L = mean((t_p − t_c)²)`:
# `dL/dt_p = 2(t_p − t_c)/N`, `dt_p/dw = t_u`, `dt_p/db = 1`.

# %%
# TODO-BEGIN
# TODO: (a) finite differences with delta = 0.1 for w and for b; take one step w = w - 1e-2 * rate.
#   (b) write dloss_fn(t_p, t_c) = 2*(t_p - t_c)/t_p.size(0), dmodel_dw = t_u, dmodel_db = 1.0 and
#   grad_fn(t_u, t_c, t_p, w, b) returning torch.stack([dL/dw.sum(), dL/db.sum()]).
#   Check (a) and (b) agree at w=1, b=0 (they won't match exactly: finite differences are approximate).
delta = 0.1
w, b = torch.ones(()), torch.zeros(())
rate_w = (loss_fn(model(t_u, w + delta, b), t_c) - loss_fn(model(t_u, w - delta, b), t_c)) / (2.0 * delta)
rate_b = (loss_fn(model(t_u, w, b + delta), t_c) - loss_fn(model(t_u, w, b - delta), t_c)) / (2.0 * delta)

def dloss_fn(t_p, t_c):
    return 2 * (t_p - t_c) / t_p.size(0)

def dmodel_dw(t_u, w, b):
    return t_u

def dmodel_db(t_u, w, b):
    return 1.0

def grad_fn(t_u, t_c, t_p, w, b):
    dloss_dtp = dloss_fn(t_p, t_c)
    dloss_dw = dloss_dtp * dmodel_dw(t_u, w, b)
    dloss_db = dloss_dtp * dmodel_db(t_u, w, b)
    return torch.stack([dloss_dw.sum(), dloss_db.sum()])

print("finite diff:", rate_w.item(), rate_b.item())
print("analytic:   ", grad_fn(t_u, t_c, model(t_u, w, b), w, b))
#STUB def grad_fn(t_u, t_c, t_p, w, b): ...
# TODO-END

# %% [markdown]
# ## 5.3 The training loop 📖
# Repeat: forward → loss → gradient → `params -= lr * grad`. One pass over all data = one **epoch**.
#
# The learning rate is a step size. Too big: you overshoot the valley and bounce up the other side, each bounce
# bigger (divergence, loss → inf). Too small: you crawl.

# %%
# TODO-BEGIN
# TODO: training_loop(n_epochs, learning_rate, params, t_u, t_c, print_params=True): each epoch compute t_p,
#   loss, grad (with grad_fn), update params; print epoch/loss (and params, grad for the first few epochs);
#   return params. Stop early and print a warning if the loss becomes inf/nan.
#   Run 100 epochs with lr=1e-2 (diverges!) and with lr=1e-4 (stable but slow), params=torch.tensor([1.0, 0.0]).
def training_loop(n_epochs, learning_rate, params, t_u, t_c, print_params=True, verbose=True):
    for epoch in range(1, n_epochs + 1):
        w, b = params
        t_p = model(t_u, w, b)
        loss = loss_fn(t_p, t_c)
        grad = grad_fn(t_u, t_c, t_p, w, b)
        params = params - learning_rate * grad
        if not torch.isfinite(loss):
            print(f"Epoch {epoch}: loss is {loss.item()}, diverged!")
            break
        if verbose and (epoch in {1, 2, 3, 10, 11, 99, 100, 4000, 5000}):
            print(f"Epoch {epoch}, Loss {loss.item():.4f}")
            if print_params:
                print("    Params:", params, "  Grad:", grad)
    return params

training_loop(100, 1e-2, torch.tensor([1.0, 0.0]), t_u, t_c)
training_loop(100, 1e-4, torch.tensor([1.0, 0.0]), t_u, t_c)
#STUB def training_loop(n_epochs, learning_rate, params, t_u, t_c, print_params=True, verbose=True): ...
# TODO-END

# %% [markdown]
# ## 5.4 Normalising inputs 📖
# Look at the gradients above: the one for `w` is ~50× the one for `b`, because `t_u` is ~50 while `b`'s input is 1.
# One learning rate cannot suit both. The book's fix: `t_un = 0.1 * t_u`, putting the inputs near 1.

# %%
# TODO-BEGIN
# TODO: t_un = 0.1 * t_u. Train 5000 epochs, lr=1e-2, print_params=False. Then plot the data and the fitted line
#   (remember the model now takes t_un). The book gets roughly w≈5.37, b≈-17.3.
t_un = 0.1 * t_u
params = training_loop(5000, 1e-2, torch.tensor([1.0, 0.0]), t_un, t_c, print_params=False)
print(params)
t_p = model(t_un, *params)
plt.plot(t_u.numpy(), t_p.detach().numpy()); plt.plot(t_u.numpy(), t_c.numpy(), "o")
plt.xlabel("Temperature (°Fahrenheit)"); plt.ylabel("Temperature (°Celsius)"); plt.show()
#STUB t_un = 0.1 * t_u
# TODO-END

# %% [markdown]
# ★ **See it.** Plot the loss as a contour map over `(w, b)`, raw vs normalised inputs, with the gradient-descent
# path on top. With raw inputs the valley is a long thin canyon: the steepest direction points across the canyon,
# not along it, so descent zig-zags or diverges. Normalising makes the bowl rounder. This picture is *the* reason
# for input normalisation, BatchNorm (ch 8), and adaptive optimizers like Adam.

# %%
# TODO-BEGIN
# TODO: write a function path(x, lr, n) recording params after each step of plain gradient descent.
#   For x in (t_u, t_un): evaluate loss on a grid of w (e.g. linspace around the optimum) and b; contour-plot
#   log-loss and overlay the path. Use lr=1e-4 for raw (stable) and 1e-2 for normalised. Two subplots.
def path(x, lr, n):
    p = torch.tensor([1.0, 0.0]); pts = [p]
    for _ in range(n):
        p = p - lr * grad_fn(x, t_c, model(x, *p), *p); pts.append(p)
    return torch.stack(pts)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for a, x, lr, (wr, br), title in [(ax[0], t_u, 1e-4, ((-0.2, 1.2), (-40, 10)), "raw t_u, lr=1e-4"),
                                  (ax[1], t_un, 1e-2, ((-2, 12), (-40, 10)), "t_un = 0.1 t_u, lr=1e-2")]:
    W, B = torch.meshgrid(torch.linspace(*wr, 200), torch.linspace(*br, 200), indexing="ij")
    L = ((W[..., None] * x + B[..., None] - t_c) ** 2).mean(-1)
    a.contourf(W, B, L.log(), levels=30, cmap="viridis")
    pts = path(x, lr, 5000)
    a.plot(pts[:, 0], pts[:, 1], "r.-", ms=2); a.set_xlabel("w"); a.set_ylabel("b"); a.set_title(title)
plt.show()
# TODO-END

# %% [markdown]
# ## 5.5 Autograd 📖
# Writing `grad_fn` by hand does not scale. With `requires_grad=True`, PyTorch records every operation on the
# tensor and `loss.backward()` runs the chain rule backwards through that record, filling `params.grad`.
#
# Two traps the book highlights:
# 1. `.grad` **accumulates** (adds) across `backward()` calls. Zero it every iteration.
# 2. The update `params -= lr * grad` must not itself be recorded: wrap it in `torch.no_grad()`.

# %%
# TODO-BEGIN
# TODO: params = torch.tensor([1.0, 0.0], requires_grad=True); print params.grad is None.
#   loss = loss_fn(model(t_u, *params), t_c); loss.backward(); print params.grad (compare to grad_fn above).
#   Call backward again on a fresh forward pass WITHOUT zeroing: show the grad doubled. Then zero it.
params = torch.tensor([1.0, 0.0], requires_grad=True)
print(params.grad is None)
loss_fn(model(t_u, *params), t_c).backward()
print("autograd:", params.grad, " manual:", grad_fn(t_u, t_c, model(t_u, 1.0, 0.0), 1.0, 0.0))
loss_fn(model(t_u, *params), t_c).backward()
print("accumulated:", params.grad)
params.grad.zero_()
# TODO-END

# %%
# TODO-BEGIN
# TODO: autograd_training_loop(n_epochs, learning_rate, params, t_u, t_c): each epoch zero params.grad if not None,
#   forward, loss, backward, then under torch.no_grad(): params -= learning_rate * params.grad.
#   Print loss every 500 epochs. Run 5000 epochs on t_un with lr=1e-2; result should match 5.4.
def autograd_training_loop(n_epochs, learning_rate, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):
        if params.grad is not None:
            params.grad.zero_()
        loss = loss_fn(model(t_u, *params), t_c)
        loss.backward()
        with torch.no_grad():
            params -= learning_rate * params.grad
        if epoch % 500 == 0:
            print(f"Epoch {epoch}, Loss {loss.item():.4f}")
    return params

print(autograd_training_loop(5000, 1e-2, torch.tensor([1.0, 0.0], requires_grad=True), t_un, t_c))
# TODO-END

# %% [markdown]
# ## 5.6 Optimizers 📖
# `torch.optim` packages the update rule. You always do the same 3 calls: `optimizer.zero_grad()`,
# `loss.backward()`, `optimizer.step()`.
#
# **Adam** keeps a running average of each parameter's gradient (momentum) *and* of its squared gradient, and
# divides by the root of the latter. Each parameter effectively gets its own learning rate, so it copes with
# badly scaled inputs. The book shows it training on **raw** `t_u` with lr=1e-1.

# %%
# TODO-BEGIN
# TODO: print the optimizer names in dir(optim) that start with a capital letter.
#   optim_training_loop(n_epochs, optimizer, params, t_u, t_c) using zero_grad/backward/step; print every 500.
#   Run SGD(lr=1e-2) on t_un for 5000 epochs, then Adam(lr=1e-1) on raw t_u for 2000 epochs.
print([n for n in dir(optim) if n[0].isupper()])

def optim_training_loop(n_epochs, optimizer, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):
        loss = loss_fn(model(t_u, *params), t_c)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 500 == 0:
            print(f"Epoch {epoch}, Loss {loss.item():.4f}")
    return params

params = torch.tensor([1.0, 0.0], requires_grad=True)
print(optim_training_loop(5000, optim.SGD([params], lr=1e-2), params, t_un, t_c))
params = torch.tensor([1.0, 0.0], requires_grad=True)
print(optim_training_loop(2000, optim.Adam([params], lr=1e-1), params, t_u, t_c))
# TODO-END

# %% [markdown]
# ## 5.7 Validation and overfitting 📖
# A model that fits the training points perfectly may be useless on new ones (**overfitting**). The only way to
# know is to hold some data out. Watch both losses:
#
# | train loss | val loss | diagnosis |
# |---|---|---|
# | ↓ | ↓ | learning |
# | ↓ | ↑ | overfitting: less capacity, more data, regularise |
# | flat high | flat high | underfitting: more capacity or train longer |
#
# Validation forward passes don't need a graph: `torch.no_grad()` (or `set_grad_enabled(False)`) saves memory and time.

# %%
# TODO-BEGIN
# TODO: shuffle indices with torch.randperm, n_val = int(0.2 * n). Split t_u/t_c into train/val (normalised x0.1).
#   training_loop_val(n_epochs, optimizer, params, train_t_u, val_t_u, train_t_c, val_t_c): compute train loss
#   (with grad) and val loss (under torch.no_grad()), step on train only; record both; print every 500.
#   Assert val_loss.requires_grad is False. Run 3000 epochs SGD lr=1e-2, plot both curves (log y).
n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)
shuffled = torch.randperm(n_samples)
train_idx, val_idx = shuffled[:-n_val], shuffled[-n_val:]
train_t_un, val_t_un = 0.1 * t_u[train_idx], 0.1 * t_u[val_idx]
train_t_c, val_t_c = t_c[train_idx], t_c[val_idx]

def training_loop_val(n_epochs, optimizer, params, train_t_u, val_t_u, train_t_c, val_t_c):
    hist = []
    for epoch in range(1, n_epochs + 1):
        train_loss = loss_fn(model(train_t_u, *params), train_t_c)
        with torch.no_grad():
            val_loss = loss_fn(model(val_t_u, *params), val_t_c)
            assert val_loss.requires_grad is False
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()
        hist.append((train_loss.item(), val_loss.item()))
        if epoch <= 3 or epoch % 500 == 0:
            print(f"Epoch {epoch}, Training loss {train_loss.item():.4f}, Validation loss {val_loss.item():.4f}")
    return params, hist

params = torch.tensor([1.0, 0.0], requires_grad=True)
params, hist = training_loop_val(3000, optim.SGD([params], lr=1e-2), params, train_t_un, val_t_un, train_t_c, val_t_c)
plt.semilogy([h[0] for h in hist], label="train"); plt.semilogy([h[1] for h in hist], label="val")
plt.legend(); plt.xlabel("epoch"); plt.show()
# TODO-END

# %% [markdown]
# The book's last refinement: one `calc_forward(t_u, t_c, is_train)` using `torch.set_grad_enabled(is_train)`, so
# the same code path serves training and validation.

# %%
# TODO-BEGIN
# TODO: write calc_forward(t_u, t_c, is_train) with torch.set_grad_enabled(is_train) and return the loss.
#   Show calc_forward(train..., True).requires_grad is True and calc_forward(val..., False).requires_grad is False.
def calc_forward(t_u, t_c, is_train):
    with torch.set_grad_enabled(is_train):
        return loss_fn(model(t_u, *params), t_c)

print(calc_forward(train_t_un, train_t_c, True).requires_grad, calc_forward(val_t_un, val_t_c, False).requires_grad)
# TODO-END

# %% [markdown]
# ## 5.8 ★ Inside the computation graph
# Every tensor produced from a `requires_grad` tensor has a `grad_fn`: a node pointing back to the op that made it,
# whose `next_functions` point further back. `backward()` walks this graph from the loss to the leaves.
#
# - **leaf** tensors (you created them) get `.grad`; intermediate ones don't (unless you call `.retain_grad()`).
# - `x.detach()` gives a tensor with the same data but cut off from the graph ("treat this as a constant").
# - The graph is freed after `backward()`; to call it twice, pass `retain_graph=True`.
# - `torch.autograd.grad(out, inputs)` returns gradients instead of writing to `.grad`, and with
#   `create_graph=True` you can differentiate again (second derivatives, used in meta-learning and physics losses).

# %%
# TODO-BEGIN
# TODO: x = torch.tensor(2.0, requires_grad=True); y = x**3; z = y * 4 + x.
#   Print z.grad_fn, z.grad_fn.next_functions, x.is_leaf, y.is_leaf.
#   dz/dx via torch.autograd.grad(z, x, create_graph=True) (should be 12x²+1 = 49);
#   then d²z/dx² via a second autograd.grad (should be 24x = 48).
#   Show detach: w = y.detach() * x; dw/dx is y's value (8), not 3x²·x + ...
#   Show calling z.backward() twice raises without retain_graph=True.
x = torch.tensor(2.0, requires_grad=True)
y = x ** 3
z = y * 4 + x
print(z.grad_fn, z.grad_fn.next_functions, x.is_leaf, y.is_leaf)
(dz,) = torch.autograd.grad(z, x, create_graph=True)
(d2z,) = torch.autograd.grad(dz, x)
print("dz/dx", dz.item(), "d2z/dx2", d2z.item())
w_ = y.detach() * x
(dw,) = torch.autograd.grad(w_, x)
print("d(detach(y)*x)/dx =", dw.item())
z = (x ** 3) * 4 + x
z.backward(retain_graph=True); z.backward()
print("two backward calls with retain_graph: grad =", x.grad.item())
z = (x ** 3) * 4 + x
z.backward()
try:
    z.backward()
except RuntimeError as e:
    print("second backward without retain_graph:", str(e)[:70])
# TODO-END

# %% [markdown]
# ## 5.9 ★ Write your own optimizer; learning-rate schedules
# SGD with momentum keeps a "velocity" `v ← μ v + g` and steps `p ← p − lr · v`. A ball rolling downhill: it
# speeds up along a consistent slope and smooths out zig-zags. Writing it once makes `torch.optim` stop being magic.
#
# **Schedulers** change the learning rate during training: big steps early to make progress, small steps late to
# settle into the minimum. `StepLR`, `CosineAnnealingLR`, `OneCycleLR` are the common ones; call
# `scheduler.step()` once per epoch (or per batch for OneCycle).

# %%
# TODO-BEGIN
# TODO: class MySGD(torch.optim.Optimizer) with __init__(params, lr, momentum=0.0) calling
#   super().__init__(params, dict(lr=lr, momentum=momentum)), and step() that for each group/param with a grad:
#   keeps state["v"] (init zeros_like), v.mul_(momentum).add_(p.grad), p.add_(v, alpha=-lr).  Use @torch.no_grad().
#   Verify: 200 steps of MySGD(lr=1e-2, momentum=0.9) and torch.optim.SGD(same) on t_un give identical params.
class MySGD(torch.optim.Optimizer):
    def __init__(self, params, lr, momentum=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "v" not in state:
                    state["v"] = torch.zeros_like(p)
                v = state["v"]
                v.mul_(group["momentum"]).add_(p.grad)
                p.add_(v, alpha=-group["lr"])

def run(opt_cls, n=200):
    p = torch.tensor([1.0, 0.0], requires_grad=True)
    opt = opt_cls([p], lr=1e-2, momentum=0.9)
    for _ in range(n):
        opt.zero_grad(); loss_fn(model(t_un, *p), t_c).backward(); opt.step()
    return p.detach()

print(run(MySGD), run(optim.SGD))
assert torch.allclose(run(MySGD), run(optim.SGD))
# TODO-END

# %%
# TODO-BEGIN
# TODO: plot the learning rate over 100 "epochs" for StepLR(step_size=30, gamma=0.1),
#   CosineAnnealingLR(T_max=100) and OneCycleLR(max_lr=0.1, total_steps=100) (each on a fresh SGD with lr=0.1).
#   Read lr with scheduler.get_last_lr()[0] before each scheduler.step() (call optimizer.step() first to avoid a warning).
from torch.optim import lr_scheduler as S
fig = plt.figure(figsize=(7, 3))
for name, make in [("StepLR", lambda o: S.StepLR(o, step_size=30, gamma=0.1)),
                   ("Cosine", lambda o: S.CosineAnnealingLR(o, T_max=100)),
                   ("OneCycle", lambda o: S.OneCycleLR(o, max_lr=0.1, total_steps=100))]:
    o = optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    s = make(o); lrs = []
    for _ in range(100):
        lrs.append(s.get_last_lr()[0]); o.step(); s.step()
    plt.plot(lrs, label=name)
plt.legend(); plt.xlabel("epoch"); plt.ylabel("lr"); plt.show()
# TODO-END

# %% [markdown]
# ## 5.10 ★ Custom autograd functions
# Sometimes you need a backward pass PyTorch cannot derive, or a *different* one on purpose. Classic example: the
# **straight-through estimator**. `round()` has zero gradient almost everywhere, so a network with quantisation
# cannot learn; STE rounds in the forward pass but pretends it was the identity in the backward pass. (This is
# also the doorway to the "learning rules beyond backprop" you are interested in: in `backward` you can return
# *any* signal you like.)
#
# `torch.autograd.gradcheck` compares your analytic backward to finite differences (in float64).

# %%
# TODO-BEGIN
# TODO: (a) class MyExp(torch.autograd.Function): forward(ctx, x): out = x.exp(); ctx.save_for_backward(out);
#   backward(ctx, g): (out,) = ctx.saved_tensors; return g * out.  Check with
#   torch.autograd.gradcheck(MyExp.apply, (torch.randn(5, dtype=torch.double, requires_grad=True),)).
#   (b) class RoundSTE(Function): forward returns x.round(); backward returns g unchanged.
#   Show x.round().sum().backward() gives zero grad, while RoundSTE.apply(x).sum().backward() gives ones.
class MyExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = x.exp()
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (out,) = ctx.saved_tensors
        return grad_out * out

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.round()

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out

print("gradcheck:", torch.autograd.gradcheck(MyExp.apply, (torch.randn(5, dtype=torch.double, requires_grad=True),)))
x = torch.tensor([0.2, 1.7, -0.6], requires_grad=True)
x.round().sum().backward(); print("round grad:", x.grad)
x.grad = None
RoundSTE.apply(x).sum().backward(); print("STE grad:  ", x.grad)
# TODO-END

# %% [markdown]
# ## 5.11 ★ `torch.func`: functional transforms (JAX-style)
# `torch.func` treats gradients as **function transforms**:
# - `grad(f)` returns a new function computing ∇f
# - `vmap(f)` vectorises `f` over a batch dimension (no Python loop)
# - `jacrev` / `jacfwd` give full Jacobians; `jvp` is **forward-mode** AD (derivative along one direction in one
#   pass, cheap when inputs are few and outputs many)
# - `functional_call(model, params_dict, x)` runs an `nn.Module` with parameters you pass in
#
# Uses you will meet: per-sample gradients (differential privacy, influence functions), Jacobian regularisation,
# Hessian-vector products, physics-informed losses, and forward-gradient learning (a backprop-free learning rule).

# %%
# TODO-BEGIN
# TODO: from torch.func import grad, vmap, jacrev, jvp.
#   (a) Define L(p) = loss_fn(model(t_un, p[0], p[1]), t_c); print grad(L)(torch.tensor([1., 0.])) and compare
#       with the autograd result.
#   (b) Per-sample gradients: def l1(p, x, y): return (model(x, p[0], p[1]) - y)**2;
#       vmap(grad(l1), in_dims=(None, 0, 0))(p, t_un, t_c) → shape [11, 2]. Their mean equals grad(L)(p).
#   (c) Hessian of L: jacrev(grad(L))(p) (2x2). (d) jvp(L, (p,), (v,)) with v = [1., 0.]: its tangent equals
#       grad(L)(p)[0] (directional derivative along w).
from torch.func import grad, vmap, jacrev, jvp
p = torch.tensor([1.0, 0.0])
L = lambda p: loss_fn(model(t_un, p[0], p[1]), t_c)
g = grad(L)(p)
print("grad:", g)
l1 = lambda p, x, y: (model(x, p[0], p[1]) - y) ** 2
per_sample = vmap(grad(l1), in_dims=(None, 0, 0))(p, t_un, t_c)
print(per_sample.shape, torch.allclose(per_sample.mean(0), g, atol=1e-5))
print("Hessian:\n", jacrev(grad(L))(p))
_, tangent = jvp(L, (p,), (torch.tensor([1.0, 0.0]),))
print("jvp:", tangent.item(), " grad[0]:", g[0].item())
# TODO-END

# %% [markdown]
# ## Challenge: linear vs quadratic thermometer 📖 (the book's exercise, made rigorous)
# The book asks you to redefine the model as `w2 · t_u² + w1 · t_u + b` and compare.
#
# **Hypothesis:** the quadratic model reaches a lower *training* loss than the linear one, but **not** a lower
# *validation* loss, because the true relationship (a unit conversion) is linear; the extra parameter only fits
# the measurement noise.
#
# **Experiment:** both models, Adam (lr 0.1), 5000 epochs on `t_un`. Because 11 points is tiny, a single
# train/val split is luck. Use **leave-one-out**: 11 fits, each validating on one held-out point; compare mean
# validation loss.
#
# **Failure criterion:** reject if the quadratic model's mean leave-one-out validation loss is lower than the
# linear model's, or if its training loss is not lower.

# %%
# TODO-BEGIN
# TODO: def lin(x, p): p[0]*x + p[1];  def quad(x, p): p[0]*x**2 + p[1]*x + p[2].
#   fit(f, n_params, x, y): params zeros(n) requires_grad, Adam lr=0.1, 5000 steps (1000 if FAST); return params.
#   For each i in range(11): train on all but i, record train loss and squared error on point i.
#   Print mean train/val loss for both models and whether the hypothesis survived.
lin = lambda x, p: p[0] * x + p[1]
quad = lambda x, p: p[0] * x ** 2 + p[1] * x + p[2]

def fit(f, n, x, y, steps=1000 if FAST else 5000):
    p = torch.zeros(n, requires_grad=True)
    opt = optim.Adam([p], lr=0.1)
    for _ in range(steps):
        opt.zero_grad(); loss_fn(f(x, p), y).backward(); opt.step()
    return p.detach()

summary = {}
for name, f, n in [("linear", lin, 2), ("quadratic", quad, 3)]:
    tr_losses, va_losses = [], []
    for i in range(len(t_un)):
        m = torch.arange(len(t_un)) != i
        p = fit(f, n, t_un[m], t_c[m])
        tr_losses.append(loss_fn(f(t_un[m], p), t_c[m]).item())
        va_losses.append(((f(t_un[i], p) - t_c[i]) ** 2).item())
    summary[name] = (np.mean(tr_losses), np.mean(va_losses))
    print(f"{name:10s} train {summary[name][0]:.3f}   LOO val {summary[name][1]:.3f}")
survived = summary["quadratic"][0] < summary["linear"][0] and summary["quadratic"][1] >= summary["linear"][1]
print("hypothesis survived:", survived)
# TODO-END
