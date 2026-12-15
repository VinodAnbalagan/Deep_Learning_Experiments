# %% [markdown]
# # 03 · It starts with a tensor
# **Book chapter 3** · 💻 laptop · ⏱ ~3 h (do not rush this one: every later chapter is tensor manipulation)
#
# A tensor is an n-dimensional array of numbers **plus metadata** (shape, stride, dtype, device) that tells
# PyTorch how to read a flat block of memory. Once you see tensors as *views onto storage*, everything about
# `view`, `transpose`, `contiguous` and "why did changing this tensor change that one?" becomes obvious.
#
# | Part | Topic | |
# |---|---|---|
# | 3.1 | From Python lists to tensors; indexing | 📖 |
# | 3.2 | Shapes, `zeros`, 2-D indexing | 📖 |
# | 3.3 | Storage, offset, size, stride | 📖 |
# | 3.4 | Transpose without copying; contiguity | 📖 |
# | 3.5 | dtypes and conversions | 📖 |
# | 3.6 | The tensor API: slicing, `None`, in-place ops, transposition | 📖 |
# | 3.7 | NumPy interop, serialisation (`torch.save`, HDF5) | 📖 |
# | 3.8 | Moving tensors to the GPU | 📖 |
# | 3.9 | Broadcasting | 📖 |
# | 3.10 | Named tensors and `einsum` (the grayscale example) | 📖 |
# | 3.11 | ★ `view` vs `reshape`, `squeeze`/`unsqueeze`/`flatten`, `cat`/`stack` | ★ |
# | 3.12 | ★ Advanced indexing, `torch.where`, `gather`/`scatter` | ★ |
# | 3.13 | ★ Reductions with `keepdim`, matmul family, `einsum` drill | ★ |
# | 3.14 | ★ dtype promotion, float16 vs bfloat16, random generators | ★ |
# | Challenge | Float16 accumulation error | ★ |

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
torch.set_printoptions(edgeitems=2, precision=4, linewidth=100)
device = get_device()
OUT = DATA_UNV / "p1ch3"; OUT.mkdir(exist_ok=True)

# %% [markdown]
# ## 3.1 From lists to tensors 📖
# A Python list is an array of **pointers** to separately allocated Python float objects scattered around memory.
# A tensor stores raw 32-bit floats **side by side** in one block. That is why tensor math is ~100× faster and
# runs on GPUs.

# %%
# TODO-BEGIN
# TODO: make a list a = [1.0, 2.0, 1.0], index and modify it.
#   Then a = torch.ones(3); read a[1], convert it with float(a[1]), set a[2] = 2.0, print a.
#   Build points = torch.zeros(6) and fill points[0..5] with 4,1,5,3,2,1 one by one; then build the same tensor
#   directly with torch.tensor([...]). Print float(points[0]), float(points[1]).
a_list = [1.0, 2.0, 1.0]
a_list[2] = 3.0
print(a_list)
a = torch.ones(3)
print(a[1], float(a[1]))
a[2] = 2.0
print(a)
points = torch.zeros(6)
for i, v in enumerate([4.0, 1.0, 5.0, 3.0, 2.0, 1.0]):
    points[i] = v
print(points)
points = torch.tensor([4.0, 1.0, 5.0, 3.0, 2.0, 1.0])
print(float(points[0]), float(points[1]))
# TODO-END

# %% [markdown]
# ## 3.2 Two dimensions 📖
# Store the three 2-D points as a 3×2 tensor: one row per point, columns are (x, y).

# %%
# TODO-BEGIN
# TODO: points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]]). Print points.shape,
#   torch.zeros(3, 2), points[0, 1] (y of the first point) and points[0] (the whole first point).
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
print(points.shape)
print(torch.zeros(3, 2))
print(points[0, 1], points[0])
# TODO-END

# %% [markdown]
# ## 3.3 Storage, offset, size, stride 📖
# Every tensor is a **view** onto a 1-D *storage*. Three numbers say how to walk it:
# - **offset**: where in storage element `[0,0,…]` lives
# - **size** (= `shape`): how many elements along each dimension
# - **stride**: how many storage slots to jump to move by 1 along each dimension
#
# Element `[i, j]` lives at `offset + i*stride[0] + j*stride[1]`.
#
# Analogy: storage is a long street of houses; a tensor is a *set of directions* ("start at house 2, take 2 steps
# per row, 1 step per column"). Many tensors can give different directions to the same street.
#
# (The book uses `.storage()`; in PyTorch 2.x that is deprecated in favour of `.untyped_storage()`, which shows raw
# bytes. Both are shown.)

# %%
# TODO-BEGIN
# TODO: for points, print list(points.untyped_storage()) is bytes, so instead print points.flatten()
#   (the storage order for a contiguous tensor), and points.untyped_storage().nbytes() (6 floats * 4 bytes = 24).
#   Take second_point = points[1]. Print its storage_offset(), size(), stride(), and points.stride().
#   Verify the formula: points[2, 1] == points.flatten()[points.storage_offset() + 2*points.stride(0) + 1*points.stride(1)]
print(points.flatten(), points.untyped_storage().nbytes())
second_point = points[1]
print("offset", second_point.storage_offset(), "size", second_point.size(), "stride", second_point.stride())
print("points stride", points.stride())
flat = points.flatten()
assert points[2, 1] == flat[points.storage_offset() + 2 * points.stride(0) + 1 * points.stride(1)]
# TODO-END

# %% [markdown]
# Because `second_point` shares storage with `points`, writing into one changes the other. Use `.clone()` when you
# want an independent copy.

# %%
# TODO-BEGIN
# TODO: set second_point[0] = 10.0 and print points (it changed!). Rebuild points, take
#   second_point = points[1].clone(), modify it, print points (unchanged).
#   Check sharing with data_ptr(): points.untyped_storage().data_ptr() == second_point.untyped_storage().data_ptr()
second_point[0] = 10.0
print(points)
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
second_point = points[1].clone()
second_point[0] = 10.0
print(points)
print("shares storage after clone?",
      points.untyped_storage().data_ptr() == second_point.untyped_storage().data_ptr())
# TODO-END

# %% [markdown]
# ## 3.4 Transposing without copying 📖
# `points.t()` does not move any numbers. It just **swaps the strides**. Same street, new directions.
# The result is *not contiguous*: walking it row by row jumps around storage. Some ops (`view`) need contiguous
# memory; `.contiguous()` makes a reordered copy.

# %%
# TODO-BEGIN
# TODO: points_t = points.t(). Check they share storage (data_ptr). Print both strides.
#   some_t = torch.ones(3, 4, 5); transpose_t = some_t.transpose(0, 2); print shapes and strides.
#   Print points.is_contiguous(), points_t.is_contiguous().
#   points_t_cont = points_t.contiguous(): print its stride and flatten() order, and confirm data_ptr differs.
points_t = points.t()
print(points.untyped_storage().data_ptr() == points_t.untyped_storage().data_ptr())
print(points.stride(), points_t.stride())
some_t = torch.ones(3, 4, 5)
transpose_t = some_t.transpose(0, 2)
print(some_t.shape, transpose_t.shape, some_t.stride(), transpose_t.stride())
print(points.is_contiguous(), points_t.is_contiguous())
points_t_cont = points_t.contiguous()
print(points_t_cont.stride(), points_t_cont.flatten())
print("copy made:", points_t_cont.untyped_storage().data_ptr() != points.untyped_storage().data_ptr())
# TODO-END

# %% [markdown]
# ## 3.5 dtypes 📖
# | dtype | bits | typical use |
# |---|---|---|
# | `float32` (default) | 32 | weights, activations |
# | `float64` / `double` | 64 | rarely needed in DL; numerical checks |
# | `float16`, `bfloat16` | 16 | mixed-precision training (ch 9) |
# | `int64` / `long` (default int) | 64 | indices, class labels |
# | `uint8` | 8 | raw image pixels |
# | `bool` | – | masks |

# %%
# TODO-BEGIN
# TODO: create double_points = torch.ones(10, 2, dtype=torch.double) and
#   short_points = torch.tensor([[1, 2], [3, 4]], dtype=torch.short); print short_points.dtype.
#   Show the three ways to convert: .double(), .short(), .to(torch.double) / .to(dtype=torch.short).
#   Multiply a float64 tensor by an int16 tensor and print the result dtype (it is promoted to float64).
double_points = torch.ones(10, 2, dtype=torch.double)
short_points = torch.tensor([[1, 2], [3, 4]], dtype=torch.short)
print(short_points.dtype)
print(torch.zeros(10, 2).double().dtype, torch.ones(10, 2).short().dtype)
print(torch.zeros(10, 2).to(torch.double).dtype, torch.ones(10, 2).to(dtype=torch.short).dtype)
points_64 = torch.rand(5, dtype=torch.double)
points_short = points_64.to(torch.short)
print((points_64 * points_short).dtype)
# TODO-END

# %% [markdown]
# ## 3.6 The tensor API: slicing and friends 📖
# Tensors slice like Python lists, in every dimension. `None` inserts a new size-1 dimension (same as `unsqueeze`).
# Functions exist in two forms: `torch.transpose(a, 0, 1)` and `a.transpose(0, 1)`. A trailing underscore means
# **in place**: `a.zero_()` modifies `a` and returns it.

# %%
# TODO-BEGIN
# TODO: on some_list = list(range(6)) show [:], [1:4], [1:], [:4], [:-1], [1:4:2].
#   On points show points[1:], points[1:, :], points[1:, 0], points[None] (print shapes).
#   Show torch.transpose(a, 0, 1) and a.transpose(0, 1) on a = torch.ones(3, 2), then a.zero_().
some_list = list(range(6))
print(some_list[:], some_list[1:4], some_list[1:], some_list[:4], some_list[:-1], some_list[1:4:2])
points = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]])
print(points[1:].shape, points[1:, :].shape, points[1:, 0].shape, points[None].shape)
a = torch.ones(3, 2)
print(torch.transpose(a, 0, 1).shape, a.transpose(0, 1).shape)
a.zero_()
print(a)
# TODO-END

# %% [markdown]
# ## 3.7 NumPy interop and saving 📖
# `tensor.numpy()` and `torch.from_numpy(arr)` **share memory** (on CPU): zero-copy, but a change on one side
# shows on the other. `torch.save` uses Python pickle; HDF5 (`h5py`) is a portable format that also lets you
# read *a slice* from disk without loading everything.

# %%
# TODO-BEGIN
# TODO: points = torch.ones(3, 4); points_np = points.numpy(); set points_np[0,0] = 7 and show points changed.
#   points = torch.from_numpy(points_np).
#   Save with torch.save(points, OUT/"ourpoints.t") and also via an open file handle; load both ways.
#   HDF5: with h5py.File(OUT/"ourpoints.hdf5","w") create dataset 'coords'; reopen read-only, take dset[-2:]
#   (only those rows are read from disk) and convert with torch.from_numpy.
import h5py
points = torch.ones(3, 4)
points_np = points.numpy()
points_np[0, 0] = 7
print(points)
points = torch.from_numpy(points_np)
torch.save(points, OUT / "ourpoints.t")
with open(OUT / "ourpoints.t", "wb") as f:
    torch.save(points, f)
print(torch.load(OUT / "ourpoints.t"))
with open(OUT / "ourpoints.t", "rb") as f:
    print(torch.load(f).shape)
with h5py.File(OUT / "ourpoints.hdf5", "w") as f:
    f.create_dataset("coords", data=points.numpy())
with h5py.File(OUT / "ourpoints.hdf5", "r") as f:
    last_points = torch.from_numpy(f["coords"][-2:])
print(last_points)
# TODO-END

# %% [markdown]
# ## 3.8 Tensors on the GPU 📖
# A tensor's `device` is part of its identity. Ops need all operands on the same device. `.to(device)` returns a
# **copy** on the target device (if it is already there, it returns the same tensor).
#
# The book uses `'cuda'`; on your Mac use `get_device()` which returns `mps`. Transfers CPU↔GPU are slow
# relative to math, so move data once per batch, not inside inner loops.

# %%
# TODO-BEGIN
# TODO: points_gpu = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]], device=device).
#   Do points_gpu = 2 * points_gpu + 4 (stays on the device) and bring it back with .to("cpu") / .cpu().
#   Print torch.cuda.device_count(). Try adding a CPU tensor to a device tensor inside try/except and print the error
#   (on CPU-only machines there is no error: say so).
points_gpu = torch.tensor([[4.0, 1.0], [5.0, 3.0], [2.0, 1.0]], device=device)
points_gpu = 2 * points_gpu + 4
print(points_gpu.device, points_gpu.cpu())
print("cuda devices:", torch.cuda.device_count())
try:
    torch.ones(3, 2) + points_gpu
    print("no error: device is", device)
except RuntimeError as e:
    print("RuntimeError:", str(e)[:120])
# TODO-END

# %% [markdown]
# ## 3.9 Broadcasting 📖
# When shapes differ, PyTorch aligns them **from the right**; a dimension is compatible if equal or 1, and size-1
# (or missing) dims are *virtually* repeated, with no memory copied (stride 0!).
#
# ```
#   A: 2 x 3        A: 3 x 1        A: 3 x 1 x 5
#   B:     3        B:     4        B:     4 x 1
#   → 2 x 3         → 3 x 4         → 3 x 4 x 5
# ```

# %%
# TODO-BEGIN
# TODO: show: (2x3) + scalar 10; (3x1) + (1x3) → 3x3 table; (2x3) * (3,) row-wise scaling.
#   Use torch.broadcast_shapes to predict shapes for (3,1,5) and (4,1). Then show that
#   torch.ones(3,1).expand(3,4).stride() has a 0 stride (no copy).
x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(x + 10)
print(torch.tensor([[10], [20], [30]]) + torch.tensor([[1, 2, 3]]))
print(x * torch.tensor([1, 10, 100]))
print(torch.broadcast_shapes((3, 1, 5), (4, 1)))
print(torch.ones(3, 1).expand(3, 4).stride())
# TODO-END

# %% [markdown]
# ## 3.10 Named tensors and `einsum`: converting to grayscale 📖
# A grayscale value is a weighted sum of channels: `0.2126 R + 0.7152 G + 0.0722 B`. The trouble: an image is
# `[C,H,W]` but a batch is `[N,C,H,W]`, so "the channel dimension" is `-3` and the weights must be reshaped to
# `[3,1,1]` to broadcast. Three ways:
# 1. unsqueeze weights manually
# 2. `einsum('...chw,c->...hw')`: name dimensions with letters
# 3. **named tensors**: the book's version. This was always a *prototype* feature and has been **removed from
#    recent PyTorch releases** (it is gone in 2.15). The code below runs the named version only if your PyTorch
#    still has it; otherwise read it in the book and rely on `einsum`, which does the same job and is everywhere
#    (and `einops` is the popular library for readable reshapes).

# %%
img_t = torch.randn(3, 5, 5)       # [channels, rows, columns]
batch_t = torch.randn(2, 3, 5, 5)  # [batch, channels, rows, columns]
weights = torch.tensor([0.2126, 0.7152, 0.0722])

# TODO-BEGIN
# TODO: (1) naive: img_t.mean(-3), batch_t.mean(-3), print shapes.
#   (2) unsqueezed_weights = weights.unsqueeze(-1).unsqueeze_(-1)  (shape [3,1,1]); weighted sum over dim -3
#       for both img_t and batch_t.
#   (3) einsum version for both; assert it matches (2) with torch.allclose.
#   (4) only if hasattr(torch.Tensor, "refine_names"): named: weights_named = torch.tensor([...], names=['channels']);
#       img_named = img_t.refine_names(..., 'channels', 'rows', 'columns');
#       weights_aligned = weights_named.align_as(img_named);
#       gray_named = (img_named * weights_aligned).sum('channels'); print its names; drop names with rename(None).
#   Try mismatched names inside try/except and print the error message.
print(img_t.mean(-3).shape, batch_t.mean(-3).shape)
unsqueezed_weights = weights.unsqueeze(-1).unsqueeze_(-1)
img_gray_weighted = (img_t * unsqueezed_weights).sum(-3)
batch_gray_weighted = (batch_t * unsqueezed_weights).sum(-3)
img_gray_fancy = torch.einsum("...chw,c->...hw", img_t, weights)
batch_gray_fancy = torch.einsum("...chw,c->...hw", batch_t, weights)
assert torch.allclose(img_gray_weighted, img_gray_fancy) and torch.allclose(batch_gray_weighted, batch_gray_fancy)
if hasattr(torch.Tensor, "refine_names"):
    weights_named = torch.tensor([0.2126, 0.7152, 0.0722], names=["channels"])
    img_named = img_t.refine_names(..., "channels", "rows", "columns")
    weights_aligned = weights_named.align_as(img_named)
    gray_named = (img_named * weights_aligned).sum("channels")
    print(gray_named.shape, gray_named.names)
    try:
        (img_named[..., :3] * weights_named.rename("chans")).sum("channels")
    except Exception as e:
        print("error:", str(e)[:150])
    print(gray_named.rename(None).names)
else:
    print(f"named tensors are not available in torch {torch.__version__}: einsum is the way")
# TODO-END

# %% [markdown]
# ## 3.11 ★ Reshaping vocabulary
# | Op | What it does | Copies? |
# |---|---|---|
# | `view(shape)` | reinterpret with new shape | never; errors if strides don't allow it |
# | `reshape(shape)` | `view` if possible, else copy | maybe |
# | `unsqueeze(d)` / `squeeze(d)` | add / remove a size-1 dim | no |
# | `flatten(start, end)` | merge dims | maybe |
# | `permute(...)` | reorder all dims (generalised transpose) | no |
# | `cat(ts, d)` | join along an **existing** dim | yes |
# | `stack(ts, d)` | join along a **new** dim | yes |
#
# `-1` in a shape means "whatever makes the count work".

# %%
# TODO-BEGIN
# TODO: x = torch.arange(24). Make x.view(2, 3, 4) and x.view(-1, 4). Permute v = x.view(2,3,4).permute(2,0,1)
#   and show that v.view(-1) raises (non-contiguous) while v.reshape(-1) works.
#   Show unsqueeze(0)/squeeze(0), flatten(1) on a [2,3,4] tensor.
#   a, b = torch.zeros(2,3), torch.ones(2,3): print torch.cat([a,b],0).shape, torch.cat([a,b],1).shape,
#   torch.stack([a,b],0).shape.
x = torch.arange(24)
print(x.view(2, 3, 4).shape, x.view(-1, 4).shape)
v = x.view(2, 3, 4).permute(2, 0, 1)
try:
    v.view(-1)
except RuntimeError as e:
    print("view failed:", str(e)[:80])
print(v.reshape(-1)[:6])
t = torch.zeros(2, 3, 4)
print(t.unsqueeze(0).shape, t.unsqueeze(0).squeeze(0).shape, t.flatten(1).shape)
a, b = torch.zeros(2, 3), torch.ones(2, 3)
print(torch.cat([a, b], 0).shape, torch.cat([a, b], 1).shape, torch.stack([a, b], 0).shape)
# TODO-END

# %% [markdown]
# ## 3.12 ★ Indexing power tools
# - **Boolean masks** `x[x > 0]` return a 1-D copy of the selected values (you use these in ch 4).
# - **Integer-array indexing** `x[[0, 2]]` picks rows; `x[rows, cols]` picks *pairs*.
# - `torch.where(cond, a, b)` is an element-wise if/else.
# - `gather(dim, index)` reads values at per-row positions: the classic use is "pick the log-prob of the correct
#   class for each sample", exactly what `nll_loss` does inside.
# - `scatter_(dim, index, value)` writes at per-row positions: the classic use is **one-hot encoding** (ch 4).

# %%
# TODO-BEGIN
# TODO: x = torch.tensor([[1., -2., 3.], [-4., 5., -6.]]).
#   Print x[x > 0], x[[0, 1], [2, 0]], torch.where(x > 0, x, torch.zeros_like(x)).
#   logp = torch.log_softmax(torch.randn(4, 3), 1); y = torch.tensor([0, 2, 1, 2]).
#   Use gather to compute -mean(logp[i, y[i]]) and check it equals F.nll_loss(logp, y).
#   One-hot y with torch.zeros(4, 3).scatter_(1, y.unsqueeze(1), 1.0) and compare to F.one_hot(y, 3).
import torch.nn.functional as F
x = torch.tensor([[1., -2., 3.], [-4., 5., -6.]])
print(x[x > 0], x[[0, 1], [2, 0]], torch.where(x > 0, x, torch.zeros_like(x)), sep="\n")
logp = torch.log_softmax(torch.randn(4, 3), 1)
y = torch.tensor([0, 2, 1, 2])
manual = -logp.gather(1, y.unsqueeze(1)).squeeze(1).mean()
assert torch.allclose(manual, F.nll_loss(logp, y))
onehot = torch.zeros(4, 3).scatter_(1, y.unsqueeze(1), 1.0)
assert torch.equal(onehot.long(), F.one_hot(y, 3))
print(onehot)
# TODO-END

# %% [markdown]
# ## 3.13 ★ Reductions and the matmul family
# Reductions (`sum`, `mean`, `max`, `std`…) take `dim=` and `keepdim=`. `keepdim=True` keeps a size-1 dimension
# so the result still **broadcasts** back against the input: the standard trick for normalising.
#
# | Op | Shapes |
# |---|---|
# | `a @ b` / `matmul` | `(…, n, k) @ (…, k, m) → (…, n, m)`, batch dims broadcast |
# | `bmm` | strict `(B, n, k) @ (B, k, m)` |
# | `einsum` | anything you can write with index letters |

# %%
# TODO-BEGIN
# TODO: x = torch.randn(4, 5). Standardise each ROW to mean 0 / std 1 using keepdim=True; assert it worked.
#   Show x.max(dim=1) returns (values, indices).
#   A = torch.randn(8, 3, 4), B = torch.randn(8, 4, 2): check A @ B, torch.bmm(A, B) and
#   torch.einsum('bik,bkj->bij', A, B) agree. Write the outer product of u(3), v(4) with einsum ('i,j->ij')
#   and the trace of a 5x5 with einsum ('ii->').
x = torch.randn(4, 5)
z = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
assert torch.allclose(z.mean(1), torch.zeros(4), atol=1e-6) and torch.allclose(z.std(1), torch.ones(4))
vals, idx = x.max(dim=1)
print(vals, idx)
A, B = torch.randn(8, 3, 4), torch.randn(8, 4, 2)
assert torch.allclose(A @ B, torch.bmm(A, B), atol=1e-6) and torch.allclose(A @ B, torch.einsum("bik,bkj->bij", A, B), atol=1e-6)
u, w = torch.randn(3), torch.randn(4)
print(torch.einsum("i,j->ij", u, w).shape)
M = torch.randn(5, 5)
assert torch.allclose(torch.einsum("ii->", M), M.trace())
# TODO-END

# %% [markdown]
# ## 3.14 ★ Precision and randomness
# **float16 vs bfloat16.** Both use 16 bits, but split them differently:
# - float16: 5 exponent bits, 10 mantissa → precise but max value ≈ 65 504 (overflows easily)
# - bfloat16: 8 exponent bits (same range as float32), 7 mantissa → coarse but never overflows
#
# That is why modern training prefers bfloat16 (on GPUs that support it).
#
# **Randomness.** `torch.manual_seed` sets the global generator. For reproducible *pieces* (e.g. a data split that
# must not change when you add a dropout layer), pass an explicit `torch.Generator`.

# %%
# TODO-BEGIN
# TODO: print torch.finfo for float32, float16, bfloat16 (max, eps). Show torch.tensor(70000.).half() is inf
#   while .bfloat16() is fine. Show 1 + 1e-3 in float16 and bfloat16 (which one loses it?).
#   Type promotion: print (torch.tensor([1, 2]) + 1.5).dtype and torch.result_type(torch.tensor([1]), 1.5).
#   Make g = torch.Generator().manual_seed(42) and show torch.randperm(5, generator=g) is reproducible after
#   re-seeding while the global RNG stays untouched.
for dt in (torch.float32, torch.float16, torch.bfloat16):
    fi = torch.finfo(dt); print(dt, "max", fi.max, "eps", fi.eps)
print(torch.tensor(70000.).half(), torch.tensor(70000.).bfloat16())
print((torch.tensor(1.0, dtype=torch.float16) + 1e-3).item(), (torch.tensor(1.0, dtype=torch.bfloat16) + 1e-3).item())
print((torch.tensor([1, 2]) + 1.5).dtype, torch.result_type(torch.tensor([1]), 1.5))
g = torch.Generator().manual_seed(42); p1 = torch.randperm(5, generator=g)
g.manual_seed(42); p2 = torch.randperm(5, generator=g)
assert torch.equal(p1, p2); print(p1)
# TODO-END

# %% [markdown]
# ## Challenge: float16 accumulation error ★
# **Background.** Adding a small number to a big running total loses the small number's low bits. With only 10
# mantissa bits, float16 runs out fast.
#
# **Hypothesis:** adding `0.1` to a float16 accumulator 10 000 times (a Python loop, so every partial sum is
# rounded to float16) ends more than 10% away from the true 1000. `torch.sum` on the same float16 vector lands
# within 1%, because it accumulates internally at higher precision.
#
# **Failure criterion:** reject if the loop's relative error is ≤ 10%, or `torch.sum`'s is > 1%.
#
# Then repeat with bfloat16 and float32. Which would you trust for a running loss average in a training loop?

# %%
# TODO-BEGIN
# TODO: for dtype in (float16, bfloat16, float32): loop-accumulate acc = acc + 0.1 (both tensors of that dtype)
#   10_000 times; also compute torch.full((10_000,), 0.1, dtype=dtype).sum(). Print relative errors vs 1000.
#   Print whether the hypothesis survived for float16.
res = {}
for dt in (torch.float16, torch.bfloat16, torch.float32):
    acc = torch.tensor(0.0, dtype=dt); step = torch.tensor(0.1, dtype=dt)
    for _ in range(10_000):
        acc = acc + step
    s = torch.full((10_000,), 0.1, dtype=dt).sum()
    res[dt] = (abs(acc.item() - 1000) / 1000, abs(s.float().item() - 1000) / 1000)
    print(f"{str(dt):16s} loop rel.err {res[dt][0]:.4f}   torch.sum rel.err {res[dt][1]:.4f}")
print("hypothesis survived:", res[torch.float16][0] > 0.10 and res[torch.float16][1] <= 0.01)
# TODO-END
