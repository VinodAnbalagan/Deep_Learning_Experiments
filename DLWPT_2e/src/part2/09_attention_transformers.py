# %% [markdown]
# # 09 · Sequences, attention and transformers
# **Book chapter 9** · 💻 laptop for names (minutes); the Odyssey model is 🔶 nicer on a GPU · ⏱ ~4 h
#
# The book builds a language model in small steps, on a toy you can fully understand: **generating baby names**
# one character at a time. Each step fixes a weakness of the previous one:
#
# uniform random → bigram counts → MLP over the prefix → single-head attention → multi-head transformer →
# word-level tokens on a real text (the Odyssey) → the same transformer on image patches (ViT)
#
# | Part | Topic | |
# |---|---|---|
# | 9.1 | The task, the vocabulary, sampling with `multinomial` | 📖 |
# | 9.2 | Bigram model: counting is a model | 📖 |
# | 9.3 | Data as tensors: encode, pad, shift by one; `ignore_index` | 📖 |
# | 9.4 | Embeddings and a sequence MLP | 📖 |
# | 9.5 | Attention from scratch: Q, K, V, scaling, causal mask, multiple heads; check vs `F.scaled_dot_product_attention` | 📖 |
# | 9.6 | An attention model and its attention maps | 📖 |
# | 9.7 | The transformer block: residuals + LayerNorm + MLP; positional embeddings | 📖 |
# | 9.8 | ★ Measure it: validation loss in bits per character vs the bigram baseline | ★ |
# | 9.9 | ★ What the book's block leaves out: output projection, pre-norm, GELU, dropout, weight tying, temperature | ★ |
# | 9.10 | Tokenisation: word-level tokenizer on the Odyssey | 📖 |
# | 9.11 | ★ Byte-pair encoding with `tiktoken` | ★ |
# | 9.12 | Vision Transformer: images as sequences of patches | 📖 |
# | Challenge | Does attention beat counting? | ★ |

# %%
import sys, pathlib, math, time
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.nn.utils.rnn import pad_sequence

seed_everything(0)
device = get_device()
CH9 = find_book_data() / "p2ch9"
STEPS = 300 if FAST else 10_000
print(device, CH9)

# %% [markdown]
# ## 9.1 The task 📖
# Vocabulary: 26 letters plus `$`, a special token that marks both the **start** and the **end** of a name. A
# generator starts from `$` and samples the next character until it produces `$` again.
#
# Baseline 0: every character equally likely. `torch.multinomial(probs, 1)` draws an index according to `probs`.

# %%
vocab = "$abcdefghijklmnopqrstuvwxyz"
vocab_size = len(vocab)
ch_to_i = {c: i for i, c in enumerate(vocab)}
i_to_ch = {i: c for i, c in enumerate(vocab)}

# TODO-BEGIN
# TODO: equal_probs = softmax of ones (uniform). Generate 5 names: repeatedly sample with torch.multinomial(equal_probs, 1)
#   until "$" comes out. Then load the names: each line of CH9/"names_2022.txt" is "name,sex,count"; keep the lowercased
#   name. Print count, min/max/mean length and plot a histogram of lengths.
equal_probs = F.softmax(torch.ones(vocab_size), dim=0)
for i in range(5):
    generated = ""
    while True:
        c = i_to_ch[torch.multinomial(equal_probs, 1).item()]
        if c == "$":
            break
        generated += c
    print(f"name {i}: {generated}")
names = [line.lower().strip().split(",")[0] for line in open(CH9 / "names_2022.txt")]
lengths = [len(n) for n in names]
print(len(names), min(lengths), max(lengths), sum(lengths) / len(lengths))
plt.hist(lengths, bins=range(1, 17), align="left", rwidth=0.8); plt.xlabel("name length"); plt.show()
#STUB names = []
# TODO-END

# %% [markdown]
# Keep names shorter than 10 characters and wrap each in `$…$`.
#
# ★ The book trains and samples on *all* names. To measure anything honestly we also hold out 10% as a validation set.

# %%
names = ["$" + n + "$" for n in names if len(n) < 10]
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(names), generator=g).tolist()
n_val = len(names) // 10
val_names = [names[i] for i in perm[:n_val]]
train_names = [names[i] for i in perm[n_val:]]
print(len(train_names), len(val_names), train_names[:5])

# %% [markdown]
# ## 9.2 Bigrams: counting is a model 📖
# Count how often each character follows each other character, normalise each row, and you have
# `P(next | current)`. No gradient descent, and already much better than uniform.

# %%
# TODO-BEGIN
# TODO: bigram = zeros(vocab, vocab); for each name and each consecutive pair (ch1, ch2) add 1 at [ch1, ch2]
#   (use train_names). Normalise each ROW to sum to 1 (the book normalises by the grand total; multinomial doesn't
#   care, but row-normalising makes bigram[i] a real distribution). ★ Add 1 to every count first ("add-one
#   smoothing") so unseen pairs don't get probability 0.
#   Show the matrix with plt.imshow and generate 5 names by sampling from bigram[last char].
bigram = torch.ones(vocab_size, vocab_size)
for name in train_names:
    for ch1, ch2 in zip(name, name[1:]):
        bigram[ch_to_i[ch1], ch_to_i[ch2]] += 1
bigram /= bigram.sum(1, keepdim=True)
plt.imshow(bigram, cmap="Blues"); plt.xticks(range(vocab_size), vocab); plt.yticks(range(vocab_size), vocab); plt.show()
for i in range(5):
    generated = "$"
    while True:
        c = i_to_ch[torch.multinomial(bigram[ch_to_i[generated[-1]]], 1).item()]
        if c == "$":
            break
        generated += c
    print(f"name {i}: {generated[1:]}")
#STUB bigram = torch.full((vocab_size, vocab_size), 1 / vocab_size)
# TODO-END

# %% [markdown]
# ## 9.3 Data as tensors 📖
# Input: the name's indices. Target: the same sequence **shifted left by one** (at each position, predict the next
# character). Names have different lengths, so `pad_sequence` pads them into a rectangle. Padded *targets* get the
# value −1, and `F.cross_entropy(..., ignore_index=-1)` skips them, so padding never contributes to the loss.

# %%
encode = lambda word: torch.tensor([ch_to_i[c] for c in word])
decode = lambda t: "".join(i_to_ch[int(i)] for i in t)
max_name_length = max(len(n) for n in names)  # includes both $

# TODO-BEGIN
# TODO: write make_xy(name_list) → (X, Y): X = pad_sequence([encode(n)[:-1] ...], batch_first=True, padding_value=0)
#   and Y = pad_sequence([encode(n)[1:] ...], padding_value=-1), both padded to width max_name_length - 1
#   (pad a dummy row of that length then drop it, or F.pad). Build X, Y from train_names and Xv, Yv from val_names.
#   get_batch(batch_size=64) samples random rows of X, Y. Print one example (decode X[0]).
def make_xy(name_list):
    L = max_name_length - 1
    xs = [F.pad(encode(n)[:-1], (0, L - (len(n) - 1)), value=0) for n in name_list]
    ys = [F.pad(encode(n)[1:], (0, L - (len(n) - 1)), value=-1) for n in name_list]
    return torch.stack(xs), torch.stack(ys)

X, Y = make_xy(train_names)
Xv, Yv = make_xy(val_names)

def get_batch(batch_size=64):
    idx = torch.randint(0, X.size(0), (batch_size,))
    return X[idx].to(device), Y[idx].to(device)

print(X.shape, X[0], Y[0], decode(X[0]))
#STUB X = Y = Xv = Yv = None
# TODO-END

# %% [markdown]
# ## 9.4 Embeddings and a sequence MLP 📖
# An `nn.Embedding(vocab, d)` maps each character to a learned d-vector (ch 4.8). The book's first neural model
# predicts the next character from the **whole prefix**: it embeds the (zero-padded) prefix, flattens it, and runs an
# MLP. It works, but it has a fixed maximum length and treats "a at position 2" and "a at position 3" as unrelated
# inputs. Attention fixes both.

# %%
# TODO-BEGIN
# TODO: class SequenceMLP(vocab_size, max_sequence_length, embedding_dim, hidden_dim=32): embedding, Linear(embedding_dim*max_len,
#   hidden), ReLU, Linear(hidden, vocab). forward(x [B, L]): for each i build the prefix x[:, :i+1] right-padded with zeros
#   to max_len, embed, flatten → [B, L, max_len*emb]; then linear, relu, out → logits [B, L, vocab].
#   ★ Vectorise the prefix construction instead of a Python loop: prefixes = x.unsqueeze(1).expand(B, L, L) * tril mask.
#   Write train(model, optimizer, num_steps, loss_report_interval) as in the book (cross_entropy with ignore_index=-1,
#   reshaped to [B*L, vocab]); return the list of losses.
class SequenceMLP(nn.Module):
    def __init__(self, vocab_size, max_sequence_length, embedding_dim, hidden_dim=32):
        super().__init__()
        self.L = max_sequence_length
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.linear = nn.Linear(embedding_dim * max_sequence_length, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)
        self.register_buffer("tril", torch.tril(torch.ones(max_sequence_length, max_sequence_length, dtype=torch.long)))

    def forward(self, x):
        B, L = x.shape
        x = F.pad(x, (0, self.L - L))                                   # pad to full length
        prefixes = x.unsqueeze(1).expand(B, self.L, self.L) * self.tril  # row i = x[:i+1] then zeros
        emb = self.embedding(prefixes).view(B, self.L, -1)[:, :L]
        return self.out(torch.relu(self.linear(emb)))

def train(model, optimizer, num_steps=10_001, loss_report_interval=1_000, batch_fn=None):
    batch_fn = batch_fn or get_batch
    losses = []
    model.train()
    for i in range(1, num_steps + 1):
        inputs, labels = batch_fn()
        logits = model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-1)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())
        if i % loss_report_interval == 0:
            print(f"step {i}: avg loss {np.mean(losses[-loss_report_interval:]):.4f}")
    return losses

mlp = SequenceMLP(vocab_size, X.shape[1], embedding_dim=3).to(device)
mlp_losses = train(mlp, optim.SGD(mlp.parameters(), lr=0.1), STEPS, max(STEPS // 10, 1))
#STUB def train(model, optimizer, num_steps=10_001, loss_report_interval=1_000, batch_fn=None): ...
# TODO-END

# %%
@torch.no_grad()
def generate_samples(model, num_samples=1, max_len=max_name_length - 1, temperature=1.0):
    model.eval()
    seqs = torch.zeros((num_samples, 1), dtype=torch.long, device=device)
    for _ in range(max_len):
        logits = model(seqs)[:, -1, :] / temperature
        nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
        seqs = torch.cat((seqs, nxt), dim=1)
    out = []
    for s in seqs.cpu():
        ends = torch.where(s == 0)[0]
        end = ends[1] if len(ends) > 1 else len(s)
        out.append(decode(s[1:end]))
    model.train()
    return out

print(generate_samples(mlp, 10))

# %% [markdown]
# ★ With `embedding_dim=3` you can *look* at the embedding space. The book uses a plotly 3-D scatter; a 2-D
# projection of the first two coordinates works too. Do vowels cluster?

# %%
# TODO-BEGIN
# TODO: scatter mlp.embedding.weight[:, 0] vs [:, 1] and annotate each point with its character. Colour vowels differently.
E = mlp.embedding.weight.detach().cpu()
for i, c in enumerate(vocab):
    plt.scatter(E[i, 0], E[i, 1], c="red" if c in "aeiouy" else "blue")
    plt.annotate(c, (E[i, 0], E[i, 1]), fontsize=12)
plt.title("character embeddings (dims 0,1); red = vowels"); plt.show()
# TODO-END

# %% [markdown]
# ## 9.5 Attention from scratch 📖
# Each position asks a **query** ("what am I looking for?"), every position offers a **key** ("what do I contain?")
# and a **value** ("what do I pass on if chosen?"). Scores = `Q Kᵀ`; softmax over keys turns them into weights; the
# output is the weighted average of values.
#
# Analogy: a library. Your query is the search phrase, keys are the catalogue entries, values are the books. You
# get a blend of books weighted by how well their entries match your phrase.
#
# Three refinements the book adds:
# 1. **scale** by `1/√d`: dot products of d-dim random vectors have std ≈ √d; without scaling, softmax saturates and
#    gradients vanish
# 2. **causal mask**: position t may only look at positions ≤ t (otherwise it could peek at the answer)
# 3. **multiple heads**: split d into h smaller subspaces, attend in each independently, concatenate

# %%
# TODO-BEGIN
# TODO: (a) torch.manual_seed(0); x = torch.rand(4, 3); q, k, v = F.linear(x, rand(3,3), rand(3)) each;
#   dot_product_attention_single(q, k, v) = softmax(q @ k.T, -1) @ v.
#   (b) batched + causal + scaled: x = rand(1, 4, 3); weights = q @ k.transpose(-2, -1); mask with tril → -inf; divide by
#   sqrt(d); softmax; @ v. Return output and weights.
#   (c) multi-head: reshape q, k, v from [B, L, D] to [B, h, L, D/h] (view + transpose(1, 2)), apply (b), check
#   torch.allclose with F.scaled_dot_product_attention(q, k, v, is_causal=True).
#   NOTE: the book scales AFTER masking; -inf / sqrt(d) is still -inf, so it doesn't matter.
torch.manual_seed(0)
x = torch.rand(4, 3)
q, k, v = (F.linear(x, torch.rand(3, 3), torch.rand(3)) for _ in range(3))
print(F.softmax(q @ k.T, dim=-1) @ v)

def causal_attention(q, k, v):
    w = q @ k.transpose(-2, -1)
    mask = torch.tril(torch.ones(w.shape[-2:], device=w.device))
    w = w.masked_fill(mask == 0, float("-inf")) / math.sqrt(k.shape[-1])
    w = F.softmax(w, dim=-1)
    return w @ v, w

torch.manual_seed(0)
B, L, D, h = 2, 5, 8, 2
x = torch.rand(B, L, D)
q, k, v = (F.linear(x, torch.rand(D, D)) for _ in range(3))
split = lambda t: t.view(B, L, h, D // h).transpose(1, 2)
out, w = causal_attention(split(q), split(k), split(v))
assert torch.allclose(out, F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True), atol=1e-5)
print("matches F.scaled_dot_product_attention;", out.shape, "\nweights of head 0:\n", w[0, 0])
#STUB def causal_attention(q, k, v): ...
# TODO-END

# %% [markdown]
# ★ See why scaling matters: for random q, k with d = 512, compare the softmax of `q·k` and of `q·k/√d`.

# %%
# TODO-BEGIN
# TODO: q = randn(512), K = randn(10, 512). Print softmax(K @ q) and softmax(K @ q / sqrt(512)). One is (almost) one-hot.
qq, KK = torch.randn(512), torch.randn(10, 512)
print("unscaled:", F.softmax(KK @ qq, 0).numpy().round(3))
print("scaled:  ", F.softmax(KK @ qq / math.sqrt(512), 0).numpy().round(3))
# TODO-END

# %% [markdown]
# ## 9.6 An attention model 📖
# Embed → one attention layer → MLP → output projection. Store the attention weights so you can plot them.

# %%
# TODO-BEGIN
# TODO: class AttentionMLP(n_embd, vocab_size, block_size, n_hidden=64): tok_embd, query/key/value projections,
#   register_buffer("mask", tril(ones(block, block))), mlp (Linear-ReLU-Linear), output_proj. forward as in 9.5 with
#   self.attn_weights saved. Train with SGD lr=0.01 (book) for STEPS. Generate 10 names.
#   Plot the attention matrix for "$zane$" as a heatmap (plt.imshow with character tick labels).
class AttentionMLP(nn.Module):
    def __init__(self, n_embd, vocab_size, block_size, n_hidden=64):
        super().__init__()
        self.tok_embd = nn.Embedding(vocab_size, n_embd)
        self.query_proj, self.key_proj, self.value_proj = (nn.Linear(n_embd, n_embd) for _ in range(3))
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.mlp = nn.Sequential(nn.Linear(n_embd, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_embd))
        self.output_proj = nn.Linear(n_embd, vocab_size)
        self.attn_weights = None

    def forward(self, x):
        x = self.tok_embd(x)
        L = x.shape[1]
        q, k, v = self.query_proj(x), self.key_proj(x), self.value_proj(x)
        w = (q @ k.transpose(1, 2)).masked_fill(self.mask[:L, :L] == 0, float("-inf")) / math.sqrt(k.shape[-1])
        self.attn_weights = F.softmax(w, dim=-1)
        return self.output_proj(self.mlp(self.attn_weights @ v))

attn_model = AttentionMLP(32, vocab_size, max_name_length).to(device)
attn_losses = train(attn_model, optim.SGD(attn_model.parameters(), lr=0.01), STEPS, max(STEPS // 10, 1))
print(generate_samples(attn_model, 10))
name = "$zane$"
attn_model(encode(name).unsqueeze(0).to(device))
plt.imshow(attn_model.attn_weights[0].detach().cpu(), cmap="YlGnBu")
plt.xticks(range(len(name)), name); plt.yticks(range(len(name)), name); plt.colorbar(); plt.show()
# TODO-END

# %% [markdown]
# **Notice**: attention by itself is *permutation-invariant* over the past. Without position information, "$ab"
# and "$ba" look the same to the last position. The transformer adds **positional embeddings**.
#
# ## 9.7 The transformer block 📖
# ```
# x → multi-head attention → + x → LayerNorm → MLP → + → LayerNorm
# ```
# Residual connections (ch 8) keep gradients flowing through many blocks; LayerNorm normalises each token's
# features (unlike BatchNorm, it doesn't depend on the batch, which matters for variable-length sequences).

# %%
# TODO-BEGIN
# TODO: class TransformerBlock(n_embd, num_heads=4, n_hidden=64) as in the book: q/k/v projections, split heads,
#   F.scaled_dot_product_attention(is_causal=True), merge heads (transpose + contiguous + view), then
#   x = norm_1(x + attn); x = norm_2(x + mlp(x)).
#   class Transformer(n_embd, vocab_size, block_size, num_blocks=6): char embedding + positional embedding
#   (nn.Embedding(block_size, n_embd) indexed by torch.arange(L, device=x.device)), blocks, output_proj.
#   Train with SGD lr=0.1 for STEPS; generate 10 names.
class TransformerBlock(nn.Module):
    def __init__(self, n_embd, num_heads=4, n_hidden=64):
        super().__init__()
        assert n_embd % num_heads == 0
        self.num_heads, self.head_dim = num_heads, n_embd // num_heads
        self.query_proj, self.key_proj, self.value_proj = (nn.Linear(n_embd, n_embd) for _ in range(3))
        self.mlp = nn.Sequential(nn.Linear(n_embd, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_embd))
        self.norm_1, self.norm_2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)

    def forward(self, x):
        B, L, _ = x.shape
        split = lambda t: t.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(self.query_proj(x)), split(self.key_proj(x)),
                                           split(self.value_proj(x)), is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, L, -1)
        x = self.norm_1(x + a)
        return self.norm_2(x + self.mlp(x))

class Transformer(nn.Module):
    def __init__(self, n_embd, vocab_size, block_size, num_blocks=6, block_cls=TransformerBlock):
        super().__init__()
        self.char_embedding = nn.Embedding(vocab_size, n_embd)
        self.positional_embedding = nn.Embedding(block_size, n_embd)
        self.transformer_blocks = nn.Sequential(*[block_cls(n_embd) for _ in range(num_blocks)])
        self.output_proj = nn.Linear(n_embd, vocab_size)

    def forward(self, x):
        L = x.shape[1]
        x = self.char_embedding(x) + self.positional_embedding(torch.arange(L, device=x.device))
        return self.output_proj(self.transformer_blocks(x))

tf = Transformer(64, vocab_size, max_name_length).to(device)
print(f"{count_params(tf):,} params")
tf_losses = train(tf, optim.SGD(tf.parameters(), lr=0.1), STEPS, max(STEPS // 10, 1))
print(generate_samples(tf, 10))
#STUB class Transformer(nn.Module): ...
# TODO-END

# %% [markdown]
# ## 9.8 ★ Measure it, don't eyeball it
# "These names look better" is not a result. The standard metric for a character model is the **validation
# cross-entropy**, often reported in **bits per character** (`loss / ln 2`). Uniform guessing over 27 symbols costs
# log₂27 ≈ 4.75 bits. The bigram is the classical baseline.
#
# Compute it for every model on the held-out names.

# %%
# TODO-BEGIN
# TODO: def val_bpc(model): cross_entropy over (Xv, Yv) with ignore_index=-1 under no_grad, divided by ln 2.
#   For the bigram: loss = -mean(log bigram[x_t, y_t]) over non-padded positions.
#   Print a table: uniform, bigram, SequenceMLP, AttentionMLP, Transformer. Plot the training losses (smoothed).
@torch.no_grad()
def val_bpc(model):
    model.eval()
    logits = model(Xv.to(device))
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), Yv.to(device).reshape(-1), ignore_index=-1)
    model.train()
    return loss.item() / math.log(2)

valid = Yv != -1
bigram_bpc = (-torch.log(bigram[Xv[valid], Yv[valid]]).mean() / math.log(2)).item()
results = {"uniform": math.log2(vocab_size), "bigram": bigram_bpc, "SequenceMLP": val_bpc(mlp),
           "AttentionMLP": val_bpc(attn_model), "Transformer": val_bpc(tf)}
for k, v in results.items():
    print(f"{k:14s} {v:.3f} bits/char")
smooth = lambda l: np.convolve(l, np.ones(100) / 100, mode="valid") if len(l) > 100 else l
for lbl, l in [("SequenceMLP", mlp_losses), ("AttentionMLP", attn_losses), ("Transformer", tf_losses)]:
    plt.plot(smooth(l), label=lbl)
plt.legend(); plt.ylabel("train loss (nats)"); plt.show()
# TODO-END

# %% [markdown]
# ## 9.9 ★ What the book's block leaves out
# The book's block is deliberately minimal. Compared with GPT-2-style blocks it is missing:
# - an **output projection** after merging heads (`nn.Linear(n_embd, n_embd)`), which lets heads mix
# - **pre-norm** (`x + attn(norm(x))`): normalising *before* each sublayer keeps a clean residual path and trains
#   deeper stacks more stably than the post-norm used in the book and the original 2017 paper
# - **GELU** instead of ReLU, a 4× wider MLP, **dropout**
# - **weight tying**: output projection shares the embedding matrix (fewer params, often better)
# - **AdamW** with warmup instead of plain SGD
#
# And at sampling time, **temperature**: divide logits by T before softmax. T < 1 → safer, more common names;
# T > 1 → wilder.

# %%
# TODO-BEGIN
# TODO: class PreNormBlock(n_embd, num_heads=4, dropout=0.1): ln1, qkv = Linear(n, 3n), proj = Linear(n, n), ln2,
#   mlp = Linear(n, 4n)-GELU-Linear(4n, n)-Dropout. forward: x = x + proj(attn(ln1(x))); x = x + mlp(ln2(x)).
#   Build Transformer(..., block_cls=PreNormBlock), add a final LayerNorm before output_proj, tie
#   output_proj.weight = char_embedding.weight. Train with AdamW(lr=3e-3, weight_decay=0.1) for STEPS.
#   Report its val bits/char next to the book's transformer. Sample at temperatures 0.5, 1.0, 1.5.
class PreNormBlock(nn.Module):
    def __init__(self, n_embd, num_heads=4, dropout=0.1):
        super().__init__()
        self.h = num_heads
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.qkv, self.proj = nn.Linear(n_embd, 3 * n_embd), nn.Linear(n_embd, n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, 4 * n_embd), nn.GELU(), nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout))
        self.drop = dropout

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        split = lambda t: t.view(B, L, self.h, D // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(split(q), split(k), split(v), is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.ln2(x))

class GPTish(Transformer):
    def __init__(self, n_embd, vocab_size, block_size, num_blocks=6):
        super().__init__(n_embd, vocab_size, block_size, num_blocks, block_cls=PreNormBlock)
        self.ln_f = nn.LayerNorm(n_embd)
        self.output_proj = nn.Linear(n_embd, vocab_size, bias=False)
        self.output_proj.weight = self.char_embedding.weight  # weight tying

    def forward(self, x):
        L = x.shape[1]
        x = self.char_embedding(x) + self.positional_embedding(torch.arange(L, device=x.device))
        return self.output_proj(self.ln_f(self.transformer_blocks(x)))

gpt = GPTish(64, vocab_size, max_name_length).to(device)
gpt_losses = train(gpt, optim.AdamW(gpt.parameters(), lr=3e-3, weight_decay=0.1), STEPS, max(STEPS // 10, 1))
results["GPT-ish"] = val_bpc(gpt)
print(f"book transformer {results['Transformer']:.3f}  vs  GPT-ish {results['GPT-ish']:.3f} bits/char")
for T in (0.5, 1.0, 1.5):
    print(f"T={T}:", generate_samples(gpt, 8, temperature=T))
# TODO-END

# %% [markdown]
# ## 9.10 Tokenisation: the Odyssey 📖
# Characters make sequences long; words make vocabularies huge. The book trains a **word-level** tokenizer with
# Hugging Face `tokenizers` on Homer's Odyssey and reuses the same transformer on chunks of 100 tokens.
# (Needs `uv add tokenizers`. On a laptop, train a few hundred steps; on a GPU, a few thousand.)

# %%
# TODO-BEGIN
# TODO: from tokenizers import Tokenizer, models.WordLevel, pre_tokenizers.Whitespace, trainers.WordLevelTrainer.
#   tokenizer = Tokenizer(WordLevel(unk_token="[UNK]")); pre_tokenizer = Whitespace(); train on CH9/"odyssey.txt".
#   Encode the full text; cut into non-overlapping X/Y windows of 100 tokens (Y shifted by 1). Write get_text_batch.
#   Train Transformer(64, vocab, 100) with SGD lr=0.1 for 500 steps (50 if FAST), batch_fn=get_text_batch.
#   Generate one 60-token sample (decode with tokenizer.decode(ids)).
try:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    tok = Tokenizer(WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.train([str(CH9 / "odyssey.txt")], trainer=WordLevelTrainer(special_tokens=["[UNK]"]))
    ids = tok.encode(open(CH9 / "odyssey.txt", encoding="utf-8").read()).ids
    print("vocab", tok.get_vocab_size(), "tokens", len(ids))
    S = 100
    TX = torch.tensor([ids[i:i + S] for i in range(0, len(ids) - S - 1, S)])
    TY = torch.tensor([ids[i + 1:i + S + 1] for i in range(0, len(ids) - S - 1, S)])
    def get_text_batch(bs=64):
        idx = torch.randint(0, TX.size(0), (bs,))
        return TX[idx].to(device), TY[idx].to(device)
    ody = Transformer(64, tok.get_vocab_size(), S).to(device)
    train(ody, optim.SGD(ody.parameters(), lr=0.1), 50 if FAST else 500, 10 if FAST else 100, batch_fn=get_text_batch)
    with torch.no_grad():
        seq = torch.zeros(1, 1, dtype=torch.long, device=device)
        for _ in range(60):
            nxt = torch.multinomial(F.softmax(ody(seq)[:, -1], -1), 1)
            seq = torch.cat([seq, nxt], 1)
    print(tok.decode(seq[0, 1:].tolist()))
except ImportError:
    print("pip/uv install `tokenizers` to run this section")
# TODO-END

# %% [markdown]
# ## 9.11 ★ Subword tokens: byte-pair encoding
# Real LLMs use **BPE**: start from bytes, repeatedly merge the most frequent adjacent pair. Common words become one
# token, rare words split into pieces, and nothing is ever "unknown". `tiktoken` exposes GPT's tokenizers.

# %%
# TODO-BEGIN
# TODO: import tiktoken; enc = tiktoken.get_encoding("gpt2"). Encode "Telemachus spoke to the suitors" and print each
#   token id with enc.decode([id]). Compare token counts for the first 2000 characters of the Odyssey: characters vs
#   word-level vs GPT-2 BPE. (Skip gracefully if tiktoken or its download is unavailable.)
try:
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    s = "Telemachus spoke to the suitors"
    print([(t, enc.decode([t])) for t in enc.encode(s)])
    chunk = open(CH9 / "odyssey.txt", encoding="utf-8").read()[:2000]
    print("chars", len(chunk), "| words", len(chunk.split()), "| gpt2 BPE", len(enc.encode(chunk)))
except Exception as e:
    print("tiktoken unavailable:", str(e)[:100])
# TODO-END

# %% [markdown]
# ## 9.12 Vision Transformer 📖
# A ViT treats an image as a sentence of **patches**: cut 224×224 into 14×14 = 196 patches of 16×16 pixels, flatten
# each (16·16·3 = 768 numbers), project linearly to the embedding size, prepend a learnable `[CLS]` token, add
# positional embeddings, run a transformer *encoder* (no causal mask: every patch sees every patch), classify
# from `[CLS]`.
#
# `nn.Unfold` cuts the patches (you used it in ch 8.10 for convolution). In practice the patch embedding is written
# as a `Conv2d(3, D, kernel_size=16, stride=16)`, which is mathematically the same thing (★ prove it below).

# %%
from PIL import Image
from torchvision import transforms

# TODO-BEGIN
# TODO: img = Image.open(CH9/"tree.jpg").convert("RGB").resize((224, 224)); x = ToTensor()(img).unsqueeze(0).
#   patches = nn.Unfold(16, stride=16)(x).transpose(1, 2) → [1, 196, 768]. Show the image with a 16-px grid.
#   proj = nn.Linear(768, 768); tokens = proj(patches). cls = nn.Parameter(zeros(1,1,768)); pos = nn.Parameter(zeros(1,197,768)).
#   Encoder: nn.TransformerEncoder(nn.TransformerEncoderLayer(768, nhead=12, batch_first=True), num_layers=2); head
#   Linear(768, 1000) on output[:, 0]. Print shapes at each stage.
#   ★ Show Conv2d(3, 768, 16, stride=16) with weight = proj.weight.view(768, 3, 16, 16) and bias = proj.bias gives the
#   same tokens (flatten(2).transpose(1, 2)).
img = Image.open(CH9 / "tree.jpg").convert("RGB").resize((224, 224))
x = transforms.ToTensor()(img).unsqueeze(0)
patches = nn.Unfold(kernel_size=16, stride=16)(x).transpose(1, 2)
plt.imshow(img)
for t in range(0, 224, 16):
    plt.axvline(t, color="w", lw=0.4); plt.axhline(t, color="w", lw=0.4)
plt.axis("off"); plt.show()
proj = nn.Linear(768, 768)
tokens = proj(patches)
cls = nn.Parameter(torch.zeros(1, 1, 768)); pos = nn.Parameter(torch.zeros(1, 197, 768))
vit_in = torch.cat([cls, tokens], 1) + pos
encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(768, nhead=12, batch_first=True), num_layers=2)
enc = encoder(vit_in)
logits = nn.Linear(768, 1000)(enc[:, 0])
print("x", x.shape, "patches", patches.shape, "tokens", tokens.shape, "vit_in", vit_in.shape, "logits", logits.shape)
conv = nn.Conv2d(3, 768, 16, stride=16)
with torch.no_grad():
    conv.weight.copy_(proj.weight.view(768, 3, 16, 16)); conv.bias.copy_(proj.bias)
assert torch.allclose(conv(x).flatten(2).transpose(1, 2), tokens, atol=1e-4)
print("patch-embedding Linear == Conv2d(stride=16)")
# TODO-END

# %% [markdown]
# ## Challenge: does attention beat counting? ★
# **Hypothesis:** the 6-block transformer (book version, SGD, `STEPS` steps) reaches a validation loss at least
# **0.3 bits/char lower** than the add-one-smoothed bigram.
#
# **Why it might fail:** names are short and mostly local; a bigram captures a lot. And the book trains with plain
# SGD for a fixed number of steps; the model may be undertrained.
#
# **Failure criterion:** reject if `bigram_bpc − transformer_bpc < 0.3`.
#
# Extension: is the gain from *attention* or from *seeing the prefix at all*? The SequenceMLP also sees the prefix.
# Order the five models and explain the ranking in one paragraph: that paragraph is a good Substack section.

# %%
# TODO-BEGIN
# TODO: print the gap and whether the hypothesis survived (use the `results` dict from 9.8/9.9).
gap = results["bigram"] - results["Transformer"]
print(f"bigram {results['bigram']:.3f}  transformer {results['Transformer']:.3f}  gap {gap:.3f}  survived: {gap >= 0.3}")
for k, v in sorted(results.items(), key=lambda kv: kv[1]):
    print(f"  {k:14s} {v:.3f}")
# TODO-END
