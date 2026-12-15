# %% [markdown]
# # 04 · Real-world data as tensors
# **Book chapter 4** · 💻 laptop · ⏱ ~3 h
#
# Networks only eat floating-point tensors. This chapter is about the *translation layer*: how each kind of raw
# data becomes a tensor with a sensible **shape** and **scale**. The pattern repeats for every data type:
#
# > load with a domain library → `torch.from_numpy` → rearrange dimensions → convert dtype → normalise
#
# | Part | Data | Shape you end with | |
# |---|---|---|---|
# | 4.1 | Images (a dog, a batch of cats) | `N × C × H × W` | 📖 |
# | 4.2 | Volumetric CT scan (DICOM) | `N × C × D × H × W` | 📖 |
# | 4.3 | Tabular: wine quality | `N × features` + targets | 📖 |
# | 4.4 | Time series: bike sharing | `N days × C × 24 hours` | 📖 |
# | 4.5 | Text: Pride and Prejudice | `chars × 128` / `words × vocab` | 📖 |
# | 4.6 | Audio: a chirp (waveform and spectrogram) | `C × F × T` | 📖 (online extra) |
# | 4.7 | Video: a cockatoo | `C × T × H × W` | 📖 (online extra) |
# | 4.8 | ★ Embeddings: from one-hot to `nn.Embedding` | `words × d` | ★ |
# | 4.9 | ★ `torchvision.io` and pandas → tensor | | ★ |
# | Challenge | Can one number predict wine quality? | | 📖+★ |

# %%
import sys, pathlib, os
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
import imageio.v2 as imageio
torch.set_printoptions(edgeitems=2, threshold=50, precision=3, linewidth=100)
CH4 = find_book_data() / "p1ch4"
print(sorted(p.name for p in CH4.iterdir()))

# %% [markdown]
# ## 4.1 Images 📖
# Image libraries hand you `H × W × C` (channels last), as `uint8` in 0–255. PyTorch layers expect
# `C × H × W` (channels first). `permute` reorders without copying (remember strides from ch 3).

# %%
# TODO-BEGIN
# TODO: img_arr = imageio.imread(CH4/"image-dog"/"bobby.jpg"); print shape and dtype.
#   img = torch.from_numpy(img_arr); out = img.permute(2, 0, 1); print out.shape.
#   Check `out` shares memory with img_arr (out.data_ptr() vs img.data_ptr()).
img_arr = imageio.imread(CH4 / "image-dog" / "bobby.jpg")
print(img_arr.shape, img_arr.dtype)
img = torch.from_numpy(img_arr)
out = img.permute(2, 0, 1)
print(out.shape, "shares memory:", out.data_ptr() == img.data_ptr())
# TODO-END

# %% [markdown]
# Now a **batch**. Pre-allocate `N × 3 × 256 × 256` of `uint8`, then fill it. PNGs can carry a 4th *alpha*
# (transparency) channel; keep only the first 3.

# %%
# TODO-BEGIN
# TODO: list the .png files in CH4/"image-cats", allocate batch = torch.zeros(n, 3, 256, 256, dtype=torch.uint8),
#   fill each slot: imread → from_numpy → permute(2,0,1) → [:3].
#   Convert to float and scale to [0,1] (batch = batch.float() / 255).
#   Then standardise per channel: for each c, (batch[:, c] - mean) / std. Print per-channel mean/std after.
data_dir = CH4 / "image-cats"
png_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".png"))
batch = torch.zeros(len(png_files), 3, 256, 256, dtype=torch.uint8)
for i, filename in enumerate(png_files):
    batch[i] = torch.from_numpy(imageio.imread(data_dir / filename)).permute(2, 0, 1)[:3]
batch = batch.float() / 255.0
for c in range(batch.shape[1]):
    mean, std = batch[:, c].mean(), batch[:, c].std()
    batch[:, c] = (batch[:, c] - mean) / std
print(batch.shape, batch.mean(dim=(0, 2, 3)), batch.std(dim=(0, 2, 3)))
# TODO-END

# %% [markdown]
# ★ The loop above is fine for teaching; the idiomatic one-liner uses broadcasting and `keepdim`:
# `(batch - batch.mean((0,2,3), keepdim=True)) / batch.std((0,2,3), keepdim=True)`. Prove to yourself that
# `mean((0,2,3), keepdim=True)` has shape `[1,3,1,1]` and why that broadcasts.

# %% [markdown]
# ## 4.2 Volumetric data: a CT scan 📖
# A CT scan is a stack of 2-D slices: one extra spatial dimension, **depth**. Values are *Hounsfield units*
# (air ≈ −1000, water = 0, bone ≈ +1000), stored as `int16`. Part 2 of the book is a whole project on CT scans
# of lungs; this is your first look.

# %%
# TODO-BEGIN
# TODO: vol_arr = imageio.volread(CH4/"volumetric-dicom"/"2-LUNG 3.0  B70f-04083", "DICOM") (note: TWO spaces).
#   Print shape, dtype, min, max. vol = torch.from_numpy(vol_arr).float().unsqueeze(0) → [C=1, D, H, W].
#   Plot slices 25, 50, 75 side by side with cmap="gray".
vol_arr = imageio.volread(CH4 / "volumetric-dicom" / "2-LUNG 3.0  B70f-04083", "DICOM")
print(vol_arr.shape, vol_arr.dtype, vol_arr.min(), vol_arr.max())
vol = torch.from_numpy(vol_arr).float().unsqueeze(0)
print(vol.shape)
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, s in zip(ax, [25, 50, 75]):
    a.imshow(vol_arr[s], cmap="gray"); a.set_title(f"slice {s}"); a.axis("off")
plt.show()
# TODO-END

# %% [markdown]
# ★ A side view: index the *other* axes. `vol_arr[:, 256, :]` is a slice through the body from top to bottom.
# It looks squashed because slice spacing (mm between slices) differs from pixel spacing. Part 2 deals with this
# using the DICOM metadata.

# %%
# TODO-BEGIN
# TODO: show vol_arr[:, 256, :] (coronal) and vol_arr[:, :, 256] (sagittal). Clip the display range to
#   [-1000, 400] HU with vmin/vmax so lungs and soft tissue are visible.
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(vol_arr[:, 256, :], cmap="gray", vmin=-1000, vmax=400); ax[0].set_title("coronal")
ax[1].imshow(vol_arr[:, :, 256], cmap="gray", vmin=-1000, vmax=400); ax[1].set_title("sagittal")
plt.show()
# TODO-END

# %% [markdown]
# ## 4.3 Tabular data: wine quality 📖
# 4 898 white wines, 11 chemical measurements each, plus a quality score 0–10 from tasters.
#
# Three kinds of values to recognise in any table:
# - **continuous** (alcohol %): order and distances mean something
# - **ordinal** (quality score): order means something, distances don't really
# - **categorical** (grape type): neither. Encode with **one-hot**, never as 0,1,2 (that invents an order).

# %%
wine_path = CH4 / "tabular-wine" / "winequality-white.csv"
# TODO-BEGIN
# TODO: load with np.loadtxt(wine_path, dtype=np.float32, delimiter=";", skiprows=1); read the header with
#   csv.reader to get col_list. wineq = torch.from_numpy(...).
#   data = all columns but the last; target = last column as .long().
#   One-hot the target: target_onehot = torch.zeros(N, 10).scatter_(1, target.unsqueeze(1), 1.0)
wineq_numpy = np.loadtxt(wine_path, dtype=np.float32, delimiter=";", skiprows=1)
col_list = next(csv.reader(open(wine_path), delimiter=";"))
wineq = torch.from_numpy(wineq_numpy)
print(wineq.shape, wineq.dtype, col_list)
data = wineq[:, :-1]
target = wineq[:, -1].long()
target_onehot = torch.zeros(target.shape[0], 10).scatter_(1, target.unsqueeze(1), 1.0)
print(target[:5], target_onehot[:2])
#STUB data, target = wineq[:, :-1], wineq[:, -1].long()
# TODO-END

# %% [markdown]
# **Normalising** puts every feature on the same scale (mean 0, std 1). Without it, a feature measured in the
# hundreds (total sulfur dioxide) drowns out one measured in tenths (density), and gradient descent zig-zags
# (you will *see* this in ch 5).

# %%
# TODO-BEGIN
# TODO: data_mean = data.mean(dim=0); data_var = data.var(dim=0);
#   data_normalized = (data - data_mean) / torch.sqrt(data_var). Print the column means/stds after.
data_mean = torch.mean(data, dim=0)
data_var = torch.var(data, dim=0)
data_normalized = (data - data_mean) / torch.sqrt(data_var)
print(data_normalized.mean(0), data_normalized.std(0))
# TODO-END

# %% [markdown]
# **Boolean masks** let you split rows by a condition. The book uses them to compare bad / mid / good wines
# column by column, then tries a one-feature "classifier".

# %%
# TODO-BEGIN
# TODO: bad_indexes = target <= 3; print its shape, dtype and sum. bad_data = data[bad_indexes].
#   Also mid_data = data[(target > 3) & (target < 7)] and good_data = data[target >= 7].
#   Print a table: for each column name, the mean in bad / mid / good.
bad_indexes = target <= 3
print(bad_indexes.shape, bad_indexes.dtype, bad_indexes.sum())
bad_data = data[bad_indexes]
mid_data = data[(target > 3) & (target < 7)]
good_data = data[target >= 7]
bad_mean, mid_mean, good_mean = bad_data.mean(0), mid_data.mean(0), good_data.mean(0)
for i, args in enumerate(zip(col_list, bad_mean, mid_mean, good_mean)):
    print("{:2} {:20} {:6.2f} {:6.2f} {:6.2f}".format(i, *args))
# TODO-END

# %% [markdown]
# Bad wines have more total sulfur dioxide. The book's "model": predict *good* (quality > 5) when total sulfur
# dioxide is below the mid-quality mean (141.83).

# %%
# TODO-BEGIN
# TODO: predicted_indexes = torch.lt(data[:, 6], 141.83); actual_indexes = target > 5.
#   n_matches = (actual & predicted).sum(); print n_matches, precision n_matches/n_predicted, recall n_matches/n_actual.
predicted_indexes = torch.lt(data[:, 6], 141.83)
actual_indexes = target > 5
n_matches = torch.sum(actual_indexes & predicted_indexes).item()
n_predicted = predicted_indexes.sum().item()
n_actual = actual_indexes.sum().item()
print(n_matches, "precision", n_matches / n_predicted, "recall", n_matches / n_actual)
# TODO-END

# %% [markdown]
# ## 4.4 Time series: bike sharing 📖
# Two years of hourly bike rentals in Washington DC (17 520 rows × 17 columns). Each row is one hour. We want
# each sample to be **one day**, a sequence of 24 hours: shape `days × channels × hours`, the layout 1-D
# convolutions and sequence models expect.
#
# Columns: `instant, day, season, yr, mnth, hr, holiday, weekday, workingday, weathersit(9), temp(10), atemp,
# hum, windspeed, casual, registered, cnt`. The date column is converted to the day-of-month number.

# %%
# TODO-BEGIN
# TODO: load CH4/"bike-sharing-dataset"/"hour-fixed.csv" with np.loadtxt(dtype=float32, delimiter=",", skiprows=1,
#   converters={1: lambda x: float(x[8:10])}). bikes = torch.from_numpy(...). Print shape and stride.
#   daily_bikes = bikes.view(-1, 24, bikes.shape[1]); print shape/stride.
#   daily_bikes = daily_bikes.transpose(1, 2); print shape/stride (it's now N x C x L, non-contiguous).
bikes_numpy = np.loadtxt(CH4 / "bike-sharing-dataset" / "hour-fixed.csv", dtype=np.float32, delimiter=",",
                         skiprows=1, converters={1: lambda x: float(x[8:10])})
bikes = torch.from_numpy(bikes_numpy)
print(bikes.shape, bikes.stride())
daily_bikes = bikes.view(-1, 24, bikes.shape[1])
print(daily_bikes.shape, daily_bikes.stride())
daily_bikes = daily_bikes.transpose(1, 2)
print(daily_bikes.shape, daily_bikes.stride())
#STUB daily_bikes = None
# TODO-END

# %% [markdown]
# `weathersit` is categorical (1 = clear … 4 = heavy rain). One-hot it, first for one day, then for all days at once.

# %%
# TODO-BEGIN
# TODO: first_day = bikes[:24].long(); weather_onehot = torch.zeros(24, 4);
#   weather_onehot.scatter_(dim=1, index=first_day[:, 9].unsqueeze(1) - 1, value=1.0)  (the -1 maps 1..4 → 0..3).
#   torch.cat((bikes[:24], weather_onehot), 1) and print the first row.
#   For all days: daily_weather_onehot = torch.zeros(N, 4, 24);
#   scatter_(1, daily_bikes[:, 9, :].long().unsqueeze(1) - 1, 1.0); concat onto daily_bikes along dim 1.
first_day = bikes[:24].long()
weather_onehot = torch.zeros(first_day.shape[0], 4)
weather_onehot.scatter_(dim=1, index=first_day[:, 9].unsqueeze(1) - 1, value=1.0)
print(torch.cat((bikes[:24], weather_onehot), 1)[:1])
daily_weather_onehot = torch.zeros(daily_bikes.shape[0], 4, daily_bikes.shape[2])
daily_weather_onehot.scatter_(1, daily_bikes[:, 9, :].long().unsqueeze(1) - 1, 1.0)
daily_bikes = torch.cat((daily_bikes, daily_weather_onehot), dim=1)
print(daily_bikes.shape)
# TODO-END

# %% [markdown]
# Alternatively treat weather as ordinal and squash it into [0,1]. And rescale temperature, either to [0,1]
# (min-max) or to mean 0 / std 1 (standardise).

# %%
# TODO-BEGIN
# TODO: daily_bikes[:, 9, :] = (daily_bikes[:, 9, :] - 1.0) / 3.0.
#   Standardise temperature channel 10: (x - mean) / std over the whole channel. Print min/max before and after.
daily_bikes[:, 9, :] = (daily_bikes[:, 9, :] - 1.0) / 3.0
temp = daily_bikes[:, 10, :]
print("temp before", temp.min().item(), temp.max().item())
daily_bikes[:, 10, :] = (temp - temp.mean()) / temp.std()
print("temp after ", daily_bikes[:, 10, :].min().item(), daily_bikes[:, 10, :].max().item())
# TODO-END

# %% [markdown]
# ★ Plot it. Always look at your data before modelling it: average rentals by hour for working days vs
# weekends tell two different stories (commute peaks vs a midday hump).

# %%
# TODO-BEGIN
# TODO: cnt is the last original column (index 16). For working days (channel 8 == 1) and non-working days,
#   average cnt over days → 24 values each. Plot both against hour.
cnt = daily_bikes[:, 16, :]
work = daily_bikes[:, 8, 0] == 1
plt.plot(cnt[work].mean(0), label="working day"); plt.plot(cnt[~work].mean(0), label="weekend/holiday")
plt.xlabel("hour"); plt.ylabel("mean rentals"); plt.legend(); plt.show()
# TODO-END

# %% [markdown]
# ## 4.5 Text: Pride and Prejudice 📖
# Two granularities:
# - **characters**: a small fixed alphabet (ASCII = 128) → one-hot each char
# - **words**: a large vocabulary (~7 000 here) → one-hot each word
#
# One-hot vectors are huge and say nothing about meaning ("cat" is as far from "dog" as from "carburettor").
# That is the motivation for embeddings (4.8) and, in Part 2, tokenisers.

# %%
# TODO-BEGIN
# TODO: read CH4/"jane-austen"/"1342-0.txt" (encoding utf8); line = text.split("\n")[200].
#   letter_t = torch.zeros(len(line), 128); for each char of line.lower().strip(), set index ord(c) (0 if ≥128).
text = open(CH4 / "jane-austen" / "1342-0.txt", encoding="utf8").read()
line = text.split("\n")[200]
print(line)
letter_t = torch.zeros(len(line), 128)
for i, letter in enumerate(line.lower().strip()):
    letter_t[i][ord(letter) if ord(letter) < 128 else 0] = 1
print(letter_t.shape, letter_t.sum())
#STUB text, line = "", ""
# TODO-END

# %%
def clean_words(input_str):
    punctuation = '.,;:"!?”“_-'
    word_list = input_str.lower().replace("\n", " ").split()
    return [word.strip(punctuation) for word in word_list]

# TODO-BEGIN
# TODO: words_in_line = clean_words(line). Build word_list = sorted(set(clean_words(text))) and
#   word2index_dict = {w: i}. Print vocabulary size and the index of "impossible".
#   word_t = torch.zeros(len(words_in_line), vocab); one-hot each word; print each word with its index.
#   Finally word_t.unsqueeze(1) → [words, 1, vocab] (a batch dimension of 1).
words_in_line = clean_words(line)
word_list = sorted(set(clean_words(text)))
word2index_dict = {word: i for (i, word) in enumerate(word_list)}
print(len(word2index_dict), word2index_dict.get("impossible"))
word_t = torch.zeros(len(words_in_line), len(word2index_dict))
for i, word in enumerate(words_in_line):
    word_index = word2index_dict[word]
    word_t[i][word_index] = 1
    print("{:2} {:4} {}".format(i, word_index, word))
print(word_t.unsqueeze(1).shape)
#STUB word2index_dict = {}
# TODO-END

# %% [markdown]
# ## 4.6 Audio 📖 (from the book's online material)
# Sound is air pressure over time: a 1-D **waveform** sampled thousands of times per second. A **spectrogram**
# (short-time Fourier transform) turns it into a 2-D image, frequency × time, which CNNs handle well. Stereo =
# 2 channels.

# %%
# TODO-BEGIN
# TODO: import scipy.io.wavfile as wavfile; freq, waveform_arr = wavfile.read(CH4/"audio-chirp"/"1-100038-A-14.wav").
#   waveform = torch.from_numpy(waveform_arr).float(); print freq, shape, dtype of the raw array.
#   from scipy import signal; f_arr, t_arr, sp_arr = signal.spectrogram(waveform_arr, freq).
#   Make a fake stereo pair (left = right = sp_arr) and torch.stack them → [2, F, T].
#   Plot the waveform and log10 of the spectrogram.
import scipy.io.wavfile as wavfile
from scipy import signal
freq, waveform_arr = wavfile.read(CH4 / "audio-chirp" / "1-100038-A-14.wav")
waveform = torch.from_numpy(waveform_arr).float()
print(freq, waveform_arr.shape, waveform_arr.dtype)
f_arr, t_arr, sp_arr = signal.spectrogram(waveform_arr, freq)
sp_t = torch.stack((torch.from_numpy(sp_arr), torch.from_numpy(sp_arr)), dim=0)
print(sp_t.shape)
fig, ax = plt.subplots(1, 2, figsize=(12, 3))
ax[0].plot(waveform.numpy()); ax[0].set_title("waveform")
ax[1].pcolormesh(t_arr, f_arr, np.log10(sp_arr + 1e-6)); ax[1].set_title("log spectrogram")
plt.show()
# TODO-END

# %% [markdown]
# ## 4.7 Video 📖 (online material)
# Video = images over time: `C × T × H × W` (time takes the place of depth, so 3-D convs apply), or
# `T × C × H × W` if you treat frames as a batch for a 2-D CNN.
#
# Careful with memory: this clip is 280 frames of 1280×720. As float32 that is 280·3·720·1280·4 bytes ≈ 3 GB.
# We keep every 4th frame and every 4th pixel, and stay in `uint8` until needed.

# %%
# TODO-BEGIN
# TODO: reader = imageio.get_reader(CH4/"video-cockatoo"/"cockatoo.mp4"); meta = reader.get_meta_data().
#   Note meta['nframes'] may be inf with new ffmpeg: use reader.count_frames() instead.
#   Allocate video = torch.empty(3, T, H//4, W//4, dtype=torch.uint8) for T = ceil(n_frames / 4) frames
#   (FAST: only the first 40 frames), fill it from frames[::4, ::4] permuted to C×H×W.
#   Show 4 frames, and build the T×C×H×W version with video.permute(1, 0, 2, 3).
reader = imageio.get_reader(CH4 / "video-cockatoo" / "cockatoo.mp4")
meta = reader.get_meta_data()
n_frames = min(reader.count_frames(), 40 if FAST else 10_000)
W, H = meta["size"]
keep = range(0, n_frames, 4)
video = torch.empty(3, len(keep), H // 4, W // 4, dtype=torch.uint8)
for j, i in enumerate(keep):
    frame = torch.from_numpy(reader.get_data(i)[::4, ::4])
    video[:, j] = frame.permute(2, 0, 1)
print(meta["fps"], n_frames, video.shape)
fig, ax = plt.subplots(1, 4, figsize=(14, 3))
for a, t in zip(ax, np.linspace(0, video.shape[1] - 1, 4).astype(int)):
    a.imshow(video[:, t].permute(1, 2, 0)); a.set_title(f"t={t}"); a.axis("off")
plt.show()
print(video.permute(1, 0, 2, 3).shape)
# TODO-END

# %% [markdown]
# ## 4.8 ★ Embeddings: from one-hot to dense vectors
# Multiplying a one-hot vector by a matrix `W` (vocab × d) just **selects one row** of `W`. `nn.Embedding` is
# that lookup table, done efficiently with integer indices instead of a huge sparse multiply. The rows are
# learned, so words used in similar contexts end up with similar vectors.
#
# Analogy: one-hot is a seat number in a stadium (tells you nothing about the person); an embedding is a short
# description of them ("tall, loud, wears red").

# %%
# TODO-BEGIN
# TODO: emb = torch.nn.Embedding(len(word2index_dict), 16). idx = torch.tensor([word2index_dict[w] for w in words_in_line]).
#   Show emb(idx).shape. Prove the one-hot equivalence: word_t @ emb.weight equals emb(idx) (allclose).
#   Count parameters of the one-hot→linear approach vs the embedding: they are the same matrix!
emb = torch.nn.Embedding(len(word2index_dict), 16)
idx = torch.tensor([word2index_dict[w] for w in words_in_line])
print(emb(idx).shape)
assert torch.allclose(word_t @ emb.weight, emb(idx))
print("embedding params:", emb.weight.numel())
# TODO-END

# %% [markdown]
# ## 4.9 ★ Faster loaders: `torchvision.io` and pandas
# - `torchvision.io.decode_image` reads JPEG/PNG straight into a `C×H×W uint8` tensor (no PIL, no permute).
# - For real tables use **pandas**: it handles headers, missing values and categorical columns. `df.to_numpy()`
#   then `torch.from_numpy`, or `torch.tensor(df.values, dtype=torch.float32)`.

# %%
# TODO-BEGIN
# TODO: from torchvision.io import decode_image; t = decode_image(str(CH4/"image-dog"/"bobby.jpg")); print shape, dtype
#   and assert it equals `out` from 4.1.
#   import pandas as pd; df = pd.read_csv(wine_path, sep=";"); print df.describe().T[["mean","std"]].head();
#   X = torch.tensor(df.drop(columns="quality").values, dtype=torch.float32); assert torch.equal(X, data).
from torchvision.io import decode_image
import pandas as pd
t = decode_image(str(CH4 / "image-dog" / "bobby.jpg"))
print(t.shape, t.dtype, "same as imageio:", torch.equal(t, out))
df = pd.read_csv(wine_path, sep=";")
print(df.describe().T[["mean", "std"]].head())
X = torch.tensor(df.drop(columns="quality").values, dtype=torch.float32)
assert torch.equal(X, data)
# TODO-END

# %% [markdown]
# ## Challenge: can one number predict wine quality?
# The book's sulfur-dioxide threshold gets precision ≈ 0.61. But 66% of wines are "good" (quality > 5), so
# guessing *good* for every wine already gets precision 0.66.
#
# **Hypothesis:** at least one of the 11 features, with the best single threshold (either direction), beats the
# always-good baseline's **accuracy** by ≥ 5 points.
#
# **Experiment:** for each feature, try 50 thresholds (feature quantiles) and both directions (`<` and `>`),
# record the best accuracy. Use only the first 70% of rows to *choose* the threshold, and report accuracy on the
# remaining 30% (otherwise you fit the threshold to the data you score on).
#
# **Failure criterion:** reject if no feature beats the baseline by ≥ 5 points on the held-out 30%.

# %%
# TODO-BEGIN
# TODO: shuffle row indices with a fixed generator; split 70/30. y = target > 5.
#   baseline = max(y_test.float().mean(), 1 - mean). For each feature j: thresholds = torch.quantile(train col,
#   torch.linspace(0.02, 0.98, 50)); for each threshold and direction compute train accuracy; keep the best;
#   evaluate it on test. Print a sorted table and whether the hypothesis survived.
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(data), generator=g)
n_tr = int(0.7 * len(data))
tr, te = perm[:n_tr], perm[n_tr:]
y = target > 5
baseline = max(y[te].float().mean().item(), 1 - y[te].float().mean().item())
results = []
for j, name in enumerate(col_list[:-1]):
    col_tr, col_te = data[tr, j], data[te, j]
    best = (0, None, None)
    for th in torch.quantile(col_tr, torch.linspace(0.02, 0.98, 50)):
        for direction in ("<", ">"):
            pred = col_tr < th if direction == "<" else col_tr > th
            acc = (pred == y[tr]).float().mean().item()
            if acc > best[0]:
                best = (acc, th.item(), direction)
    _, th, d = best
    pred_te = col_te < th if d == "<" else col_te > th
    results.append(((pred_te == y[te]).float().mean().item(), name, d, th))
for acc, name, d, th in sorted(results, reverse=True):
    print(f"{name:22s} {d} {th:8.3f}   test acc {acc:.3f}")
print(f"baseline {baseline:.3f}; hypothesis survived: {results and max(results)[0] >= baseline + 0.05}")
# TODO-END

# %% [markdown]
# Whatever the answer, notice the method: a **baseline**, a **held-out set**, and a pre-stated criterion. When you
# write the Substack post about this course, this is the part readers rarely see done properly.
