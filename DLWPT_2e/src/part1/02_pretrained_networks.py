# %% [markdown]
# # 02 · Pretrained networks
# **Book chapter 2** · 💻 laptop (the Stable Diffusion demo is 🔶 GPU-friendly but optional) · ⏱ ~2 h
#
# Before learning how networks are *built*, the book shows what trained networks can *do*. The point of this
# chapter is the **inference recipe**, which never changes:
#
# > load weights → put model in `eval()` → preprocess input exactly as in training → add a batch dimension →
# > forward pass under `no_grad` → post-process the output (softmax, argmax, rescale …)
#
# | Part | Topic | |
# |---|---|---|
# | 2.1 | The torchvision model zoo; AlexNet vs ResNet | 📖 |
# | 2.2 | Classifying Bobby the dog with ResNet-101 | 📖 |
# | 2.3 | ★ The modern weights API: `weights.transforms()`, `weights.meta` | ★ |
# | 2.4 | A GAN: CycleGAN turns a horse into a zebra | 📖 |
# | 2.5 | Model zoos: Hugging Face text generation, image captioning | 📖 |
# | 2.6 | Segment-then-inpaint with SAM + Stable Diffusion | 📖 (optional, heavy) |
# | 2.7 | Your first full train → save → load cycle (MNIST) | 📖 |
# | 2.8 | ★ `torch.hub` | ★ |
# | Challenge | How robust is ResNet to rotation? | ★ |

# %%
import sys, pathlib
sys.path.insert(0, str(pathlib.Path.cwd().parents[1]))
from dlwpt_utils import *

import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import models, transforms

BOOK_DATA = find_book_data()
CH2 = BOOK_DATA / "p1ch2"
device = get_device()
seed_everything(0)
print(device, CH2)

# %% [markdown]
# ## 2.1 The torchvision model zoo 📖
# `torchvision.models` holds architectures (Python classes) and, separately, **weights** (numbers learned on a
# dataset). An architecture without weights is an untrained network: random numbers that output noise.
#
# Analogy: the architecture is a recipe card, the weights are a chef's years of practice. `models.AlexNet()`
# gives you the card; `models.resnet101(weights=...)` gives you the chef.

# %%
# TODO-BEGIN
# TODO: print how many models models.list_models() knows, and the first 15 names.
#   Then build an *untrained* AlexNet (models.AlexNet()) and print it. Count its parameters with count_params.
names = models.list_models()
print(len(names), names[:15])
alexnet = models.AlexNet()
print(alexnet)
print(f"AlexNet params: {count_params(alexnet):,}")
# TODO-END

# %% [markdown]
# ## 2.2 Classifying Bobby with ResNet-101 📖
# ResNet (2015) made very deep networks trainable with **skip connections** (you build one in ch 8).
# ImageNet models expect a specific input: 224×224 crops, values scaled to [0,1], then normalised with the
# ImageNet channel means/stds. Feed it anything else and accuracy silently drops: the network sees a
# "distribution" it never trained on.

# %%
# TODO-BEGIN
# TODO: build resnet101 with weights=models.ResNet101_Weights.IMAGENET1K_V1 (downloads ~170 MB once).
#   Build the book's preprocess pipeline with transforms.Compose:
#   Resize(256) -> CenterCrop(224) -> ToTensor() -> Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
#   Open CH2/"bobby.jpg" with PIL and show it.
resnet = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
img = Image.open(CH2 / "bobby.jpg")
plt.imshow(img); plt.axis("off"); plt.show()
# TODO-END

# %% [markdown]
# Networks always take a **batch**: shape `[N, C, H, W]`. One image is `[3, 224, 224]`, so we add a leading
# dimension with `unsqueeze(0)`. `eval()` switches layers like BatchNorm and Dropout to inference behaviour
# (forgetting it is one of the most common bugs in PyTorch: predictions become noisy or wrong).

# %%
# TODO-BEGIN
# TODO: preprocess img, unsqueeze to a batch of 1, put resnet in eval mode, run it under torch.no_grad().
#   Print the output shape (should be [1, 1000]: one score, a "logit", per ImageNet class).
img_t = preprocess(img)
batch_t = torch.unsqueeze(img_t, 0)
resnet.eval()
with torch.no_grad():
    out = resnet(batch_t)
print(img_t.shape, batch_t.shape, out.shape)
#STUB out = torch.zeros(1, 1000)
# TODO-END

# %%
# TODO-BEGIN
# TODO: read CH2/"imagenet_classes.txt" into a list `labels` (one per line).
#   Get the top class with torch.max(out, 1); convert logits to percentages with softmax(dim=1)*100.
#   Print the label + confidence, then the top-5 using torch.sort(out, descending=True).
with open(CH2 / "imagenet_classes.txt") as f:
    labels = [line.strip() for line in f.readlines()]
_, index = torch.max(out, 1)
percentage = F.softmax(out, dim=1)[0] * 100
print(labels[index.item()], round(percentage[index.item()].item(), 2))
_, indices = torch.sort(out, descending=True)
print([(labels[idx], round(percentage[idx].item(), 2)) for idx in indices[0][:5]])
#STUB labels = [str(i) for i in range(1000)]
# TODO-END

# %% [markdown]
# **Logits vs probabilities.** The raw outputs are *logits*: unbounded scores. Softmax turns them into a
# probability distribution: `exp(z_i) / Σ exp(z_j)`. It keeps the ranking (argmax of logits = argmax of
# probabilities), which is why you can skip softmax when you only need the top class.
#
# A softmax "confidence" is **not** a calibrated probability. A network can be 99% sure about an image of
# static noise. Keep that in mind when you write about models on Substack.

# %% [markdown]
# ## 2.3 ★ The modern weights API
# Since torchvision 0.13, each weights enum carries its own preprocessing and class names. Use this instead of
# copy-pasting normalisation constants: it guarantees you preprocess exactly as the weights were trained.

# %%
# TODO-BEGIN
# TODO: w = models.ResNet101_Weights.IMAGENET1K_V1. Print w.transforms() and the keys of w.meta.
#   Using w.transforms() and w.meta["categories"], redo the top-5 prediction for Bobby.
#   Compare with IMAGENET1K_V2 weights (trained with a better recipe): print both top-1 accuracies from
#   w.meta["_metrics"]["ImageNet-1K"]["acc@1"].
w = models.ResNet101_Weights.IMAGENET1K_V1
print(w.transforms())
print(list(w.meta.keys()))
probs = F.softmax(resnet(w.transforms()(img).unsqueeze(0)), dim=1)[0].detach()
top = probs.topk(5)
print([(w.meta["categories"][i], round(p.item() * 100, 2)) for p, i in zip(top.values, top.indices)])
for ww in (models.ResNet101_Weights.IMAGENET1K_V1, models.ResNet101_Weights.IMAGENET1K_V2):
    print(ww, ww.meta["_metrics"]["ImageNet-1K"]["acc@1"])
# TODO-END

# %% [markdown]
# ## 2.4 CycleGAN: horse → zebra 📖
# A **GAN** pairs two networks: a *generator* that makes images and a *discriminator* that tries to tell real
# from fake. They are trained against each other, like a forger and a detective improving together.
# **CycleGAN** adds a twist: it learns horse→zebra *and* zebra→horse, and asks that going there and back gives
# the original image ("cycle consistency"). This lets it train without paired photos.
#
# Below is the book's generator. Read it as: downsample twice → 9 residual blocks → upsample twice. The
# weights come from the book's 1st-edition repo (45 MB).

# %%
class ResNetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, bias=True), nn.InstanceNorm2d(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, bias=True), nn.InstanceNorm2d(dim))

    def forward(self, x):
        return x + self.conv_block(x)  # the skip connection


class ResNetGenerator(nn.Module):
    def __init__(self, input_nc=3, output_nc=3, ngf=64, n_blocks=9):
        super().__init__()
        # TODO-BEGIN
        # TODO: build self.model = nn.Sequential(*layers) where layers are:
        #   ReflectionPad2d(3), Conv2d(input_nc, ngf, 7, padding=0), InstanceNorm2d(ngf), ReLU(True)
        #   2x downsampling: for i in 0,1 (mult=2**i): Conv2d(ngf*mult, ngf*mult*2, 3, stride=2, padding=1),
        #       InstanceNorm2d, ReLU
        #   n_blocks x ResNetBlock(ngf*4)
        #   2x upsampling: for i in 0,1 (mult=2**(2-i)): ConvTranspose2d(ngf*mult, ngf*mult//2, 3, stride=2,
        #       padding=1, output_padding=1), InstanceNorm2d, ReLU
        #   ReflectionPad2d(3), Conv2d(ngf, output_nc, 7, padding=0), Tanh()
        #   The layer ORDER must match exactly, or the saved weights will not load.
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(input_nc, ngf, 7, padding=0, bias=True),
                  nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        for i in range(2):
            mult = 2 ** i
            layers += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1, bias=True),
                       nn.InstanceNorm2d(ngf * mult * 2), nn.ReLU(True)]
        layers += [ResNetBlock(ngf * 4) for _ in range(n_blocks)]
        for i in range(2):
            mult = 2 ** (2 - i)
            layers += [nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, stride=2, padding=1,
                                          output_padding=1, bias=True),
                       nn.InstanceNorm2d(ngf * mult // 2), nn.ReLU(True)]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, output_nc, 7, padding=0), nn.Tanh()]
        self.model = nn.Sequential(*layers)
        #STUB self.model = nn.Identity()
        # TODO-END

    def forward(self, x):
        return self.model(x)

# %%
H2Z_URL = ("https://raw.githubusercontent.com/deep-learning-with-pytorch/dlwpt-code/"
           "master/data/p1ch2/horse2zebra_0.4.0.pth")
h2z_path = DATA_UNV / "horse2zebra_0.4.0.pth"
if not h2z_path.exists():
    torch.hub.download_url_to_file(H2Z_URL, str(h2z_path))

# TODO-BEGIN
# TODO: netG = ResNetGenerator(); load the state dict from h2z_path (torch.load(..., weights_only=True)),
#   switch to eval mode.
#   Preprocess CH2/"horse.jpg" with Resize(256) + ToTensor() (no normalisation: the GAN was trained on [0,1]),
#   run it (no_grad), then map the Tanh output from [-1,1] back to [0,1] with (out+1)/2.
#   Show input and output side by side.
netG = ResNetGenerator()
netG.load_state_dict(torch.load(h2z_path, weights_only=True))
netG.eval()
gan_pre = transforms.Compose([transforms.Resize(256), transforms.ToTensor()])
horse = Image.open(CH2 / "horse.jpg")
with torch.no_grad():
    batch_out = netG(gan_pre(horse).unsqueeze(0))
out_t = (batch_out.squeeze(0) + 1.0) / 2.0
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(horse); ax[1].imshow(out_t.permute(1, 2, 0).clamp(0, 1))
for a in ax: a.axis("off")
plt.show()
# TODO-END

# %% [markdown]
# Notice what the GAN gets wrong (the book shows it too): stripes leak onto the rider and background. The
# generator never learned *what a horse is*; it learned texture statistics. Keep this in mind for your world
# model work: a model can produce convincing pixels with no object-level understanding.

# %% [markdown]
# ## 2.5 Model zoos: Hugging Face 📖
# The book shows that "pretrained" goes far beyond torchvision. Hugging Face `transformers` wraps thousands of
# models behind `pipeline(...)`. Needs `uv add transformers` and internet; set `DLWPT_SKIP_HF=1` to skip.

# %%
if not SKIP_HF:
    # TODO-BEGIN
    # TODO: from transformers import pipeline; build a 'text-generation' pipeline with model='gpt2' and
    #   complete the prompt "AI models are so smart they can replace my" with max_new_tokens=15.
    #   Then caption bobby.jpg and horse.jpg with BLIP:
    #   BlipProcessor / BlipForConditionalGeneration from "Salesforce/blip-image-captioning-large";
    #   inputs = processor(image, return_tensors="pt"); out = model.generate(**inputs);
    #   processor.decode(out[0], skip_special_tokens=True)
    from transformers import pipeline, BlipProcessor, BlipForConditionalGeneration
    generator = pipeline("text-generation", model="gpt2")
    print(generator("AI models are so smart they can replace my", max_new_tokens=15)[0]["generated_text"])
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    blip = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
    for name in ["bobby.jpg", "horse.jpg"]:
        image = Image.open(CH2 / name).convert("RGB")
        out_ids = blip.generate(**processor(image, return_tensors="pt"), max_new_tokens=30)
        print(name, "->", processor.decode(out_ids[0], skip_special_tokens=True))
    # TODO-END

# %% [markdown]
# ## 2.6 Segment, then inpaint (optional, heavy) 📖
# The book's 2nd edition replaces "horse→zebra by GAN" with a modern pipeline:
# 1. **SAM** (Segment Anything) turns a single clicked point into a mask of the horse.
# 2. **Stable Diffusion inpainting** repaints only the masked pixels from a text prompt.
#
# The diffusion step downloads ~5 GB and takes minutes on a Mac; it is quick on a RunPod GPU. Flip the flag
# when you want to try it.

# %%
RUN_INPAINTING = False  # set True to run (downloads SAM ~375 MB + SD-2 inpainting ~5 GB)

if RUN_INPAINTING and not SKIP_HF:
    # TODO-BEGIN
    # TODO: (a) SAM: SamModel/SamProcessor from "facebook/sam-vit-base". input_points=[[[3000, 1500]]] (a pixel on
    #   the horse). Run the model, then processor.image_processor.post_process_masks(outputs.pred_masks,
    #   inputs["original_sizes"], inputs["reshaped_input_sizes"])[0][0][1] is a boolean mask. Save it as an image.
    #   (b) StableDiffusionInpaintPipeline.from_pretrained("stabilityai/stable-diffusion-2-inpainting",
    #   torch_dtype=float16 on cuda / float32 otherwise). Call pipe(prompt=..., image=horse, mask_image=mask,
    #   negative_prompt=..., guidance_scale=7.5, strength=0.8, generator=torch.Generator().manual_seed(42)).
    from transformers import SamModel, SamProcessor
    from diffusers import StableDiffusionInpaintPipeline
    import numpy as np
    sam = SamModel.from_pretrained("facebook/sam-vit-base").to(device)
    sam_proc = SamProcessor.from_pretrained("facebook/sam-vit-base")
    inputs = sam_proc(horse, input_points=[[[3000, 1500]]], return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = sam(**inputs)
    mask = sam_proc.image_processor.post_process_masks(
        outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0][0][1].numpy()
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        "stabilityai/stable-diffusion-2-inpainting", torch_dtype=dtype).to(device)
    result = pipe(prompt="a zebra replacing the original horse, same pose, same lighting, background unchanged",
                  image=horse, mask_image=mask_img, negative_prompt="distorted background, blurry, text, watermark",
                  guidance_scale=7.5, strength=0.8, generator=torch.Generator("cpu").manual_seed(42)).images[0]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, im, t in zip(ax, [horse, mask_img, result], ["input", "SAM mask", "inpainted"]):
        a.imshow(im); a.set_title(t); a.axis("off")
    plt.show()
    # TODO-END

# %% [markdown]
# ## 2.7 Train → save → load: MNIST 📖
# The book closes the chapter with a tiny end-to-end training run so you see the whole lifecycle once. Don't
# worry about understanding every line: chapters 5–8 take each piece apart. Notice the shape of the loop:
#
# ```
# for each epoch:
#     for each batch:
#         zero grads → forward → loss → backward → optimizer step
# ```

# %%
from torchvision import datasets
mnist_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = datasets.MNIST(DATA_UNV / "mnist", train=True, download=True, transform=mnist_tf)
mnist_test = datasets.MNIST(DATA_UNV / "mnist", train=False, download=True, transform=mnist_tf)
if FAST:
    mnist_train = torch.utils.data.Subset(mnist_train, range(2000))
    mnist_test = torch.utils.data.Subset(mnist_test, range(500))
train_loader = torch.utils.data.DataLoader(mnist_train, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(mnist_test, batch_size=1000)


class MnistNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        return F.log_softmax(self.fc2(x), dim=1)

# %%
# TODO-BEGIN
# TODO: seed with torch.manual_seed(4242). Create MnistNet on `device` and SGD(lr=0.01, momentum=0.5).
#   Train for n_epochs (3 is enough; 1 if FAST): for each batch move data/target to device,
#   zero_grad, forward, F.nll_loss, backward, step. Print the last loss each epoch.
torch.manual_seed(4242)
model = MnistNet().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.5)
n_epochs = 1 if FAST else 3
for epoch in range(n_epochs):
    model.train()
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        loss = F.nll_loss(model(data), target)
        loss.backward()
        optimizer.step()
    print(f"epoch {epoch}  last-batch loss {loss.item():.4f}")
#STUB model = MnistNet().to(device)
# TODO-END

# %%
def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)).argmax(1).cpu()
            correct += (pred == y).sum().item(); total += len(y)
    return correct / total

# TODO-BEGIN
# TODO: print test accuracy. Save model.state_dict() to DATA_UNV/"mnist.pth". Build a NEW MnistNet, load the
#   file into it (weights_only=True), and check it gives the same accuracy.
#   Why save the state_dict and not the whole model object? The state_dict is just named tensors; pickling the
#   whole object ties the file to your exact class definition and module path.
acc = accuracy(model, test_loader)
torch.save(model.state_dict(), DATA_UNV / "mnist.pth")
reloaded = MnistNet().to(device)
reloaded.load_state_dict(torch.load(DATA_UNV / "mnist.pth", weights_only=True))
acc2 = accuracy(reloaded, test_loader)
print(f"test acc {acc:.4f}  reloaded {acc2:.4f}")
assert abs(acc - acc2) < 1e-9
# TODO-END

# %% [markdown]
# ## 2.8 ★ `torch.hub`
# `torch.hub.load("owner/repo", "entrypoint")` pulls a `hubconf.py` from any GitHub repo and builds the model.
# Many research codebases (DINOv2, MiDaS depth, YOLOv5) publish models this way. It runs code from that repo,
# so only use repos you trust.
#
# ```python
# dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")   # self-supervised ViT features
# ```
# DINOv2 features are a common backbone for world models in robotics: worth trying when you reach Part 2.

# %% [markdown]
# ## Challenge: how robust is ResNet to rotation? ★
# **Hypothesis (write yours before running):** ResNet-101's top-1 class for Bobby stays a dog breed
# (`golden retriever` or similar) for rotations up to ±30°, because ImageNet photos are often slightly tilted.
#
# **Experiment:** rotate Bobby by −90…90° in 15° steps (`transforms.functional.rotate`), record top-1 label and
# its probability.
#
# **Failure criterion:** the hypothesis is rejected if the top-1 label changes at any angle with |θ| ≤ 30°.
#
# Then answer: where does confidence fall off a cliff? Does a dog-breed label survive longer than its
# probability does?

# %%
# TODO-BEGIN
# TODO: loop over angles range(-90, 91, 15). For each, rotate the PIL image with
#   transforms.functional.rotate(img, angle), preprocess, run resnet (no_grad), record label + prob.
#   Print a table and plot prob vs angle. Then print whether the hypothesis survived.
angles = list(range(-90, 91, 15))
rows = []
resnet.eval()
with torch.no_grad():
    for a in angles:
        x = preprocess(transforms.functional.rotate(img, a)).unsqueeze(0)
        p = F.softmax(resnet(x), dim=1)[0]
        conf, idx = p.max(0)
        rows.append((a, labels[idx], conf.item()))
for a, lab, c in rows:
    print(f"{a:>4}°  {lab:30s} {c:.3f}")
plt.plot(angles, [r[2] for r in rows], "o-"); plt.xlabel("rotation (deg)"); plt.ylabel("top-1 prob"); plt.show()
base = dict((a, l) for a, l, _ in rows)[0]
survived = all(l == base for a, l, _ in rows if abs(a) <= 30)
print("hypothesis survived:", survived)
# TODO-END
