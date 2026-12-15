# Deep Learning Experiments

Hands-on deep learning work: notebooks I write while studying, and the small experiments behind posts on my Substack, [The Meta Gradient](https://vinodanbalagan.substack.com/).

Right now the main thread is working through **[Deep Learning with PyTorch, 2nd Edition](https://github.com/deep-learning-with-pytorch/dlwpt-code-2e)** (Viehmann, Stevens, Antiga, Huang) chapter by chapter, doing the exercises myself rather than copying the reference code.

> 3D deep learning lives in a separate repository. This one stays focused on PyTorch fundamentals and 2D vision experiments.

---

## Contents

| Folder | What's inside | Status |
|---|---|---|
| [`DLWPT_2e/`](DLWPT_2e) | **Full course built on the book**: one notebook per chapter, `exercises/` (TODO comments) + `solutions/` (runnable code), ★ extras beyond the book, a hypothesis-driven challenge per chapter | Part 1 ready |
| [`Deep Learning with Pytorch/`](Deep%20Learning%20with%20Pytorch) | Book notebooks: tensors, real-world data as tensors (images, volumetric, tabular, time series, text), pretrained models incl. CycleGAN | In progress |
| [`mnist_cnn/`](mnist_cnn) | CNN digit classifier: training curves, confusion matrix, conv1 activation maps, noise-robustness test | Done |
| [`YOLO/`](YOLO) | Comparing YOLO versions on street, bus, person and nature scenes: speed vs accuracy | Done |
| [`Semantic Segmentation/`](Semantic%20Segmentation) | Pixel-level segmentation experiment | Done |
| [`Panoptic Segmentation/`](Panoptic%20Segmentation) | Panoptic segmentation on street scenes | Done |
| [`Vision_Transformer_and_Diffusion/`](Vision_Transformer_and_Diffusion) | ViT attention maps and Stable Diffusion generation | Done |
| [`FastAI_Deep Learning for Coders/`](FastAI_Deep%20Learning%20for%20Coders) | "Is it a bird?" and a galaxy classifier from the fast.ai course | Done |

---

## Deep Learning with PyTorch (2nd ed.): progress

Reference code: [deep-learning-with-pytorch/dlwpt-code-2e](https://github.com/deep-learning-with-pytorch/dlwpt-code-2e). I work through it as a single course in [`DLWPT_2e/`](DLWPT_2e) (see its README).

**Part 1: Core PyTorch** (runs on a laptop)

- [x] Ch 2: Pretrained networks (ResNet, CycleGAN, inpainting)
- [x] Ch 3: Tensors
- [ ] Ch 4: Real-world data as tensors: images, volumetric CT, tabular, time series ← *current*
- [ ] Ch 5: Learning mechanics: parameter estimation, autograd, optimizers
- [ ] Ch 6: Neural networks with `torch.nn`
- [ ] Ch 7: Datasets and image classification (birds vs airplanes)
- [ ] Ch 8: Convolutions

**Part 2: Bigger models and a real project** (needs a GPU, run on RunPod)

- [ ] Ch 9: Attention and tokenization
- [ ] Ch 10: Diffusion models
- [ ] Ch 11–15: End-to-end CT project: data loading, classification, metrics, segmentation and fine-tuning
- [ ] Ch 16: Distributed training (`torchrun`, DDP)
- [ ] Ch 17: Deployment (`torch.compile`, export, serving)

*Chapter topics are read from the folder layout of the reference repo; I'll correct titles against the book as I go.*

---

## Blog posts from these experiments

- [YOLO: the challenge of seeing like a human](https://www.linkedin.com/pulse/challenge-seeing-like-human-vinod-anbalagan-3zblc)
- [From boxes to pixels: semantic segmentation](https://www.linkedin.com/pulse/from-boxes-pixels-resilient-ai-showdown-vinod-anbalagan-qmxuc)
- [Panoptic segmentation](https://www.linkedin.com/pulse/panoptic-segmentation-vinod-anbalagan-ramvc)
- [From seeing reality to creating new worlds: ViT and diffusion](https://www.linkedin.com/pulse/ai-vision-saga-from-seeing-reality-creating-new-worlds-anbalagan-lqykc)

New write-ups go to [The Meta Gradient](https://vinodanbalagan.substack.com/) on Substack.

---

## Running the notebooks

```bash
git clone https://github.com/VinodAnbalagan/Deep_Learning_Experiments.git
cd Deep_Learning_Experiments
pip install torch torchvision jupyter matplotlib numpy pandas
jupyter lab
```

Part 1 runs on a laptop CPU (or Apple Silicon `mps`). Part 2 of the book needs a GPU and a lot of disk, so those notebooks are meant for a cloud GPU.
