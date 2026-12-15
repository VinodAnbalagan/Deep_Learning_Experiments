# Deep Learning with PyTorch (2nd ed.): the full course

A study course built around **[Deep Learning with PyTorch, 2nd Edition](https://www.manning.com/books/deep-learning-with-pytorch-second-edition)**
(Viehmann, Stevens, Antiga, Huang), following the book's reference code
([dlwpt-code-2e](https://github.com/deep-learning-with-pytorch/dlwpt-code-2e)) and adding the things a researcher
needs that the book leaves out (marked ★).

Each chapter is **one notebook you can do in a sitting**, instead of the book's many small notebooks.

```
DLWPT_2e/
├── exercises/part1/   ← work here: explanations + TODO comments, no code
├── solutions/part1/   ← the same notebooks with full, runnable code
├── src/part1/         ← single source both are generated from (edit these, then run tools/build.py)
├── tools/build.py     ← src → exercises + solutions
├── tools/check.py     ← runs every solution notebook top to bottom (smoke test)
├── dlwpt_utils.py     ← device picking, seeding, finding the book's data
└── data-unversioned/  ← downloads & checkpoints (git-ignored)
```

## Part 1: core PyTorch (laptop: CPU or Apple `mps`)

| # | Notebook | Book | ★ Beyond the book | Challenge (hypothesis → failure criterion) |
|---|---|---|---|---|
| 00 | Setup and roadmap | – | device check, data map, 2-day plan | – |
| 02 | Pretrained networks | ch 2 | weights API, `torch.hub` | ResNet vs rotation |
| 03 | Tensors | ch 3 | views/copies, gather/scatter, `einsum`, fp16 vs bf16 | float16 accumulation error |
| 04 | Real-world data as tensors | ch 4 (+ audio, video) | embeddings, `torchvision.io`, pandas | can one feature predict wine quality? |
| 05 | Mechanics of learning | ch 5 | graph internals, own optimizer, LR schedules, custom `autograd.Function`, `torch.func` | linear vs quadratic thermometer (LOO) |
| 06 | Neural networks | ch 6 | `Linear` from scratch, buffers, `ModuleList`, init, hooks | how many hidden units? |
| 07 | Birds vs airplanes | ch 7 | custom `Dataset`, `collate_fn`, `transforms.v2`, confusion matrix, imbalance | MLP under a 3-pixel shift |
| 08 | Convolutions | ch 8 | the shared-ResBlock bug, conv via `unfold`, filters, transfer learning | CNN vs MLP under a shift |
| 09 | ★ Training toolkit | – | overfit-one-batch, `fit()` + checkpoint/resume, LR finder, grad norms, AMP, `torch.compile`, TensorBoard, profiling, reproducibility, debugging | CIFAR-10 ≥ 85% |

## Part 2: bigger models and the CT project (GPU, RunPod)

Same format, coming next: attention & tokenisation (ch 9), diffusion (ch 10), the lung-CT project (ch 11–15),
distributed training (ch 16), deployment (ch 17).

## Setup

```bash
# from the repo root (uv)
uv add -r DLWPT_2e/requirements.txt
uv run jupyter lab
```

Data: the book's files come from your local clone of `dlwpt-code-2e` (found automatically if it sits next to
this repo, e.g. `~/Skills/Pytorch/dlwpt-code-2e`; otherwise set `DLWPT_DATA=/path/to/dlwpt-code-2e/data`, or let
the notebooks clone it). MNIST, CIFAR-10, pretrained weights and the CycleGAN checkpoint download automatically.

Flags: `DLWPT_FAST=1` shrinks every run (used by `tools/check.py`); `DLWPT_SKIP_HF=1` skips the Hugging Face demos.

## Editing

Change a lesson in `src/`, then `python tools/build.py`. In the source, a `# TODO-BEGIN … # TODO-END` block's
`# TODO:` comments go to both versions, its code only to `solutions/`.
