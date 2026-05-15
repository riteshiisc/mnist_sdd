# CLAUDE.md — MNIST SDD Project

## Project Overview

Dense neural network for MNIST handwritten digit recognition (10 classes: 0–9), built using a **Spec-Driven Development (SDD)** workflow. All feature work begins by updating `SPEC.md`; implementation follows the spec, not the other way around.

## Tech Stack

- **Language**: Python 3.10+
- **Framework**: PyTorch
- **Config**: YAML via `config.yaml` (all pipelines controlled from here)
- **Data**: `torchvision.datasets.MNIST`
- **Hyperparameter tuning**: Optuna (or manual grid/random search — decided in spec)

## Directory Layout (planned)

```
mnist_sdd/
├── CLAUDE.md
├── SPEC.md
├── config.yaml            # single source of truth for all settings
├── src/
│   ├── data.py            # data loading pipeline
│   ├── model.py           # network architecture
│   ├── train.py           # training + validation pipeline
│   ├── infer.py           # inference pipeline
│   └── tune.py            # hyperparameter tuning pipeline
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_train.py
│   └── test_infer.py
├── checkpoints/           # saved model weights (git-ignored)
├── results/               # metrics, plots, tuning logs (git-ignored)
└── requirements.txt
```

## Spec-Driven Development Rules

1. Every pipeline has a corresponding section in `SPEC.md` with: purpose, inputs/outputs, acceptance criteria, and config knobs.
2. No code is written for a pipeline until its spec section is marked `[READY]`.
3. When a spec changes after code exists, update the spec first, then update the code.
4. Acceptance criteria in `SPEC.md` are the ground truth for what "done" means — not passing tests alone.

## Config Contract

All pipelines read from `config.yaml`. No pipeline has hard-coded hyperparameters. The config schema is defined in `SPEC.md §6`.

## Coding Conventions

- One public function / class per module where possible; keep modules focused.
- No comments explaining *what* the code does — only *why* when non-obvious.
- Tests live in `tests/` and mirror the `src/` structure.
- Type hints on all public function signatures.
- `torch.manual_seed` set from config for reproducibility.
