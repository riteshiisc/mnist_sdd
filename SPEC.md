# SPEC.md — MNIST Dense Network: Spec-Driven Development

> **Status legend**: `[DRAFT]` → under discussion | `[DONE]` → approved, implementation may begin | `[DONE]` → implemented and accepted

---

## §1 Problem Statement `[DONE]`

Classify grayscale 28×28 pixel images of handwritten digits into one of 10 classes (0–9) using a fully-connected (dense) neural network trained on the MNIST dataset.

**Success metric**: ≥ 98% accuracy on the MNIST test set.

---

## §2 Data Loading Pipeline `[DONE]`

### Purpose
Download, preprocess, and serve MNIST data as PyTorch `DataLoader` objects for training, validation, and test splits.

### Inputs
- Config keys: `data.*` (see §7)

### Outputs
- `train_loader`: `DataLoader` over the training split
- `val_loader`: `DataLoader` over the validation split (held out from training set)
- `test_loader`: `DataLoader` over the official MNIST test set

### Behaviour
- [ ] Download dataset to `data.root` directory if not already present
- [ ] Split training set into train / validation using `data.val_split` fraction
- [ ] Apply normalization: mean and std defined in config (`data.mean`, `data.std`)
- [ ] ~~Optional augmentation~~ — **Decision (§8.1)**: augmentation skipped; MNIST images are already clean
- [ ] Flatten images to 1-D vectors before feeding to the dense network
- [ ] Batch size set by `data.batch_size`; shuffle training data each epoch

### Acceptance Criteria
- [ ] `train_loader` + `val_loader` batches together cover exactly the training split with no overlap
- [ ] `test_loader` covers the full official test split (10 000 samples)
- [ ] Each batch tensor has shape `(batch_size, 784)` and dtype `float32`
- [ ] Label tensor has shape `(batch_size,)` and dtype `int64`
- [ ] Reproducible splits when `seed` is fixed in config

---

## §3 Model Architecture `[DONE]`

### Purpose
Define the dense neural network as a `torch.nn.Module`.

### Inputs
- Config keys: `model.*` (see §7)

### Outputs
- A `nn.Module` that maps `(batch_size, 784)` → `(batch_size, 10)` logits

### Behaviour
- [ ] Number of hidden layers and their widths controlled by `model.hidden_dims` (list of ints)
- [ ] Activation function controlled by `model.activation` (e.g. `relu`, `tanh`, `leaky_relu`)
- [ ] Optional batch normalisation after each linear layer, controlled by `model.batch_norm`
- [ ] Dropout rate controlled by `model.dropout` (0.0 disables)
- [ ] Weight initialisation strategy controlled by `model.init` (e.g. `xavier`, `kaiming`, `default`)
- [ ] Output layer: linear (no activation); softmax applied externally by loss function

### Acceptance Criteria
- [ ] Forward pass on a batch of shape `(32, 784)` produces output shape `(32, 10)`
- [ ] Parameter count printed at model creation
- [ ] Model is fully serialisable with `torch.save` / `torch.load`

---

## §4 Training & Validation Pipeline `[DONE]`

### Purpose
Train the model over multiple epochs, track metrics, save checkpoints, and report validation performance.

### Inputs
- Config keys: `training.*` (see §7)
- `train_loader`, `val_loader` from §2
- Model from §3

### Outputs
- Trained model weights saved to `checkpoints/` directory
- Per-epoch metrics (loss, accuracy) written to `results/metrics.csv`

### Behaviour
- [ ] Optimizer selected by `training.optimizer` (`adam`, `sgd`, `adamw`)
- [ ] Learning rate set by `training.lr`; scheduler selected by `training.scheduler` (`cosine`, `step`, `none`)
- [ ] **Decision (§8.2)**: `step` scheduler uses `training.step_size` (default 5) and `training.step_gamma` (default 0.5), both configurable
- [ ] Loss function: cross-entropy
- [ ] Train for `training.epochs` epochs
- [ ] Evaluate on `val_loader` after every epoch
- [ ] Save checkpoint when validation accuracy improves (`checkpoints/best.pt`)
- [ ] Save latest checkpoint every epoch (`checkpoints/last.pt`)
- [ ] Early stopping controlled by `training.early_stop_patience` (0 disables)
- [ ] Log to stdout: epoch, train loss, val loss, val accuracy
- [ ] Resume from `checkpoints/last.pt` when `training.resume: true`

### Acceptance Criteria
- [ ] Training loop runs to completion without error on CPU and CUDA
- [ ] `best.pt` corresponds to epoch with highest validation accuracy
- [ ] `metrics.csv` contains one row per epoch with columns: `epoch,train_loss,val_loss,val_acc`
- [ ] Resuming from `last.pt` continues from correct epoch with model and optimizer state restored

---

## §5 Inference Pipeline `[DONE]`

### Purpose
Load a trained checkpoint and produce predictions for new inputs.

### Inputs
- Config keys: `inference.*` (see §7)
- A path to an image file **or** a pre-processed tensor

### Outputs
- Single image: `(int label, tensor shape (10,))` — label and class probabilities
- Batch: `(tensor shape (N,), tensor shape (N, 10))` — labels and probabilities

### Behaviour
- [ ] Load model weights from path specified in `inference.checkpoint`
- [ ] Accept a single PNG/JPG image path or a flat `(784,)` / batched `(N, 784)` tensor
- [ ] Apply same normalisation as training (from `data.mean`, `data.std`) when loading from path
- [ ] Run in `torch.no_grad()` context
- [ ] Return top-1 prediction(s) and full probability distribution

### Acceptance Criteria
- [ ] Produces correct predictions on at least 5 manually verified test images
- [ ] Runs on both CPU and CUDA without code changes
- [ ] Batch inference (multiple images) works with the same `predict` function signature

---

## §6 Hyperparameter Tuning Pipeline `[DONE]`

### Purpose
Systematically search hyperparameter space and report the best configuration.

### Inputs
- Config keys: `tuning.*` (see §7)
- `train_loader`, `val_loader` from §2

### Outputs
- Best hyperparameter dict printed to stdout and saved to `results/best_hparams.yaml`
- Per-trial results saved to `results/tuning_log.csv`

### Behaviour
- [ ] Search strategy controlled by `tuning.strategy` (`optuna`, `grid`, `random`)
- [ ] Number of trials controlled by `tuning.n_trials`
- [ ] Search space defined under `tuning.search_space` (per-param min/max or list of choices)
- [ ] Each trial trains for `tuning.epochs_per_trial` epochs
- [ ] Objective metric: validation accuracy (maximise)
- [ ] **Decision (§8.3)**: Optuna storage is `null` (in-memory) by default; set `tuning.storage` to a SQLite URL for persistent/resumable runs
- [ ] **Decision (§8.4)**: Tuning pipeline calls a shared `train_for_tuning` helper in `train.py` to avoid duplicating the loop
- [ ] **Decision (§8.5)**: Single-GPU only; no DataParallel support

### Acceptance Criteria
- [ ] Each trial is independent (no state leakage between trials)
- [ ] Best config reproduces within ±0.2% val accuracy when re-trained from scratch
- [ ] `best_hparams.yaml` is valid config that can be merged into `config.yaml`

---

## §7 Config Schema `[DONE]`

```yaml
seed: 42

data:
  root: "./data"
  val_split: 0.1          # fraction of training set held out for validation
  batch_size: 64
  mean: 0.1307
  std: 0.3081

model:
  hidden_dims: [512, 256, 128]
  activation: relu         # relu | tanh | leaky_relu
  batch_norm: true
  dropout: 0.2
  init: kaiming            # xavier | kaiming | default

training:
  epochs: 20
  optimizer: adam          # adam | sgd | adamw
  lr: 1.0e-3
  scheduler: cosine        # cosine | step | none
  step_size: 5             # only used when scheduler: step
  step_gamma: 0.5          # only used when scheduler: step
  early_stop_patience: 5   # 0 to disable
  device: auto             # auto | cpu | cuda
  resume: false

inference:
  checkpoint: "./checkpoints/best.pt"
  device: auto

tuning:
  strategy: optuna         # optuna | grid | random
  n_trials: 50
  epochs_per_trial: 5
  storage: null            # null = in-memory; "sqlite:///optuna.db" for persistent
  search_space:
    lr:
      type: float
      low: 1.0e-4
      high: 1.0e-1
      log: true
    hidden_dims:
      type: categorical
      choices:
        - [512, 256]
        - [512, 256, 128]
        - [1024, 512, 256]
    dropout:
      type: float
      low: 0.0
      high: 0.5
    optimizer:
      type: categorical
      choices: [adam, adamw, sgd]
```

---

## §8 Resolved Decisions

1. **§2 Augmentation**: Skipped. MNIST images are clean 28×28 greyscale scans; augmentation adds complexity without benefit.
2. **§4 Step scheduler**: `step_size` and `step_gamma` are both top-level keys under `training`, defaulting to 5 and 0.5.
3. **§6 Optuna storage**: `null` (in-memory) by default. Set `tuning.storage` to e.g. `"sqlite:///optuna.db"` for resumable runs.
4. **§6 Tuning loop reuse**: Tuning calls `train_for_tuning(cfg, n_epochs)` defined in `train.py` to avoid duplication.
5. **General GPU**: Single-GPU only. DataParallel not needed for MNIST scale.
