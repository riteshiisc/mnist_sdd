# Results

## Configuration

| Parameter | Value |
|---|---|
| Architecture | DenseNet [784 → 512 → 256 → 128 → 10] |
| Parameters | 569,226 |
| Activation | ReLU |
| Batch norm | Yes |
| Dropout | 0.2 |
| Weight init | Kaiming |
| Optimizer | Adam |
| Learning rate | 1e-3 (cosine annealed to 0) |
| Epochs | 20 |
| Batch size | 64 |
| Val split | 10% of train set (6,000 samples) |

---

## Training & Validation (per epoch)

| Epoch | Train Loss | Val Loss | Val Acc |
|------:|----------:|--------:|-------:|
|  1 | 0.2871 | 0.1193 | 95.98% |
|  2 | 0.1375 | 0.0830 | 97.32% |
|  3 | 0.1039 | 0.0795 | 97.57% |
|  4 | 0.0872 | 0.0716 | 97.73% |
|  5 | 0.0709 | 0.0740 | 97.78% |
|  6 | 0.0642 | 0.0680 | 97.85% |
|  7 | 0.0554 | 0.0641 | 97.95% |
|  8 | 0.0428 | 0.0655 | 98.20% |
|  9 | 0.0406 | 0.0660 | 97.95% |
| 10 | 0.0333 | 0.0679 | 98.05% |
| 11 | 0.0295 | 0.0610 | 98.12% |
| 12 | 0.0243 | 0.0642 | 98.07% |
| 13 | 0.0221 | 0.0565 | 98.32% |
| 14 | 0.0189 | 0.0554 | 98.27% |
| 15 | 0.0154 | 0.0578 | 98.20% |
| 16 | 0.0126 | 0.0544 | 98.43% |
| 17 | 0.0107 | 0.0544 | 98.42% |
| **18** | **0.0110** | **0.0511** | **98.58%** |
| 19 | 0.0099 | 0.0512 | 98.53% |
| 20 | 0.0091 | 0.0511 | 98.58% |

Best checkpoint saved at **epoch 18** (val acc 98.58%, tied with epoch 20; first occurrence wins).

---

## Test Set Evaluation

Evaluated on the official MNIST test set (10,000 samples) using the best checkpoint (`checkpoints/best.pt`).

| Metric | Value |
|---|---|
| Test loss | 0.0482 |
| Test accuracy | **98.66%** (9,866 / 10,000) |
| SPEC target | ≥ 98.00% ✓ |

### Per-class breakdown

| Digit | Correct | Total | Accuracy |
|------:|-------:|------:|--------:|
| 0 |  971 |  980 | 99.08% |
| 1 | 1129 | 1135 | 99.47% |
| 2 | 1019 | 1032 | 98.74% |
| 3 |  995 | 1010 | 98.51% |
| 4 |  968 |  982 | 98.57% |
| 5 |  875 |  892 | 98.09% |
| 6 |  944 |  958 | 98.54% |
| 7 | 1015 | 1028 | 98.74% |
| 8 |  966 |  974 | 99.18% |
| 9 |  984 | 1009 | 97.52% |

Digit **9** is the hardest class (97.52%); digits **1** and **8** are the easiest (99.47% and 99.18%).
