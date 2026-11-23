# 50-sign model comparison

The SVM and 12 TCNs were trained from scratch on the same 739 training clips. The SVM used an RBF kernel with C=1 and a training-fitted scaler. The TCNs used the hands/body/face features, layer dropout of 0.2, three residual blocks, width 128, kernel size 5, and 150 epochs. All four TCN versions used the same seeds (0, 1, 2), batch size of 8, and AdamW with a learning rate of 0.001.

The four TCN versions differ only in training augmentation. Group dropout was fixed at 0.2 before training and applied only to the left hand, right hand, or face. Speed augmentation was also fixed before training: each epoch, 50% of training clips played at a log-uniform random speed between 0.75x and 1.33x, resampled at the original frame interval. The combined version used both. Each final checkpoint was scored first on validation, then on the official test split.

Each masking condition removed one whole group after shoulder normalization. Each speed condition replayed every clip at 0.75x or 1.33x speed, interpolating coordinates only between usable points. Every model saw the same changed clips.

[Run settings](settings.json) · [Training and evaluation logs](logs/) · [SVM training scores](models/svm/training_report.json)

The `evaluation/val/` and `evaluation/test/` folders hold the predictions and scores for each model and input condition. The `plots/` folder has the comparison figures in PNG and PDF.

## Official test (608 clips)

| Input | Metric | SVM | TCN baseline | TCN + group dropout | TCN + speed | TCN + both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original landmarks | Accuracy | 29.44% | 74.84% | 73.14% | 73.14% | 72.75% |
| Original landmarks | Macro-F1 | 29.38% | 74.44% | 73.01% | 72.63% | 72.49% |
| Left hand hidden | Accuracy | 14.47% | 32.57% | 58.66% | 34.43% | 56.91% |
| Left hand hidden | Macro-F1 | 11.30% | 30.29% | 60.93% | 33.22% | 58.81% |
| Right hand hidden | Accuracy | 12.17% | 17.16% | 44.41% | 17.11% | 43.37% |
| Right hand hidden | Macro-F1 | 10.30% | 16.19% | 43.39% | 17.81% | 41.60% |
| Face hidden | Accuracy | 2.80% | 12.12% | 73.52% | 11.40% | 74.18% |
| Face hidden | Macro-F1 | 0.11% | 6.65% | 73.28% | 6.54% | 73.57% |
| Played at 0.75x speed | Accuracy | 28.29% | 73.79% | 71.98% | 72.26% | 72.92% |
| Played at 0.75x speed | Macro-F1 | 27.80% | 73.22% | 71.63% | 71.58% | 72.39% |
| Played at 1.33x speed | Accuracy | 28.62% | 73.08% | 71.38% | 70.34% | 70.72% |
| Played at 1.33x speed | Macro-F1 | 28.76% | 72.95% | 71.55% | 69.78% | 70.22% |

TCN scores are the mean across three seeds.

### Change from the TCN baseline (pp)

| Input | Metric | TCN + group dropout | TCN + speed | TCN + both |
| --- | --- | ---: | ---: | ---: |
| Original landmarks | Accuracy | -1.70 (0/3) | -1.70 (0/3) | -2.08 (1/3) |
| Original landmarks | Macro-F1 | -1.42 (0/3) | -1.81 (0/3) | -1.95 (1/3) |
| Left hand hidden | Accuracy | +26.10 (3/3) | +1.86 (3/3) | +24.34 (3/3) |
| Left hand hidden | Macro-F1 | +30.64 (3/3) | +2.93 (3/3) | +28.52 (3/3) |
| Right hand hidden | Accuracy | +27.25 (3/3) | -0.05 (1/3) | +26.21 (3/3) |
| Right hand hidden | Macro-F1 | +27.20 (3/3) | +1.62 (3/3) | +25.40 (3/3) |
| Face hidden | Accuracy | +61.40 (3/3) | -0.71 (1/3) | +62.06 (3/3) |
| Face hidden | Macro-F1 | +66.63 (3/3) | -0.11 (2/3) | +66.92 (3/3) |
| Played at 0.75x speed | Accuracy | -1.81 (0/3) | -1.54 (1/3) | -0.88 (1/3) |
| Played at 0.75x speed | Macro-F1 | -1.59 (0/3) | -1.65 (1/3) | -0.83 (1/3) |
| Played at 1.33x speed | Accuracy | -1.70 (0/3) | -2.74 (1/3) | -2.36 (0/3) |
| Played at 1.33x speed | Macro-F1 | -1.40 (1/3) | -3.17 (0/3) | -2.73 (0/3) |

Each cell is the augmented TCN minus the baseline TCN with the same seed, averaged over three seeds. The count shows how many of the three seeds improved.

[Performance plot](plots/test-performance.png) · [Comparison table](evaluation/test/comparison/comparison.csv) · [Per-sign scores](evaluation/test/comparison/per_sign_comparison.csv) · [Per-seed scores and masking drops](evaluation/test/per-seed.csv) · [Matched seed changes](evaluation/test/paired-tcn.csv)

## Validation (190 clips)

| Input | Metric | SVM | TCN baseline | TCN + group dropout | TCN + speed | TCN + both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original landmarks | Accuracy | 32.11% | 80.35% | 78.42% | 80.00% | 77.37% |
| Original landmarks | Macro-F1 | 29.78% | 79.94% | 77.76% | 79.26% | 76.55% |
| Left hand hidden | Accuracy | 12.11% | 38.60% | 63.16% | 37.19% | 64.74% |
| Left hand hidden | Macro-F1 | 8.51% | 34.68% | 64.61% | 32.69% | 65.71% |
| Right hand hidden | Accuracy | 13.68% | 15.96% | 47.19% | 15.44% | 45.79% |
| Right hand hidden | Macro-F1 | 11.04% | 13.23% | 44.18% | 14.14% | 42.23% |
| Face hidden | Accuracy | 2.11% | 11.05% | 81.40% | 8.42% | 82.98% |
| Face hidden | Macro-F1 | 0.08% | 5.62% | 81.51% | 3.61% | 82.04% |
| Played at 0.75x speed | Accuracy | 31.05% | 81.23% | 77.37% | 79.30% | 77.54% |
| Played at 0.75x speed | Macro-F1 | 28.44% | 80.75% | 76.82% | 78.40% | 76.19% |
| Played at 1.33x speed | Accuracy | 32.63% | 78.95% | 78.42% | 78.60% | 75.44% |
| Played at 1.33x speed | Macro-F1 | 30.02% | 78.21% | 77.69% | 77.45% | 74.40% |

TCN scores are the mean across three seeds.

### Change from the TCN baseline (pp)

| Input | Metric | TCN + group dropout | TCN + speed | TCN + both |
| --- | --- | ---: | ---: | ---: |
| Original landmarks | Accuracy | -1.93 (1/3) | -0.35 (1/3) | -2.98 (1/3) |
| Original landmarks | Macro-F1 | -2.17 (1/3) | -0.68 (1/3) | -3.39 (1/3) |
| Left hand hidden | Accuracy | +24.56 (3/3) | -1.40 (1/3) | +26.14 (3/3) |
| Left hand hidden | Macro-F1 | +29.93 (3/3) | -1.99 (1/3) | +31.04 (3/3) |
| Right hand hidden | Accuracy | +31.23 (3/3) | -0.53 (0/3) | +29.82 (3/3) |
| Right hand hidden | Macro-F1 | +30.96 (3/3) | +0.91 (1/3) | +29.01 (3/3) |
| Face hidden | Accuracy | +70.35 (3/3) | -2.63 (0/3) | +71.93 (3/3) |
| Face hidden | Macro-F1 | +75.90 (3/3) | -2.01 (1/3) | +76.42 (3/3) |
| Played at 0.75x speed | Accuracy | -3.86 (1/3) | -1.93 (1/3) | -3.68 (1/3) |
| Played at 0.75x speed | Macro-F1 | -3.94 (1/3) | -2.35 (1/3) | -4.57 (1/3) |
| Played at 1.33x speed | Accuracy | -0.53 (1/3) | -0.35 (1/3) | -3.51 (1/3) |
| Played at 1.33x speed | Macro-F1 | -0.52 (1/3) | -0.76 (1/3) | -3.81 (1/3) |

Each cell is the augmented TCN minus the baseline TCN with the same seed, averaged over three seeds. The count shows how many of the three seeds improved.

[Performance plot](plots/validation-performance.png) · [Comparison table](evaluation/val/comparison/comparison.csv) · [Per-sign scores](evaluation/val/comparison/per_sign_comparison.csv) · [Per-seed scores and masking drops](evaluation/val/per-seed.csv) · [Matched seed changes](evaluation/val/paired-tcn.csv)

[Official test masking and speed drops plot](plots/test-robustness.png)

## Wall time

| Run | Minutes |
| --- | ---: |
| train-svm | 0.29 |
| train-tcn-baseline-s0 | 6.65 |
| train-tcn-baseline-s1 | 6.67 |
| train-tcn-baseline-s2 | 6.56 |
| train-tcn-group-dropout-s0 | 7.48 |
| train-tcn-group-dropout-s1 | 7.48 |
| train-tcn-group-dropout-s2 | 7.46 |
| train-tcn-speed-s0 | 3.42 |
| train-tcn-speed-s1 | 3.41 |
| train-tcn-speed-s2 | 3.41 |
| train-tcn-combined-s0 | 3.44 |
| train-tcn-combined-s1 | 3.46 |
| train-tcn-combined-s2 | 3.45 |
| val | 0.37 |
| test | 0.91 |

## Reproduce

From the repository root, run these commands in the project environment. `train` only trains models that are missing from `runs/models/`, so it can add new TCN versions to an existing run. Add `--replace` to `val`, `test`, and `report` to move earlier outputs to `runs/archive/` and score again. To reproduce everything from scratch, start from a `runs/` folder that holds only `reproduce.py`, `score.py`, and `report.py`.

```text
python -B runs/reproduce.py train
python -B runs/reproduce.py val
python -B runs/reproduce.py test
python -B runs/reproduce.py report
```

[reproduce.py](reproduce.py) runs the existing trainers, [score.py](score.py) scores the saved models, and [report.py](report.py) builds the tables and plots.
