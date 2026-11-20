# 50-sign model comparison

The SVM and six TCNs were trained from scratch on the same 739 training clips. The SVM used an RBF kernel with C=1 and a training-fitted scaler. The TCNs used the hands/body/face features, layer dropout of 0.2, three residual blocks, width 128, kernel size 5, and 150 epochs. The baseline and group-dropout TCNs used the same seeds (0, 1, 2), batch size of 8, and AdamW with a learning rate of 0.001.

Group dropout was fixed at 0.2 before training. It applied only to the left hand, right hand, or face. Each final checkpoint was scored first on validation, then on the official test split. Each masking condition removed one whole group after shoulder normalization, using the same clips for every model.

[Run settings](settings.json) · [Training and evaluation logs](logs/) · [SVM training scores](models/svm/training_report.json)

The `evaluation/val/` and `evaluation/test/` folders hold the predictions and scores for each model and masking condition. The `plots/` folder has the comparison figures in PNG and PDF.

## Official test (608 clips)

| Input | Metric | SVM | TCN baseline | TCN + group dropout | TCN change (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Original landmarks | Accuracy | 29.44% | 74.84% | 73.14% | -1.70 |
| Original landmarks | Macro-F1 | 29.38% | 74.44% | 73.01% | -1.42 |
| Left hand hidden | Accuracy | 14.47% | 32.57% | 58.66% | +26.10 |
| Left hand hidden | Macro-F1 | 11.30% | 30.29% | 60.93% | +30.64 |
| Right hand hidden | Accuracy | 12.17% | 17.16% | 44.41% | +27.25 |
| Right hand hidden | Macro-F1 | 10.30% | 16.19% | 43.39% | +27.20 |
| Face hidden | Accuracy | 2.80% | 12.12% | 73.52% | +61.40 |
| Face hidden | Macro-F1 | 0.11% | 6.65% | 73.28% | +66.63 |

TCN scores are the mean across three seeds. The TCN change is the group-dropout score minus the baseline score, in percentage points.

[Performance plot](plots/test-performance.png) · [Comparison table](evaluation/test/comparison/comparison.csv) · [Per-sign scores](evaluation/test/comparison/per_sign_comparison.csv) · [Per-seed scores and masking drops](evaluation/test/per-seed.csv) · [Matched seed changes](evaluation/test/paired-tcn.csv)

## Validation (190 clips)

| Input | Metric | SVM | TCN baseline | TCN + group dropout | TCN change (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| Original landmarks | Accuracy | 32.11% | 80.35% | 78.42% | -1.93 |
| Original landmarks | Macro-F1 | 29.78% | 79.94% | 77.76% | -2.17 |
| Left hand hidden | Accuracy | 12.11% | 38.60% | 63.16% | +24.56 |
| Left hand hidden | Macro-F1 | 8.51% | 34.68% | 64.61% | +29.93 |
| Right hand hidden | Accuracy | 13.68% | 15.96% | 47.19% | +31.23 |
| Right hand hidden | Macro-F1 | 11.04% | 13.23% | 44.18% | +30.96 |
| Face hidden | Accuracy | 2.11% | 11.05% | 81.40% | +70.35 |
| Face hidden | Macro-F1 | 0.08% | 5.62% | 81.51% | +75.90 |

TCN scores are the mean across three seeds. The TCN change is the group-dropout score minus the baseline score, in percentage points.

[Performance plot](plots/validation-performance.png) · [Comparison table](evaluation/val/comparison/comparison.csv) · [Per-sign scores](evaluation/val/comparison/per_sign_comparison.csv) · [Per-seed scores and masking drops](evaluation/val/per-seed.csv) · [Matched seed changes](evaluation/val/paired-tcn.csv)

[Official test masking drops plot](plots/test-robustness.png)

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
| val | 0.28 |
| test | 0.73 |

## Reproduce

Move the completed `runs/` directory outside the repository and copy `reproduce.py`, `score.py`, and `report.py` from it into a new `runs/` directory. From the repository root, run these commands in the project environment. Training saves checkpoints under `runs/models/`.

```text
python -B runs/reproduce.py train
python -B runs/reproduce.py val
python -B runs/reproduce.py test
python -B runs/reproduce.py report
```

[reproduce.py](reproduce.py) runs the existing trainers, [score.py](score.py) scores the saved models, and [report.py](report.py) builds the tables and plots.
