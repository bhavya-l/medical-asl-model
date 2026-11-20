# Medical ASL model

## Project idea

Can a model recognize a health-related American Sign Language (ASL) sign from someone it has never seen during training? We focus on 50 isolated signs for symptoms, body parts, care, and requests, including PAIN, THIRSTY, and HELP. Even in a usable video, the landmark detector can miss a hand or the face. We want to find out how much recognition depends on those landmarks.

Both models start from the same landmarks. Our support vector machine (SVM) baseline uses a nonlinear kernel and summarizes position, movement, and landmark availability across four parts of each clip. The temporal convolutional network (TCN) uses the frame sequence. Its three convolutional blocks look across increasingly long spans of movement. The TCN receives masks that mark which landmarks are available and skips padded frames when it summarizes clips of different lengths. With all landmark groups enabled, it has about 391,000 trainable parameters and runs on a CPU.

## Dataset

Our [dataset](dataset/) contains **1,537 ASL Citizen clips across [50 signs](config/labels.json)**. We kept the official splits, with 739 training, 190 validation, and 608 test clips. Each signer appears in just one split.

We use MediaPipe to turn the videos into sequences of 91 hand, body, and face landmarks. We center the coordinates between the shoulders and measure distances in shoulder widths so clips use a common scale. The [landmark format](config/schema.json) stores a `(T, 91, 2)` coordinate array, validity masks, and frame times. Here, `T` is the number of sampled frames. At least one usable landmark was available for the left hand in 23.4% of sampled frames and for the right hand in 33.6%.

## Setup

Use Python 3.11 from the repository root. In Windows PowerShell:

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

On macOS/Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`.

## Regenerate the 50-sign dataset

After setup, you can train on the bundled dataset. To rebuild it, use the commands below to read the official splits, download the selected [Microsoft ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/) videos, and extract landmarks.

~~~text
python run.py prepare
python run.py fetch
python run.py extract --workers 4
~~~

The manifest goes to `outputs/manifest.csv` and the videos go to `cache/videos/`. The extractor uses MediaPipe Holistic in video mode and samples up to 15 frames per second. Missing landmarks have zero coordinates and a mask value of `false`.

The rebuilt dataset goes to `outputs/landmarks/`. Pass `--data outputs/landmarks` to train on it, or use `python run.py extract --output PATH` to write it to another empty directory.

If the official split CSVs and videos are already in the cache, run `python run.py prepare --metadata-dir cache/asl-citizen/metadata` followed by `python run.py extract --workers 4`.

## Train and evaluate

We train on `train`, use `val` to check model settings, and score `test` after the settings are fixed. We score the SVM and both TCN settings on the same test clips with the original landmarks, then hide the left hand, right hand, or face one group at a time. We report accuracy and macro-F1, which gives each sign equal weight. Per-sign scores and confusion matrices show which signs the models mix up.

### Official test results

The comparison used 608 held-out clips. TCN scores are means across three matched seeds. The last column shows the effect of adding group dropout in percentage points.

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

Group dropout improved both metrics under all three masks for every seed. When both models were tested without deliberately hiding landmarks, group dropout reduced both scores.

The [run report](runs/RESULTS.md) links to the logs, validation scores, and reproduction commands. See the [test performance plot](runs/plots/test-performance.png), [masking drops plot](runs/plots/test-robustness.png), and [per-seed test scores](runs/evaluation/test/per-seed.csv).

All seven trained models are bundled in [runs/models/](runs/models/). This command uses a saved TCN to predict the validation split.

~~~text
python tcn/predict_temporal.py runs/models/tcn-group-dropout-s0.pt --split val --out outputs/tcn/bundled_val_predictions.csv
~~~

To train new models, use the commands below with the bundled dataset.

~~~text
python baseline/train_svm.py
python tcn/train_temporal.py --save outputs/tcn/model.pt
python tcn/predict_temporal.py outputs/tcn/model.pt --split val --out outputs/tcn/val_predictions.csv
python evaluations/evaluate.py --predictions outputs/tcn/val_predictions.csv --split val --run-id tcn_val --model tcn --feature-set hands_body_face --training-condition plain --evaluation-condition clean --settings outputs/tcn/val_predictions.settings.json --output outputs/evaluations/tcn_val
~~~

See the [evaluation guide](evaluations/README.md) for held-out SVM predictions, scoring, and model comparisons. The project uses the ignored `cache/` and `outputs/` directories for source videos, regenerated datasets, and the quick-start outputs above.

### Compare TCN training with and without group dropout

These commands use the same regular layer dropout. The second run also has a 20% chance to hide one available hand or the face for a whole training clip. Masking is skipped if it would leave the model with no usable landmark groups. Use `--group-dropout-groups` to choose which groups can be hidden, including `body` for the body landmarks.

~~~text
python tcn/train_temporal.py --dropout 0.2 --group-dropout 0 --epochs 150 --seed 0 --save outputs/tcn/baseline-s0.pt
python tcn/train_temporal.py --dropout 0.2 --group-dropout 0.2 --epochs 150 --seed 0 --save outputs/tcn/group-dropout-s0.pt
~~~

Repeat both commands with seeds `1` and `2`, using separate checkpoint paths. The comparison used the same feature preset and training settings for both versions, with the group-dropout probability fixed at `0.2` for the second. Score validation before testing the final checkpoints. Use the same official test clips and masking conditions for both versions. See the [evaluation guide](evaluations/README.md) and the commands in the [run report](runs/RESULTS.md).
