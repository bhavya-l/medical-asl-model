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

The comparison used 608 held-out clips. TCN scores are means across three matched seeds. The four TCN versions differ only in training augmentation: none, group dropout, speed changes, or both.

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

Group dropout improved both metrics under all three masks for every seed, at a cost of about 1.5 points on the original landmarks. Speed augmentation did not help. The baseline TCN already lost only 1 to 2 points when clips played 25% slower or 33% faster, and the speed-trained versions scored slightly lower than the baseline on the original and speed-changed clips. Combining both augmentations performed about the same as group dropout alone. The test speeds sit at the edges of the training speed range, so this comparison favours the speed-trained versions.

The [run report](runs/RESULTS.md) links to the logs, validation scores, and reproduction commands. See the [test performance plot](runs/plots/test-performance.png), [masking and speed drops plot](runs/plots/test-robustness.png), and [per-seed test scores](runs/evaluation/test/per-seed.csv).

All 13 trained models are bundled in [runs/models/](runs/models/). This command uses a saved TCN to predict the validation split.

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

### Speed augmentation and the four TCN training conditions

Signers sign at different speeds. With `--speed-range LOW HIGH`, each training clip has a `--speed-prob` chance (default 0.5) per epoch of playing at a random speed between `LOW` and `HIGH`, drawn log-uniformly. The clip is resampled at its original frame interval, so a faster sign has fewer frames. Coordinates are interpolated only between usable points, so missing landmarks are never invented. The settings were fixed before training at 0.75x to 1.33x.

~~~text
python tcn/train_temporal.py --group-dropout 0 --speed-range 0.75 1.33 --seed 0 --save outputs/tcn/speed-s0.pt
python tcn/train_temporal.py --group-dropout 0.2 --speed-range 0.75 1.33 --seed 0 --save outputs/tcn/combined-s0.pt
~~~

The run pipeline covers all four conditions from the project plan: plain, group dropout, speed, and both. Evaluation adds two speed conditions, with every test clip played at 0.75x and 1.33x speed. `train` only trains models missing from `runs/models/`, and `--replace` moves earlier scores to `runs/archive/` before scoring again.

~~~text
python -B runs/reproduce.py train
python -B runs/reproduce.py --replace val
python -B runs/reproduce.py --replace test
python -B runs/reproduce.py --replace report
~~~

### Confidence and rejection

The demo can suggest a sign for confirmation or ask the user to try again. It uses the TCN checkpoint with the highest validation macro-F1. We fit temperature scaling and choose the cutoff on the 190 validation clips. On the official test split, the calibrated model accepted 419 of 608 clips and got 90.93% of those suggestions right. It also gave a known-sign suggestion for 45 of 88 unfamiliar clips. See the [confidence results](runs/confidence/RESULTS.md) for the full comparison.

The GUI loads the predictor once and passes the normalized landmark arrays (`Example.inputs`) for each clip.

~~~python
from asl_pipeline.confidence import ConfidencePredictor

predictor = ConfidencePredictor()
result = predictor.predict_clip(inputs)
~~~

The result contains `sign`, `confidence` (0 to 1), and `accepted`. Show the sign for confirmation when `accepted` is true. Otherwise, ask the user to try again. The [evaluation guide](evaluations/README.md#confidence-and-rejection) gives the commands to check or reproduce the results.
