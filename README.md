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

We train on `train`, use `val` to choose model settings, and reserve `test` for the final evaluation. We score both models on the same test clips with the original landmarks, then hide the left hand, right hand, or face one group at a time to measure the effect of missing inputs. We report accuracy and macro-F1, which gives each sign equal weight. Per-sign scores and confusion matrices show which signs the models mix up.

With the original landmarks, test macro-F1 was 29.4% for the SVM and averaged 73.1% for the TCN across three seeds. Hiding the face produced the largest drop for both models, to 0.1% and 7.7% respectively. That drop gives us a reason to test whether hiding landmark groups during training can make the model more robust.

The commands below use the bundled dataset by default.

~~~text
python baseline/train_svm.py
python tcn/train_temporal.py --save outputs/tcn/model.pt
python tcn/predict_temporal.py outputs/tcn/model.pt --split val --out outputs/tcn/val_predictions.csv
python evaluations/evaluate.py --predictions outputs/tcn/val_predictions.csv --split val --run-id tcn_val --model tcn --feature-set hands_body_face --training-condition plain --evaluation-condition clean --settings outputs/tcn/val_predictions.settings.json --output outputs/evaluations/tcn_val
~~~

See the [evaluation guide](evaluations/README.md) for held-out SVM predictions, scoring, and model comparisons. Source videos, regenerated exports, and model outputs are kept in the ignored `cache/` and `outputs/` directories.

For the three-seed TCN comparison, train three times with `--landmarks hands_body_face --epochs 150`, using `--seed 0`, `--seed 1`, and `--seed 2`. Use a separate checkpoint file and evaluation directory for each run.
