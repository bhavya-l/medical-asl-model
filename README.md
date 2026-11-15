# Medical ASL starter data

Our goal is to teach a model to tell which ASL sign appears in a clip. We start
with numbers describing where the signer’s hands, body, and face are in each
frame. The correct sign is called the **label**. During training, the model uses
that answer to improve its guesses.

This ZIP has 60 processed clips from ASL Citizen, three for each of 20 signs.
The two examples prepare the numbers and print their sizes so you can check what
your model will receive. Model training comes after that.

## Run your example

1. Extract the ZIP and open a terminal in the `Medical_ASL_Team_Starter` folder.
   You should see this README, `requirements.txt`, and the `examples` folder.
2. Use Python 3.11 or 3.12. Run the commands below. The first prints your Python
   version. The second installs NumPy, the Python library that reads the saved
   arrays and works with the numbers in them.

   ```text
   python --version
   python -m pip install -r requirements.txt
   ```

3. Run the example for your part of the project.

   | Teammate | Command | What you should see |
   | --- | --- | --- |
   | Helmut | `python examples/temporal_batch.py` | `conv1d_B_C_T` is `[8, 277, 108]` for the first batch. |
   | Bhavya | `python examples/svm_summary.py` | `X_samples_features` is `[60, 2548]` and `y_shape` is `[60]`. |

In Colab, upload and extract the ZIP in your session. Use `%cd` to enter the
extracted folder, then put `!` before your example command in a cell. The
examples can use the NumPy already installed in the runtime.

## Train Bhavya's first SVM

Keep `examples/svm_summary.py` as an input check. The separate training script
uses those same features to fit a scaler and SVM, then saves them together.
From the project folder, using the local Python 3.11 environment:

```text
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python baseline/train_svm.py
```

The script creates these files in `outputs/svm/` (rerunning replaces them):

- `model.joblib`: the fitted scaler and SVM pipeline.
- `training_predictions.csv`: correct and predicted signs for each training clip.
- `training_report.json`: training accuracy, settings, label order, and library versions.

This first run trains on all supplied training clips. Its accuracy is a
**training-only setup check**, not an estimate of performance on unseen clips.
Use Nikola's agreed full-data splits for later evaluation and keep test data
reserved for final evaluation. No validation or test clips are supplied here.

To reuse your saved model with a feature matrix produced by `svm_batch()`:

```python
import joblib

model = joblib.load("outputs/svm/model.joblib")
predicted_label_ids = model.predict(X)
```

## Train TCN

The temporal convolutional network reads the same padded batches as
`examples/temporal_batch.py`. It needs PyTorch in addition to `requirements.txt`:

```text
.venv/bin/python -m pip install -r requirements-temporal.txt
.venv/bin/python examples/train_temporal.py --mode overfit
.venv/bin/python examples/train_temporal.py --mode holdout --landmarks hands
```

`--mode overfit` trains and scores on all 60 clips, so a working pipeline should
reach about 100%. `--mode holdout` keeps one clip per sign aside. Neither number
measures real performance; both are setup checks until Nikola's splits exist.
`--landmarks` takes `hands`, `hands_body`, or `hands_body_face`, matching the
evaluator's `--feature-set` names. For a given `--seed`, the held-out clips are
the same across feature sets.

Each run saves a checkpoint to `outputs/tcn/checkpoints/` with its settings,
label order, and the clip IDs it trained on. To export predictions for the
shared evaluator:

```text
.venv/bin/python examples/predict_temporal.py outputs/tcn/checkpoints/tcn_holdout_hands_s0.pt --only all
```

This writes `outputs/tcn/predictions/<checkpoint>_all.csv` with `sample_id`,
`true_label_id`, `predicted_label_id`, and the 20 class scores, plus a
`.settings.json` file to pass to `evaluations/evaluate.py --settings`.

## Shared evaluation

The `evaluations/` folder scores prediction CSVs from either the SVM or TCN,
producing accuracy, macro-F1, confusion matrices, and error tables. It can also
combine compatible runs into comparison tables for Nikola. Training checks are
explicitly labeled; unseen-data evaluation requires the team's agreed splits.
See [the evaluation guide](evaluations/README.md) for commands and the shared
prediction format.

## Follow one clip through the files

Take the first NOSEBLEED clip in the sample. It has label ID **13** and **38
sampled frames**. Here’s what happens when an example asks for that clip.

1. **`loader.py` looks up the clip.** The `StarterDataset` class reads
   `dataset/index.json`. Think of the index as a table of contents. Each entry
   gives the location of a clip’s `.npz` file, its correct label, and details
   such as its frame count and signer ID. The signer ID identifies the person
   so clips from the same person can be grouped. It stays separate from the
   numbers the model sees.
2. **`common.py` helps with the file work.** The loader calls it to read the
   index and calculate the clip file’s fingerprint, called a checksum. A
   matching checksum tells us we have the same file that was recorded in the
   index.
3. **`config.py` gives the loader the rules to check.** This Python file says
   which sign each label ID means and the order in which landmarks are stored.
   For example, it says that 13 means NOSEBLEED and that points 0 through 20
   are for the signer’s left hand.
4. **`loader.py` opens the `.npz` file and checks its contents.** An NPZ is a
   file that holds several NumPy arrays. An array is an organized block of
   numbers or true/false values. For this clip, the position array called
   `x` has shape `(38, 91, 2)`. Read that as 38 frames, 91 points per frame,
   and 2 numbers per point. The two numbers are its horizontal and vertical
   positions. The loader returns the arrays as `inputs`, the answer as
   `label`, and the clip details separately as `metadata`.

## Why there’s also a `config/` folder

`asl_starter/config.py` is the version the example code uses. The two files
in `config/` describe the same format in JSON, a text format you can open in
an editor or read from your own code.

| File | When you’d use it |
| --- | --- |
| `config/labels.json` | Look up which sign an ID means. If a model returns one score per sign, put the scores in ID order from 0 to 19. The NOSEBLEED score goes in column index 13, which is the 14th column. |
| `config/schema_v1.json` | Look up what’s inside a clip, including the exact landmark order, array names, dimensions, and types. “Schema” means the agreed layout of the data. The layout here is version 1.0.0. |

## What the points and masks mean

The clips were made by running a landmark detector on the original videos. A
**landmark** is a point such as a wrist, a fingertip, or a point on the face.
The 91 points are stored in this order.

| Point numbers, starting at 0 | What they represent |
| --- | --- |
| 0–20 | Left hand |
| 21–41 | Right hand |
| 42–50 | Body |
| 51–90 | Face |

Positions are measured from the midpoint between the signer’s shoulders and
scaled by the distance between them. This puts the clips in the same units.
Positive horizontal values point right in the image. Positive vertical values
point down.

Sometimes a hand is hidden or the detector can’t find a point. We store zeros
for that missing point and mark it false in the **mask**, which is a table of
yes/no flags. A real point can also have a zero coordinate, so use the mask
to tell a real measurement from a placeholder.

- `landmark_mask` tells you which individual points are usable in each frame.
- `group_mask` tells you whether each group has at least one usable point.
  Its four entries follow the same left hand, right hand, body, face order.
- `time_s` gives the time of each sampled frame in seconds.

## What Helmut’s temporal example does

A temporal model looks at the points **in frame order**. That lets it learn,
for example, whether a hand moved up first or down first. The example puts
eight clips into one **batch**, meaning a group of clips the model can handle
together.

The clips have different lengths. In the example, the longest clip has
108 frames. Shorter clips get blank frames added at the end so every clip
takes up 108 slots in the batch. The loader also returns the original lengths,
a `frame_mask` for decoded frames, and a `usable_frame_mask` for decoded
frames with at least one usable point. The added slots have false masks.

The output shape `(8, 277, 108)` means eight clips, 277 values for each time
slot, and 108 time slots. The 277 values are 182 position numbers (91 points
times two), 91 landmark flags, and four group flags. This order is suitable
for a one-dimensional convolution, or Conv1D, which looks along the time
axis. The correct labels are returned separately as `targets`.

## What Bhavya’s SVM example does

An SVM, or support vector machine, is a kind of model that learns to separate
signs using a table of numbers. It needs the same number of columns for
each clip. The example divides each clip’s elapsed time into four equal
parts and summarizes the points in each part.

For each point in each part, it records seven values. These are the average
horizontal and vertical positions, how much each position varies, the
average horizontal and vertical movement per second, and the fraction of
frames where that point was usable. It computes movement only between
consecutive frames with usable coordinates in the same part.

Four parts times 91 points times seven values gives **2,548 features** per
clip. A **feature** is one number the model can use. `X` is the resulting
table with 60 rows and 2,548 columns. `y` is the matching list of 60 correct
label IDs. If a row came from our NOSEBLEED clip, the entry in `y` for that
row is 13.

After you run your example, confirm that the printed dimensions match what
your model expects. The file map shows where each piece of the package lives.
[See the file map](FILE_MAP.md)
