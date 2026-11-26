# Shared evaluation

These tools score predictions from either the SVM or TCN. Run commands from the
project root in the Python environment described in the [main README](../README.md).

## Prediction CSV format

Supply a CSV with one row per clip in the split you are evaluating:

```csv
sample_id,true_label_id,predicted_label_id
clip_A,10,10
clip_B,14,9
```

Use the sample IDs from `dataset/index.json` and label IDs 0–49 from
`config/labels.json`. Pass `--index` to score a regenerated export. Extra CSV
columns are allowed. If you include a `split` column, it must match the split
you are scoring. If your settings file includes `label_order`, it must match
the order in `config/labels.json`.
The evaluator matches by sample ID and rejects duplicate, missing, unknown, or
incorrectly labeled samples. It requires the entire selected split for consistent
comparisons. Save separate prediction files for each model, feature set, and
evaluation condition, and pass run settings such as the seed and checkpoint as
JSON via `--settings`.

## Score validation and test predictions

To make SVM predictions, load the saved model and its fitted scaler:

```python
import joblib
from asl_pipeline.common import write_csv
from asl_pipeline.loader import LandmarkDataset, svm_batch

dataset = LandmarkDataset(split="val")
features, targets = svm_batch(dataset[i] for i in range(len(dataset)))
model = joblib.load("outputs/svm/model.joblib")
write_csv("outputs/svm/val_predictions.csv", [
    {"sample_id": row["sample_id"], "true_label_id": int(target), "predicted_label_id": int(predicted)}
    for row, target, predicted in zip(dataset.rows, targets, model.predict(features))
])
```

Then score the predictions against the matching split:

```bash
python evaluations/evaluate.py \
  --predictions outputs/svm/val_predictions.csv \
  --split val --run-id svm_val --model svm --feature-set hands_body_face \
  --training-condition plain --evaluation-condition clean \
  --output outputs/evaluations/svm_val
```

Use a fresh output directory for each run and reserve the official test split for
final evaluation. To score training predictions for diagnosis, pass
`--split train --allow-training-check`. The evaluator labels those scores as training-only.

## Metrics and plotting files

- `summary.json`: accuracy, macro-F1, run metadata, and supplied settings.
- `per_sign.csv`: support (true clip count), predicted count, precision, recall, and F1 for every sign in the selected mapping.
- `confusion_matrix.csv`: counts, with true signs as rows and predicted signs as columns, always in label-ID order.
- `confusion_long.csv`: one row per true and predicted sign pair, with its count and fraction within the true sign. The evaluator saves both confusion-matrix formats together.
- `predictions.csv`: checked predictions with readable sign names and signer IDs.
- `errors.csv`: only incorrect predictions, for inspecting particular clips.
- `common_errors.csv`: mistaken sign pairs ranked by count, with within-sign fractions.

Accuracy is the fraction correct. Macro-F1 is the unweighted mean of per-sign F1
over the complete 50-sign vocabulary. Undefined precision, recall, and F1 are set
to zero. The tables list signs with no true examples and show zeros in their
confusion-matrix rows.

## Compare baseline and robustness runs

To compare runs on the same split:

```bash
python evaluations/compare.py \
  outputs/evaluations/svm_val/summary.json \
  outputs/evaluations/tcn_val/summary.json \
  --output outputs/evaluations/validation_comparison
```

This writes `comparison.csv` (one row per run) and `per_sign_comparison.csv` (one row
per run and sign). Comparisons require the same sample IDs, true labels,
split, label order, and scoring rules. The comparison reads the clip IDs and
true labels directly from each summary's `predictions.csv`. Each run needs a
unique ID. The summaries record the training and evaluation conditions separately.

For the landmark-masking comparison, use the same fitted models and clips.
Mask one group (left hand, right hand, or face) across every frame after
shoulder normalization. Zero that group's coordinates and clear its landmark,
group, and detection masks before building features. Keep the original clip IDs,
frame times, and labels. Report the clean score minus the masked score in
percentage points.

The [comparison report](../runs/RESULTS.md) records the full 50-sign run.
The shared tables cover all seven fitted models under the four input conditions
on [validation](../runs/evaluation/val/comparison/comparison.csv) and
[test](../runs/evaluation/test/comparison/comparison.csv). The
[test masking plot](../runs/plots/test-robustness.png) shows the change from
original inputs for each model. The report links to per-seed and per-sign scores.

## Confidence and rejection

The [confidence report](../runs/confidence/RESULTS.md) compares always predicting,
rejecting with raw confidence, and rejecting with calibrated confidence. The two
cutoffs target the same validation coverage. Coverage means the share of clips
receiving a suggestion. Accuracy among accepted clips counts only those suggestions.

To export confidence decisions from the saved checkpoint used in the report:

```text
python tcn/predict_temporal.py runs/models/tcn-baseline-s0.pt --split test --confidence-settings runs/confidence/settings.json
```

To reproduce the unfamiliar-sign check and fit the settings again, first make
sure the official ASL Citizen split files are cached (`python run.py prepare`).
The unfamiliar clips are downloaded and extracted into the ignored `outputs/`
directory. Run these commands from the repository root.

```text
python evaluations/prepare_unfamiliar.py download
python evaluations/prepare_unfamiliar.py extract
python evaluations/evaluate_confidence.py --output outputs/confidence/reproduction
```

The eight unfamiliar signs are fixed in `prepare_unfamiliar.py`, with one clip
per sign for each official test signer. Only the known-sign validation split is
used to fit the temperature and cutoffs.
