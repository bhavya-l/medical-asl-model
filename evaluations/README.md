# Shared evaluation

These tools score predictions from either the SVM or TCN. They do not train a
model or create new data. Run commands from the project root using `.venv/bin/python`.

## Prediction contract

Supply a CSV with one row per clip in an agreed dataset split:

```csv
sample_id,true_label_id,predicted_label_id
clip_A,10,10
clip_B,14,9
```

Those names are illustrative; actual IDs and correct labels must match the dataset
index. Labels are integers 0–19 in `config/labels.json` order. Extra columns are
allowed. If a `split` column is supplied, it must match the requested split.
The evaluator matches by sample ID and rejects duplicate, missing, unknown, or
incorrectly labeled samples. It requires the entire selected split for consistent
comparisons. For masked/speed conditions, retain the original sample IDs and labels.

For Helmut: export final predicted label IDs (the index of the largest class score
in the shared label order), plus sample IDs and true labels. Save separate files for
each trained model, feature set, and evaluation condition. Use the same official
split, and record seed, training settings, checkpoint, and augmentation settings
in a JSON file passed with `--settings`.

## Run the current SVM training check

The supplied data contains only training clips. This command is a pipeline check,
not evidence of accuracy on unseen people or clips:

```bash
.venv/bin/python evaluations/evaluate.py \
  --predictions outputs/svm/training_predictions.csv \
  --split train --allow-training-check \
  --run-id svm_starter_train --model svm \
  --feature-set hands_body_face \
  --training-condition plain --evaluation-condition clean \
  --settings outputs/svm/training_report.json \
  --output outputs/evaluations/svm_starter_train
```

Use a new output directory for each run; existing nonempty directories are protected
against overwrite. Training scores require explicit opt-in and are labeled in every
summary and comparison table.

## Evaluate unseen data later

When Nikola provides the agreed splits, generate predictions using the saved model
and the same feature extraction. Reuse the saved scaler; do not fit or retrain during
evaluation. Export the prediction CSV, then run the same command with the new
`--predictions`, `--index`, exact `--split` name, run ID, and output directory.
Omit `--allow-training-check` for validation/test data.

For SVM prediction generation, the relevant operations are:

```python
dataset = StarterDataset(data_dir, split="validation")  # Use the index's exact name.
X, y = svm_batch(dataset[i] for i in range(len(dataset)))
model = joblib.load(model_path)
predictions = model.predict(X)  # No model.fit() or scaler.fit() here.
```

The evaluator verifies split membership, but cannot prove a model never trained on
those clips. Experiment owners must keep training/validation/test data separate,
preserve official splits, and reserve the test split for final evaluation.

## Metrics and plotting files

- `summary.json`: accuracy, macro-F1, run metadata, supplied settings, and data/prediction fingerprints.
- `per_sign.csv`: support (true clip count), predicted count, precision, recall, and F1 for all 20 signs.
- `confusion_matrix.csv`: counts, with true signs as rows and predicted signs as columns, always in label-ID order.
- `confusion_long.csv`: all 400 sign pairs with counts and fractions within each true sign, ready for plotting.
- `predictions.csv`: checked predictions with readable sign names and signer IDs.
- `errors.csv`: only incorrect predictions, for inspecting particular clips.
- `common_errors.csv`: mistaken sign pairs ranked by count, with within-sign fractions.

Accuracy is the fraction correct. Macro-F1 is the unweighted mean of per-sign F1
over the fixed 20-sign vocabulary. Undefined precision/recall/F1 is set to zero.
Missing true classes are listed explicitly: a tiny subset containing just one sign
can have perfect accuracy but macro-F1 of 0.05 under this policy. Use complete
evaluation splits for the core comparison. Zero-support rows in the confusion
fractions are zero, not evidence of perfect performance.

## Compare baseline and robustness runs

Once actual TCN/robustness results exist:

```bash
.venv/bin/python evaluations/compare.py \
  outputs/evaluations/svm_validation/summary.json \
  outputs/evaluations/tcn_dropout_validation/summary.json \
  --output outputs/evaluations/validation_comparison
```

This writes `comparison.csv` (one row per run) and `per_sign_comparison.csv` (one row
per run and sign) for Nikola. Comparisons require the same sample IDs, true labels,
split, label order, and metric policy. Run IDs must differ. Metadata distinguishes
training conditions (plain/dropout/speed/combined) from evaluation conditions
(clean/masked_left_hand/etc.). Settings are recorded, not automatically enforced:
check that intended controlled comparisons use consistent training settings.
These filenames are examples, not results already available in this repository.

## Verify the tools

```bash
.venv/bin/python -m unittest evaluations.test_evaluation -v
```

Tests use known correct answers and deliberate mistakes, including missing classes,
invalid files, reversed CSV order, error tables, and incompatible comparisons.
