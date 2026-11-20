"""Score clip predictions using the study's vocabulary."""
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from asl_pipeline.common import write_csv, write_json
from asl_pipeline.vocabulary import LABELS, validate_label_order

LABEL_IDS = list(range(len(LABELS)))
SIGN_NAMES = [name for name, _ in LABELS]
PREDICTION_FIELDS = ["sample_id", "true_label_id", "predicted_label_id"]
MACRO_POLICY = f"all_{len(LABELS)}_labels; undefined precision/recall/F1 = 0"


def validate_predictions(rows, index, split):
    """Require one prediction per clip in the requested official split.

    Match by sample ID, never CSV row order. The index supplies ground truth;
    a CSV cannot relabel training clips as validation clips.
    """
    rows = list(rows)
    samples = index["samples"]
    validate_label_order(index)
    for sample in samples:
        label = sample["label_id"]
        if label not in LABEL_IDS or (sample["gloss"], sample["asl_lex_code"]) != LABELS[label]:
            raise ValueError("Dataset index label differs from its mapping")
    if len({r["sample_id"] for r in samples}) != len(samples):
        raise ValueError("Dataset index has duplicate sample IDs.")
    expected = {r["sample_id"]: r for r in samples if r["split"] == split}
    if not expected:
        raise ValueError(f"No clips in split {split!r}; provide the agreed evaluation dataset index.")
    if not rows:
        raise ValueError("Prediction file is empty.")
    cleaned, seen = [], set()
    for row in rows:
        if any(row.get(k) in (None, "") for k in PREDICTION_FIELDS):
            raise ValueError(f"Each row must contain {PREDICTION_FIELDS}.")
        sid = row["sample_id"]
        if sid in seen:
            raise ValueError(f"Duplicate prediction for {sid}.")
        seen.add(sid)
        if sid not in expected:
            raise ValueError(f"Clip {sid} does not belong to split {split!r}.")
        if row.get("split") and row["split"] != split:
            raise ValueError(f"Prediction split disagrees with index for {sid}.")
        parsed = {"sample_id": sid}
        for key in PREDICTION_FIELDS[1:]:
            # Reject fractional values and booleans rather than truncating them.
            try:
                value = int(str(row[key]))
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be an integer label ID for {sid}.") from None
            if value not in LABEL_IDS:
                raise ValueError(f"{key} must be in 0..{len(LABELS) - 1} for {sid}.")
            parsed[key] = value
        if parsed["true_label_id"] != expected[sid]["label_id"]:
            raise ValueError(f"Correct label disagrees with index for {sid}.")
        parsed["signer_id"] = expected[sid].get("signer_id", "")
        cleaned.append(parsed)
    if seen != set(expected):
        raise ValueError(f"Missing predictions for {len(set(expected) - seen)} clips in {split!r}.")
    return sorted(cleaned, key=lambda r: r["sample_id"])


def score_predictions(rows):
    """Score validated rows. Matrix rows are true labels; columns predictions."""
    truth = [r["true_label_id"] for r in rows]
    predicted = [r["predicted_label_id"] for r in rows]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=LABEL_IDS, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=LABEL_IDS)
    metrics = {
        "samples": len(rows), "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1.mean()), "macro_f1_policy": MACRO_POLICY,
        "missing_true_label_ids": [i for i in LABEL_IDS if support[i] == 0],
    }
    per_class = [
        {"label_id": i, "sign": SIGN_NAMES[i], "support": int(support[i]),
         "predicted_count": int(matrix[:, i].sum()), "precision": float(precision[i]),
         "recall": float(recall[i]), "f1": float(f1[i])}
        for i in LABEL_IDS
    ]
    return metrics, per_class, matrix


def save_evaluation(rows, output, metadata):
    """Save metrics and plotting tables; refuse to overwrite an existing run."""
    metrics, per_class, matrix = score_predictions(rows)
    summary = {
        **metadata, **metrics, "label_order": SIGN_NAMES,
        "evaluation": "training_only_setup_check" if metadata["split"] == "train" else "evaluation_split",
    }
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}. Choose a new run directory.")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    write_csv(output / "per_sign.csv", per_class)
    matrix_fields = ["true_label_id", "true_sign"] + [f"predicted_{i}_{SIGN_NAMES[i]}" for i in LABEL_IDS]
    matrix_rows = [{"true_label_id": i, "true_sign": SIGN_NAMES[i],
                    **{matrix_fields[j + 2]: int(matrix[i, j]) for j in LABEL_IDS}}
                   for i in LABEL_IDS]
    write_csv(output / "confusion_matrix.csv", matrix_rows, matrix_fields)
    # Long form lets plotting software select axes without reshaping a matrix.
    long_rows = [
        {"true_label_id": i, "true_sign": SIGN_NAMES[i], "predicted_label_id": j,
         "predicted_sign": SIGN_NAMES[j], "count": int(matrix[i, j]),
         "fraction_of_true_sign": float(matrix[i, j] / matrix[i].sum()) if matrix[i].sum() else 0.0}
        for i in LABEL_IDS for j in LABEL_IDS
    ]
    write_csv(output / "confusion_long.csv", long_rows)
    common_errors = sorted([r for r in long_rows if r["true_label_id"] != r["predicted_label_id"] and r["count"]],
                           key=lambda r: (-r["count"], r["true_label_id"], r["predicted_label_id"]))
    write_csv(output / "common_errors.csv", common_errors, list(long_rows[0]))
    enriched = [{**r, "true_sign": SIGN_NAMES[r["true_label_id"]],
                 "predicted_sign": SIGN_NAMES[r["predicted_label_id"]],
                 "correct": r["true_label_id"] == r["predicted_label_id"]} for r in rows]
    fields = list(enriched[0])
    write_csv(output / "predictions.csv", enriched, fields)
    write_csv(output / "errors.csv", [r for r in enriched if not r["correct"]], fields)
    return summary


def compare_summaries(summaries, predictions):
    """Combine only runs scored on the same clips, labels, and metric policy."""
    if len(summaries) < 2 or len(predictions) != len(summaries):
        raise ValueError("Provide at least two summaries with their saved predictions.")
    first = summaries[0]
    comparable = ["split", "label_order", "macro_f1_policy", "samples", "evaluation"]
    if any(any(s[key] != first[key] for key in comparable) for s in summaries[1:]):
        raise ValueError("Runs use different clips, splits, label orders, or scoring policies; they cannot be compared directly.")
    if len({s["run_id"] for s in summaries}) != len(summaries):
        raise ValueError("Run IDs must be unique.")
    expected = None
    for summary, rows in zip(summaries, predictions):
        clips = {row["sample_id"]: int(row["true_label_id"]) for row in rows}
        if len(clips) != len(rows) or len(clips) != summary["samples"]:
            raise ValueError(f"Prediction count or clip IDs are invalid for {summary['run_id']}.")
        if expected is None:
            expected = clips
        elif clips != expected:
            raise ValueError("Runs use different clips or true labels and cannot be compared directly.")
    columns = ["run_id", "model", "feature_set", "training_condition", "evaluation_condition",
               "split", "evaluation", "samples", "accuracy", "macro_f1"]
    return [{key: s[key] for key in columns} for s in summaries]
