"""Score SVM or TCN predictions against an agreed dataset split."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_pipeline.common import ROOT, read_csv, read_json
from asl_pipeline.vocabulary import LABELS
from evaluations.metrics import save_evaluation, validate_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=ROOT / "dataset" / "index.json")
    parser.add_argument("--split", required=True, help="Exact split name in the dataset index.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", required=True, help="For example svm or tcn.")
    parser.add_argument("--feature-set", required=True, choices=["hands", "hands_body", "hands_body_face"])
    parser.add_argument("--training-condition", required=True, help="For example plain, dropout, speed, combined.")
    parser.add_argument("--evaluation-condition", required=True, help="For example clean or masked_left_hand.")
    parser.add_argument("--settings", type=Path, help="Optional JSON experiment settings/training report to preserve.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-training-check", action="store_true")
    args = parser.parse_args()
    if args.split == "train" and not args.allow_training_check:
        parser.error("Training predictions are not held-out evaluation. Pass --allow-training-check for a setup check.")
    try:
        index = read_json(args.index)
        settings = read_json(args.settings) if args.settings else {}
        if not isinstance(settings, dict):
            raise ValueError("Evaluation settings must be a JSON object.")
        if "label_order" in settings and settings["label_order"] != [gloss for gloss, _ in LABELS]:
            raise ValueError("Settings label_order disagrees with config/labels.json.")
        rows = validate_predictions(read_csv(args.predictions), index, args.split)
        metadata = {key: getattr(args, key) for key in ["run_id", "model", "feature_set", "training_condition", "evaluation_condition", "split"]}
        metadata.update({"dataset_index": str(args.index), "settings": settings})
        summary = save_evaluation(rows, args.output, metadata)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: summary[key] for key in ["evaluation", "samples", "accuracy", "macro_f1", "missing_true_label_ids"]}, indent=2))
    print(f"Tables saved to {args.output.resolve()}")
    if args.split == "train":
        print("Training check only: these scores do not measure performance on unseen clips.")


if __name__ == "__main__":
    main()
