"""Train and save an SVM baseline; report a training-only setup check."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asl_starter.common import ROOT, digest, write_csv, write_json
from asl_starter.config import LABELS, SCHEMA_VERSION
from asl_starter.loader import StarterDataset, svm_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "svm")
    args = parser.parse_args()

    # 1. Reuse the same feature extraction as svm_summary.py.
    dataset = StarterDataset(args.data, split="train")
    if not len(dataset):
        parser.error("The dataset contains no training clips.")
    X, y = svm_batch(dataset[i] for i in range(len(dataset)))
    if len(np.unique(y)) < 2:
        parser.error("SVM training requires at least two different signs.")

    # 2. Keep scaling and classification together so prediction uses the
    #    exact same scaling learned from the training data.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=1.0, gamma="scale")),
    ])
    model.fit(X, y)

    # 3. Check that the fitted model can predict. These are TRAINING clips:
    #    this accuracy does not measure performance on unseen clips.
    predictions = model.predict(X)
    training_accuracy = float(accuracy_score(y, predictions))

    # 4. Save the whole pipeline, predictions, and experiment settings.
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "model.joblib"
    joblib.dump(model, model_path)
    write_csv(args.output / "training_predictions.csv", [
        {"sample_id": row["sample_id"], "signer_id": row["signer_id"],
         "split": "train", "true_label_id": int(actual),
         "predicted_label_id": int(predicted),
         "true_sign": LABELS[int(actual)][0],
         "predicted_sign": LABELS[int(predicted)][0]}
        for row, actual, predicted in zip(dataset.rows, y, predictions)
    ])
    report = {
        "evaluation": "training_only_setup_check",
        "note": "Not held-out accuracy. Use agreed dataset splits for reported results.",
        "training_samples": len(dataset),
        "features_per_clip": int(X.shape[1]),
        "classes_present": np.unique(y).tolist(),
        "training_accuracy": training_accuracy,
        "model": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        "scaler": "StandardScaler fitted on training features only",
        "feature_summary": "4 time bins x 91 landmarks x 7 statistics",
        "schema_version": SCHEMA_VERSION,
        "label_order": [label[0] for label in LABELS],
        "dataset_index_sha256": digest(args.data / "index.json"),
        "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "joblib": joblib.__version__},
    }
    write_json(args.output / "training_report.json", report)
    print(json.dumps({"X_shape": list(X.shape), "y_shape": list(y.shape),
                      "training_accuracy": training_accuracy,
                      "evaluation": report["evaluation"],
                      "model_saved_to": str(model_path.resolve())}, indent=2))
    print("Training check only: this does not measure accuracy on unseen clips.")


if __name__ == "__main__":
    main()
