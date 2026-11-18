"""Turn the training clips into a fixed-length feature matrix for an SVM."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from asl_pipeline.common import ROOT
from asl_pipeline.loader import LandmarkDataset, svm_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    args = p.parse_args()
    dataset = LandmarkDataset(args.data, split="train")
    x, y = svm_batch(dataset[i] for i in range(len(dataset)))
    assert x.shape == (len(dataset), 2548) and np.isfinite(x).all()
    print(json.dumps({"X_samples_features": list(x.shape), "y_shape": list(y.shape),
                      "classes_present": sorted(np.unique(y).tolist()), "all_finite": bool(np.isfinite(x).all()),
                      "statistics": "4 bins x 91 landmarks x 7 statistics; no classifier fitted"}))


if __name__ == "__main__":
    main()
