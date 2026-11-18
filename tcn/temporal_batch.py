"""Load a batch and show the shapes a temporal model receives."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from asl_pipeline.common import ROOT
from asl_pipeline.loader import LandmarkDataset, temporal_batch, temporal_channels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    p.add_argument("--batch-size", type=int, default=8)
    args = p.parse_args()
    dataset = LandmarkDataset(args.data, split="train")
    if not len(dataset):
        raise SystemExit("No training examples at --data")
    batch = temporal_batch([dataset[i] for i in range(min(args.batch_size, len(dataset)))])
    channels = temporal_channels(batch)
    assert channels.shape[1] == 277 and np.isfinite(channels).all()
    print(json.dumps({"real_training_examples_available": len(dataset), "x_B_T_J_xy": list(batch['inputs']['x'].shape),
                      "conv1d_B_C_T": list(channels.shape), "targets": batch['targets'].tolist(),
                      "lengths": batch['lengths'].tolist(),
                      "padding_frames": int((~batch['inputs']['frame_mask']).sum()),
                      "metadata_is_separate": True}))


if __name__ == "__main__":
    main()
