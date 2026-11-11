"""Load landmark clips and build model inputs with NumPy."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .common import ROOT, digest, read_json
from .config import GROUPS, J, LABELS, SCHEMA_VERSION

ARRAY_KEYS = {"x", "landmark_mask", "group_mask", "detected_group_mask", "frame_valid",
              "normalization_valid", "frame_index", "time_s"}


@dataclass
class Example:
    inputs: dict
    label: int
    metadata: dict


def validate_arrays(a):
    if set(a) != ARRAY_KEYS:
        raise ValueError(f"Unexpected NPZ arrays: {set(a) ^ ARRAY_KEYS}")
    t = a["x"].shape[0]
    shapes = {"x": (t, J, 2), "landmark_mask": (t, J), "group_mask": (t, 4),
              "detected_group_mask": (t, 4), "frame_valid": (t,), "normalization_valid": (t,),
              "frame_index": (t,), "time_s": (t,)}
    dtypes = {"x": np.dtype("float32"), "time_s": np.dtype("float64"), "frame_index": np.dtype("int32")}
    if t < 1:
        raise ValueError("Empty sequence")
    for key, shape in shapes.items():
        if a[key].shape != shape or a[key].dtype != dtypes.get(key, np.dtype("bool")):
            raise ValueError(f"Bad shape/dtype for {key}: {a[key].shape} {a[key].dtype}")
    if not np.isfinite(a["x"]).all() or not np.isfinite(a["time_s"]).all():
        raise ValueError("Nonfinite feature/timestamp")
    if np.any(a["x"][~a["landmark_mask"]] != 0):
        raise ValueError("Missing landmarks must be exactly zero")
    if np.any(a["landmark_mask"] & ~(a["frame_valid"] & a["normalization_valid"])[:, None]):
        raise ValueError("Invalid frame has valid normalized landmarks")
    computed = np.stack([a["landmark_mask"][:, start:end].any(axis=1) for _, start, end in GROUPS], axis=1)
    if not np.array_equal(computed, a["group_mask"]):
        raise ValueError("Group mask disagrees with landmark mask")
    if np.any(a["group_mask"] & ~a["detected_group_mask"]):
        raise ValueError("Usable group was never detected")
    if np.any(np.diff(a["frame_index"]) <= 0) or np.any(np.diff(a["time_s"]) <= 0):
        raise ValueError("Non-monotonic frame order/timestamps")
    return t


class StarterDataset:
    def __init__(self, data_dir=ROOT / "dataset", split="train", verify_hashes=True):
        self.root = Path(data_dir).resolve()
        index = read_json(self.root / "index.json")
        if index["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Unsupported data schema")
        self.rows = [r for r in index["samples"] if split is None or r["split"] == split]
        self.verify_hashes = verify_hashes
        ids = [r["sample_id"] for r in self.rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample identifiers")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        label = int(r["label_id"])
        if not 0 <= label < len(LABELS) or (r["gloss"], r["asl_lex_code"]) != LABELS[label]:
            raise ValueError("Label mapping mismatch")
        if r["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Per-sample schema mismatch")
        path = (self.root / r["input_file"]).resolve()
        if self.root not in path.parents:
            raise ValueError("Input path escapes the data directory")
        if self.verify_hashes and digest(path) != r["input_sha256"]:
            raise ValueError("Processed input checksum mismatch: " + r["sample_id"])
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        if validate_arrays(arrays) != r["length"]:
            raise ValueError("Sequence length differs from provenance")
        return Example(inputs=arrays, label=label, metadata=dict(r))


def temporal_batch(examples, pad_to=None):
    """Pad clips to a common length and return targets and metadata separately."""
    examples = list(examples)
    if not examples:
        raise ValueError("Cannot batch zero examples")
    lengths = np.array([len(e.inputs["x"]) for e in examples], dtype=np.int64)
    longest = int(lengths.max())
    t = longest if pad_to is None else int(pad_to)
    if t < longest:
        raise ValueError("pad_to cannot truncate a sequence; resampling must be explicit")
    b = len(examples)
    x = np.zeros((b, t, J, 2), dtype=np.float32)
    landmark = np.zeros((b, t, J), dtype=bool)
    groups = np.zeros((b, t, 4), dtype=bool)
    frames = np.zeros((b, t), dtype=bool)
    times = np.zeros((b, t), dtype=np.float64)
    for i, e in enumerate(examples):
        n = lengths[i]
        x[i, :n] = e.inputs["x"]
        landmark[i, :n] = e.inputs["landmark_mask"]
        groups[i, :n] = e.inputs["group_mask"]
        frames[i, :n] = e.inputs["frame_valid"]
        times[i, :n] = e.inputs["time_s"]
    return {"inputs": {"x": x, "landmark_mask": landmark, "group_mask": groups,
                       "frame_mask": frames, "usable_frame_mask": frames & landmark.any(axis=2)},
            "targets": np.array([e.label for e in examples], dtype=np.int64),
            "lengths": lengths, "time_s": times, "metadata": [e.metadata for e in examples]}


def temporal_channels(batch):
    """Return (B, 277, T) with coordinates, landmark masks, then group masks."""
    a = batch["inputs"]
    b, t = a["x"].shape[:2]
    channels = np.concatenate([a["x"].reshape(b, t, J * 2), a["landmark_mask"], a["group_mask"]], axis=2)
    return channels.astype(np.float32).transpose(0, 2, 1).copy()


def sequence_summary(example):
    """Summarize one clip in 2,548 values from four bins and 91 landmarks.

    Compute each velocity from consecutive frames with usable coordinates in
    the same bin. The unit is shoulder widths per second. Use zero for empty statistics.
    """
    a = example.inputs
    x, mask, times = a["x"], a["landmark_mask"], a["time_s"]
    real = a["frame_valid"]
    span = times[-1] - times[0]
    u = (times - times[0]) / span if span > 0 else np.zeros(len(times))
    bins = np.minimum((u * 4).astype(int), 3)
    out = np.zeros((4, J, 7), dtype=np.float32)
    for bin_id in range(4):
        frames = (bins == bin_id) & real
        denom = int(frames.sum())
        for j in range(J):
            valid = frames & mask[:, j]
            values = x[valid, j]
            if len(values):
                out[bin_id, j, 0:2] = values.mean(axis=0)
                out[bin_id, j, 2:4] = values.std(axis=0)
            if denom:
                out[bin_id, j, 6] = valid.sum() / denom
            if len(times) > 1:
                pair = valid[:-1] & valid[1:] & (np.diff(times) > 0)
                if pair.any():
                    velocity = np.diff(x[:, j], axis=0)[pair] / np.diff(times)[pair, None]
                    out[bin_id, j, 4:6] = velocity.mean(axis=0)
    return out.reshape(-1)


def svm_batch(examples):
    examples = list(examples)
    if not examples:
        raise ValueError("Cannot summarize zero examples")
    return np.stack([sequence_summary(e) for e in examples]), np.array([e.label for e in examples], dtype=np.int64)
