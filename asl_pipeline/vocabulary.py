"""Use the same label order for data preparation, training, and evaluation."""
from pathlib import Path

from .common import ROOT, read_json

LABEL_MAP = read_json(ROOT / "config" / "labels.json")["labels"]
LABELS = [(entry["gloss"], entry["asl_lex_code"]) for entry in LABEL_MAP]


def validate_label_order(index):
    embedded = index.get("label_mapping")
    if embedded is not None and embedded.get("labels") != LABEL_MAP:
        raise ValueError("Dataset label order differs from config/labels.json")


def validate_manifest(rows):
    """Check manifest labels and clip paths."""
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Manifest must contain unique samples")
    for row in rows:
        label = int(row["label_id"])
        if not 0 <= label < len(LABELS) or (row["gloss"], row["asl_lex_code"]) != LABELS[label]:
            raise ValueError("Manifest label differs from label mapping")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Manifest split must be train, val or test")
        if Path(row["video_file"]).name != row["video_file"] or row["sample_id"] != Path(row["video_file"]).stem:
            raise ValueError("Manifest sample ID differs from video file")
        if row["archive_member"] != "ASL_Citizen/videos/" + row["video_file"]:
            raise ValueError("Manifest archive member differs from video file")
