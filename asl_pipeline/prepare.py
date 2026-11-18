"""Select the study signs from the official ASL Citizen splits."""
import argparse
from collections import Counter
from pathlib import Path

from .common import ROOT, read_csv, write_csv
from .source import RemoteZip
from .vocabulary import LABELS

ARCHIVE_CACHE = ROOT / "cache" / "asl-citizen"
MANIFEST = ROOT / "outputs" / "manifest.csv"
VIDEOS = ROOT / "cache" / "videos"
SPLITS = ("train", "val", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ARCHIVE_CACHE)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--metadata-dir", type=Path, help="Read official split CSVs from this directory")
    args = parser.parse_args()

    metadata_dir = args.metadata_dir or args.cache / "metadata"
    if args.metadata_dir is None:
        archive = RemoteZip(args.cache)
        for split in SPLITS:
            archive.member(f"ASL_Citizen/splits/{split}.csv", metadata_dir / f"{split}.csv")

    labels = {gloss: (label_id, code) for label_id, (gloss, code) in enumerate(LABELS)}
    clips = []
    for split in SPLITS:
        for row in read_csv(metadata_dir / f"{split}.csv"):
            gloss = row["Gloss"]
            if gloss not in labels:
                continue
            label_id, code = labels[gloss]
            if code != row["ASL-LEX Code"]:
                raise ValueError(f"Unexpected ASL-LEX code for {gloss}: {row['ASL-LEX Code']}")
            filename = row["Video file"]
            clips.append({"sample_id": Path(filename).stem, "label_id": label_id, "gloss": gloss,
                          "asl_lex_code": code, "split": split, "signer_id": row["Participant ID"],
                          "video_file": filename, "archive_member": f"ASL_Citizen/videos/{filename}"})

    if not clips:
        parser.error(f"No clips match the study labels in {metadata_dir}")
    clips.sort(key=lambda row: (row["label_id"], SPLITS.index(row["split"]), row["video_file"]))
    write_csv(args.manifest, clips)
    counts = Counter(row["split"] for row in clips)
    print(f"Saved {len(clips)} clips to {args.manifest}")
    print(", ".join(f"{counts[split]} {split}" for split in SPLITS))


if __name__ == "__main__":
    main()
