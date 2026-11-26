"""Prepare a small test set of ASL Citizen signs outside the model vocabulary."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_pipeline.common import ROOT, read_csv, read_json, write_csv, write_json
from asl_pipeline.extract import extract_one
from asl_pipeline.prepare import ARCHIVE_CACHE
from asl_pipeline.source import RemoteZip
from asl_pipeline.vocabulary import LABELS

SIGNS = ("APPLE", "BIRD", "BOOK", "CAR", "FLOWER", "RAIN", "SCHOOL", "TREE")


def select_clips(metadata):
    known = read_json(ROOT / "dataset/index.json")["samples"]
    test_signers = {row["signer_id"] for row in known if row["split"] == "test"}
    known_files = {row["video_file"] for row in known}
    known_signs, known_codes = (set(values) for values in zip(*LABELS))
    choices = {}
    for row in sorted(read_csv(metadata), key=lambda row: row["Video file"]):
        sign, code, signer = row["Gloss"], row["ASL-LEX Code"], row["Participant ID"]
        if sign not in SIGNS or signer not in test_signers:
            continue
        filename = row["Video file"]
        if sign in known_signs or code in known_codes or filename in known_files:
            raise ValueError(f"Unfamiliar clip overlaps the study vocabulary or dataset: {filename}")
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".mp4":
            raise ValueError(f"Invalid official video name: {filename}")
        if not code:
            raise ValueError(f"Missing lexical ID: {filename}")
        choices.setdefault((sign, signer), {
            "sample_id": Path(filename).stem, "label_id": -1, "gloss": sign, "asl_lex_code": code,
            "split": "test", "signer_id": signer, "video_file": filename,
        })
    expected = {(sign, signer) for sign in SIGNS for signer in test_signers}
    if set(choices) != expected:
        raise ValueError(f"Missing unfamiliar clips for {sorted(expected - set(choices))}")
    return [choices[key] for key in sorted(choices)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("download", "extract"))
    parser.add_argument("--metadata", type=Path, default=ARCHIVE_CACHE / "metadata/test.csv")
    parser.add_argument("--cache", type=Path, default=ARCHIVE_CACHE)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/confidence/unfamiliar")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    data = args.output.resolve()
    if data.is_relative_to((ROOT / "dataset").resolve()):
        parser.error("Choose an output folder outside the study dataset")
    clips = select_clips(args.metadata)
    videos = data / "videos"
    if args.step == "download":
        write_csv(data / "manifest.csv", clips)
        archive = RemoteZip(args.cache)

        def download(clip):
            filename = clip["video_file"]
            archive.member(f"ASL_Citizen/videos/{filename}", videos / filename)

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for count, _ in enumerate(executor.map(download, clips), 1):
                if count % 10 == 0 or count == len(clips):
                    print(f"Downloaded {count}/{len(clips)} unfamiliar clips", flush=True)
    else:
        if any(not (videos / row["video_file"]).is_file() for row in clips):
            parser.error("Download the selected unfamiliar clips first")
        (data / "inputs").mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            tasks = [executor.submit(extract_one, clip, videos, data) for clip in clips]
            results = []
            for count, task in enumerate(tasks, 1):
                results.append(task.result())
                if count % 10 == 0 or count == len(tasks):
                    print(f"Extracted {count}/{len(tasks)} unfamiliar clips", flush=True)
        write_json(data / "index.json", {"samples": results})


if __name__ == "__main__":
    main()
