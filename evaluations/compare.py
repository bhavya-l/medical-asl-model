"""Combine compatible baseline/robustness results into tables for plotting."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_pipeline.common import read_csv, read_json, write_csv
from evaluations.metrics import compare_summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+", help="Paths to evaluation summary.json files.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for comparison tables.")
    args = parser.parse_args()
    try:
        summaries = [read_json(path) for path in args.summaries]
        predictions = [read_csv(path.parent / "predictions.csv") for path in args.summaries]
        comparison = compare_summaries(summaries, predictions)
        per_sign = []
        for path, summary in zip(args.summaries, summaries):
            per_sign.extend({"run_id": summary["run_id"], **row} for row in read_csv(path.parent / "per_sign.csv"))
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError("Comparison output directory must be empty.")
        write_csv(args.output / "comparison.csv", comparison)
        write_csv(args.output / "per_sign_comparison.csv", per_sign)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Compared {len(summaries)} runs. Tables saved to {args.output.as_posix()}")
    print("Check recorded training settings before attributing differences to a feature or robustness condition.")


if __name__ == "__main__":
    main()
