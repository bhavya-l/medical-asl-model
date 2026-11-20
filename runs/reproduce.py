"""Run the full comparison from the repository root; write all artifacts under runs/."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from time import perf_counter

RUN = Path(__file__).resolve().parent
ROOT = RUN.parent
MODELS = RUN / "models"
LOGS = RUN / "logs"
SEEDS = (0, 1, 2)
MASK_GROUPS = ("left_hand", "right_hand", "face")
CONDITIONS = ("clean", *(f"masked_{group}" for group in MASK_GROUPS))
PROBABILITIES = {"tcn-baseline": 0.0, "tcn-group-dropout": 0.2}
HYPERPARAMETERS = {"width": 128, "depth": 3, "kernel": 5, "dropout": 0.2}
SPLIT_COUNTS = {"train": 739, "val": 190, "test": 608}
TRAIN_ARGS = [
    "--data", "dataset", "--landmarks", "hands_body_face", "--epochs", "150", "--batch-size", "8",
    "--lr", "0.001", "--width", "128", "--depth", "3", "--kernel", "5", "--dropout", "0.2",
    "--group-dropout-groups", *MASK_GROUPS,
]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def checkpoint_name(family, seed):
    return f"{family}-s{seed}"


def dataset_scope():
    index = read_json(ROOT / "dataset/index.json")
    samples = index["samples"]
    by_split = {split: [row for row in samples if row["split"] == split] for split in SPLIT_COUNTS}
    if Counter(row["split"] for row in samples) != SPLIT_COUNTS:
        raise ValueError("Dataset split counts differ from the recorded study")
    for field in ("sample_id", "input_file", "video_file"):
        if len({sample[field] for sample in samples}) != len(samples):
            raise ValueError(f"Duplicate dataset {field}")
    signers = Counter({name: len({row["signer_id"] for row in rows}) for name, rows in by_split.items()})
    if any(not row["signer_id"] for row in samples) or len({row["signer_id"] for row in samples}) != sum(signers.values()):
        raise ValueError("Signers must be present and disjoint between splits")
    return index, by_split, signers


def log_command(name, script, args, packages, threads):
    log_path = LOGS / f"{name}.log"
    command_path = LOGS / f"{name}.command.json"
    runtime_path = LOGS / f"{name}.runtime.json"
    for path in (log_path, command_path, runtime_path):
        if path.exists():
            raise FileExistsError(f"{path.relative_to(ROOT)} already exists. Use a fresh runs/ folder.")

    override = ["--extra-packages", str(packages)] if packages else []
    command = [sys.executable, "-B", "-u", str(Path("runs/reproduce.py")), *override, "_exec", script, *args]
    thread_env = {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}
    temp_env = {"MPLCONFIGDIR": str(RUN / "temp/matplotlib"), "TEMP": str(RUN / "temp"), "TMP": str(RUN / "temp")}
    with log_path.open("x", encoding="utf-8") as log:
        write_json(command_path, {
            "cwd": ".", "argv": ["python", "-B", "-u", "runs/reproduce.py", "_exec", script, *args],
            "environment": thread_env,
        })
        started = now()
        start = perf_counter()
        result = subprocess.run(command, cwd=ROOT, env=os.environ | thread_env | temp_env,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    write_json(runtime_path, {
        "started_utc": started, "finished_utc": now(), "seconds": perf_counter() - start, "exit_code": result.returncode,
    })
    if result.returncode:
        raise RuntimeError(f"{name} failed with exit code {result.returncode}. See runs/logs/{name}.log")
    print(f"Finished {name} in {(perf_counter() - start) / 60:.1f} min", flush=True)


def train(packages, threads, jobs):
    if any(path.exists() for path in (RUN / "settings.json", MODELS, LOGS, RUN / "evaluation")):
        raise FileExistsError("Training requires a fresh output folder")
    _, by_split, signers = dataset_scope()
    for folder in (MODELS, LOGS, RUN / "temp"):
        folder.mkdir()
    write_json(RUN / "settings.json", {
        "dataset": "dataset/index.json",
        "clip_counts": {split: len(rows) for split, rows in by_split.items()},
        "signer_counts": dict(signers),
        "settings": {
            "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "scaler": "StandardScaler",
                    "random_seed": None, "note": "SVC does not use randomized probability fitting"},
            "tcn": {"seeds": SEEDS, "trainer_args": TRAIN_ARGS, "optimizer": "AdamW", "weight_decay": 0.0001,
                    "group_dropout_probability": PROBABILITIES, "checkpoint": "final epoch for every seed"},
        },
        "evaluation": {"conditions": CONDITIONS, "metrics": ["accuracy", "macro_f1"], "label_count": 50,
                       "split_order": ["val", "test"],
                       "masking": "Hide one whole group after shoulder normalization. Apply identical masks to all fitted models."},
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "versions": {p: version(p) for p in ("numpy", "scikit-learn", "joblib", "torch", "matplotlib")},
                        "device": "CPU", "threads_per_training_job": threads, "parallel_training_jobs": jobs},
    })
    tasks = []
    for family, probability in reversed(PROBABILITIES.items()):
        for seed in SEEDS:
            name = checkpoint_name(family, seed)
            tasks.append((name, "tcn/train_temporal.py", [
                *TRAIN_ARGS, "--group-dropout", str(probability), "--seed", str(seed),
                "--save", f"runs/models/{name}.pt",
            ]))
    tasks.insert(3, ("svm", "baseline/train_svm.py", ["--data", "dataset", "--output", "runs/models/svm"]))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(log_command, f"train-{name}", script, args, packages, threads)
                   for name, script, args in tasks]
        for future in futures:
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-packages", type=Path, help="Optional package directory for an embedded Python runtime")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("phase", choices=("train", "val", "test", "report", "_exec"))
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.threads < 1 or args.jobs < 1:
        parser.error("--threads and --jobs must be positive")
    os.chdir(ROOT)
    packages = args.extra_packages.resolve() if args.extra_packages else None
    sys.path.insert(0, str(ROOT))
    if packages:
        sys.path.insert(0, str(packages))
    if args.phase == "_exec":
        script, *arguments = args.arguments
        sys.argv = [script, *arguments]
        runpy.run_path(script, run_name="__main__")
    elif args.phase == "train":
        train(packages, args.threads, args.jobs)
    elif args.arguments:
        parser.error("Unexpected trailing arguments")
    else:
        outputs = (RUN / "plots", RUN / "RESULTS.md") if args.phase == "report" else (RUN / "evaluation" / args.phase,)
        for output in outputs:
            if output.exists():
                parser.error(f"{output.relative_to(ROOT)} already exists. Use a fresh runs/ folder.")
        script = "runs/report.py" if args.phase == "report" else "runs/score.py"
        arguments = [] if args.phase == "report" else [args.phase]
        log_command(args.phase, script, arguments, packages, args.threads)


if __name__ == "__main__":
    main()
