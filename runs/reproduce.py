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
import shutil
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
# Test-time speeds: a sign played 25% slower and 33% faster. They sit at the
# edges of the training speed range below.
EVAL_SPEEDS = (0.75, 1.33)
SPEED_CONDITIONS = tuple(f"speed_{speed}x" for speed in EVAL_SPEEDS)
CONDITIONS = ("clean", *(f"masked_{group}" for group in MASK_GROUPS), *SPEED_CONDITIONS)
# Speed augmentation settings, fixed before training: half of the training
# clips each epoch play at a log-uniform random speed between 0.75x and 1.33x.
SPEED_RANGE = (0.75, 1.33)
SPEED_PROB = 0.5
SPEED_ARGS = ["--speed-range", *(str(v) for v in SPEED_RANGE), "--speed-prob", str(SPEED_PROB)]
# The four TCN training conditions from the project plan.
TCN_FAMILIES = {
    "tcn-baseline": {"group_dropout": 0.0, "speed": False},
    "tcn-group-dropout": {"group_dropout": 0.2, "speed": False},
    "tcn-speed": {"group_dropout": 0.0, "speed": True},
    "tcn-combined": {"group_dropout": 0.2, "speed": True},
}
PROBABILITIES = {family: spec["group_dropout"] for family, spec in TCN_FAMILIES.items()}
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


def trainer_args(family, seed):
    spec = TCN_FAMILIES[family]
    return [*TRAIN_ARGS, "--group-dropout", str(spec["group_dropout"]), *(SPEED_ARGS if spec["speed"] else []),
            "--seed", str(seed), "--save", f"runs/models/{checkpoint_name(family, seed)}.pt"]


def finished(name):
    runtime = LOGS / f"{name}.runtime.json"
    return runtime.is_file() and read_json(runtime)["exit_code"] == 0


def archive(paths):
    """Move earlier outputs into runs/archive/<UTC time>/ so a rerun keeps the history."""
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    target = RUN / "archive" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for path in existing:
        destination = target / path.relative_to(RUN)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
    print(f"Moved {len(existing)} earlier output(s) to {target.relative_to(ROOT).as_posix()}/", flush=True)


def environment(threads, jobs):
    return {"python": sys.version, "platform": platform.platform(),
            "versions": {p: version(p) for p in ("numpy", "scikit-learn", "joblib", "torch", "matplotlib")},
            "device": "CPU", "threads_per_training_job": threads, "parallel_training_jobs": jobs}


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
    """Train every model that is missing. Finished models are kept, so this can
    add the speed and combined TCNs to an existing runs/ folder."""
    _, by_split, signers = dataset_scope()
    tasks = []
    if not finished("train-svm"):
        tasks.append(("svm", "baseline/train_svm.py", ["--data", "dataset", "--output", "runs/models/svm"]))
    for family in TCN_FAMILIES:
        for seed in SEEDS:
            name = checkpoint_name(family, seed)
            if not finished(f"train-{name}"):
                if (MODELS / f"{name}.pt").exists():
                    raise FileExistsError(f"runs/models/{name}.pt exists without a finished training log")
                tasks.append((name, "tcn/train_temporal.py", trainer_args(family, seed)))
    if not tasks:
        print("All models are already trained.", flush=True)
        return
    for folder in (MODELS, LOGS, RUN / "temp"):
        folder.mkdir(exist_ok=True)
    for name, _, _ in tasks:  # a failed earlier attempt leaves logs behind
        for suffix in ("log", "command.json", "runtime.json"):
            (LOGS / f"train-{name}.{suffix}").unlink(missing_ok=True)

    previous = read_json(RUN / "settings.json") if (RUN / "settings.json").exists() else {}
    current = environment(threads, jobs)
    environments = previous.get("additional_environments", [])
    if previous and previous.get("environment") != current:
        environments.append({"models": [name for name, _, _ in tasks], **current})
    write_json(RUN / "settings.json", {
        "dataset": "dataset/index.json",
        "clip_counts": {split: len(rows) for split, rows in by_split.items()},
        "signer_counts": dict(signers),
        "settings": {
            "svm": {"kernel": "rbf", "C": 1.0, "gamma": "scale", "scaler": "StandardScaler",
                    "random_seed": None, "note": "SVC does not use randomized probability fitting"},
            "tcn": {"seeds": SEEDS, "trainer_args": TRAIN_ARGS, "optimizer": "AdamW", "weight_decay": 0.0001,
                    "families": TCN_FAMILIES, "group_dropout_probability": PROBABILITIES,
                    "speed_augmentation": {"range": SPEED_RANGE, "probability": SPEED_PROB,
                                           "distribution": "log-uniform", "trainer_args": SPEED_ARGS},
                    "checkpoint": "final epoch for every seed"},
        },
        "evaluation": {"conditions": CONDITIONS, "metrics": ["accuracy", "macro_f1"], "label_count": 50,
                       "split_order": ["val", "test"],
                       "masking": "Hide one whole group after shoulder normalization. Apply identical masks to all fitted models.",
                       "speed": "Resample every clip to play at each test speed, keeping the frame interval. "
                                "Coordinates are interpolated only between usable points."},
        "environment": previous.get("environment", current),
        **({"additional_environments": environments} if environments else {}),
    })
    print(f"Training {len(tasks)} model(s): {', '.join(name for name, _, _ in tasks)}", flush=True)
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
    parser.add_argument("--replace", action="store_true",
                        help="For val/test/report: move earlier outputs to runs/archive/ and score again")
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
        logs = [LOGS / f"{args.phase}.{suffix}" for suffix in ("log", "command.json", "runtime.json")]
        if args.replace:
            archive([*outputs, *logs])
        for output in outputs:
            if output.exists():
                parser.error(f"{output.relative_to(ROOT)} already exists. Add --replace to archive it and rerun.")
        script = "runs/report.py" if args.phase == "report" else "runs/score.py"
        arguments = [] if args.phase == "report" else [args.phase]
        log_command(args.phase, script, arguments, packages, args.threads)


if __name__ == "__main__":
    main()
