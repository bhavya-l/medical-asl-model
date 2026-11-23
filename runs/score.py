"""Score the saved models on the official validation and test splits."""
import argparse
import runpy
from statistics import mean, stdev
import sys

import joblib
import numpy as np

from asl_pipeline.common import read_csv, write_csv
from asl_pipeline.config import GROUPS
from asl_pipeline.loader import Example, LandmarkDataset, svm_batch, validate_arrays
from asl_pipeline.temporal_model import load_checkpoint, predict
from asl_pipeline.timing import change_speed
from asl_pipeline.vocabulary import LABELS
from evaluations.metrics import save_evaluation, validate_predictions
from runs.reproduce import (
    CONDITIONS, EVAL_SPEEDS, HYPERPARAMETERS, LOGS, MASK_GROUPS, MODELS, PROBABILITIES, ROOT, RUN, SEEDS,
    SPEED_CONDITIONS, SPEED_PROB, SPEED_RANGE, SPLIT_COUNTS, TCN_FAMILIES, checkpoint_name, dataset_scope, read_json,
)

FAMILIES = ("svm", *PROBABILITIES)
METRICS = ("accuracy", "macro_f1")
EVALUATION = RUN / "evaluation"
MASK_SLICES = {name: (i, start, stop) for i, (name, start, stop) in enumerate(GROUPS)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def relative(path):
    return path.relative_to(ROOT).as_posix()


def training_finished(name):
    status = read_json(LOGS / f"train-{name}.runtime.json")
    require(status["exit_code"] == 0, f"{name} did not finish")


def loaded_models(split_rows):
    train_ids = [row["sample_id"] for row in split_rows["train"]]
    val_ids = [row["sample_id"] for row in split_rows["val"]]
    label_order = [label for label, _ in LABELS]
    training_finished("svm")
    svm_file = MODELS / "svm/model.joblib"
    svm = joblib.load(svm_file)
    report = read_json(MODELS / "svm/training_report.json")
    svm_rows = read_csv(MODELS / "svm/training_predictions.csv")
    require([r["sample_id"] for r in svm_rows] == train_ids and all(r["split"] == "train" for r in svm_rows),
            "SVM training IDs do not match the official training clips")
    require(report["label_order"] == label_order and report["model"] == {"kernel": "rbf", "C": 1.0, "gamma": "scale"}
            and report["training_samples"] == len(train_ids)
            and int(svm.named_steps["scaler"].n_samples_seen_) == len(train_ids)
            and list(svm.classes_) == list(range(len(label_order))), "SVM settings or classes differ")
    models = {("svm", None): (svm, None, {**report, "checkpoint": relative(svm_file), "seed": None})}
    for family, probability in PROBABILITIES.items():
        for seed in SEEDS:
            name = checkpoint_name(family, seed)
            training_finished(name)
            path = MODELS / f"{name}.pt"
            model, checkpoint = load_checkpoint(path)
            info = checkpoint["extra"]
            require(info["train_ids"] == train_ids and info["eval_ids"] == val_ids,
                    f"{name} training or validation IDs differ from the official split")
            require((info["seed"], info["epochs"], info["lr"], info["batch_size"]) == (seed, 150, 0.001, 8)
                    and info["group_dropout"] == probability and info["group_dropout_groups"] == list(MASK_GROUPS)
                    and expected_speed(family) == (info.get("speed_range"), info.get("speed_prob", 0.0))
                    and checkpoint["hparams"] == HYPERPARAMETERS and checkpoint["landmarks"] == "hands_body_face"
                    and checkpoint["label_order"] == label_order, f"{name} settings differ from the comparison settings")
            settings = {key: value for key, value in info.items() if key not in ("train_ids", "eval_ids")}
            settings.update(checkpoint=relative(path), label_order=label_order, hparams=checkpoint["hparams"],
                            landmarks=checkpoint["landmarks"])
            models[family, seed] = model, checkpoint["channels"], settings
    return models


def expected_speed(family):
    """Speed settings a checkpoint must record. Models trained before speed
    augmentation existed have no speed keys, which reads as (None, 0.0)."""
    if TCN_FAMILIES[family]["speed"]:
        return list(SPEED_RANGE), SPEED_PROB
    return None, 0.0


def masked_examples(examples, condition):
    """Apply one evaluation condition: clean, a hidden landmark group, or a changed speed."""
    if condition == "clean":
        return examples
    if condition in SPEED_CONDITIONS:
        speed = EVAL_SPEEDS[SPEED_CONDITIONS.index(condition)]
        changed = []
        for example in examples:
            inputs = change_speed(example.inputs, speed)
            validate_arrays(inputs)
            changed.append(Example(inputs, example.label, example.metadata))
        return changed
    group, start, stop = MASK_SLICES[condition.removeprefix("masked_")]
    masked = []
    for example in examples:
        inputs = example.inputs.copy()
        for name in ("x", "landmark_mask", "group_mask", "detected_group_mask"):
            inputs[name] = inputs[name].copy()
        inputs["x"][:, start:stop] = 0
        inputs["landmark_mask"][:, start:stop] = False
        inputs["group_mask"][:, group] = False
        inputs["detected_group_mask"][:, group] = False
        validate_arrays(inputs)
        masked.append(Example(inputs, example.label, example.metadata))
    return masked


def summarize(root, split, results):
    per_seed = []
    aggregate = []
    paired = []
    for family in FAMILIES:
        seeds = (None,) if family == "svm" else SEEDS
        for condition in CONDITIONS:
            for metric in METRICS:
                values = [100 * results[family, seed, condition][metric] for seed in seeds]
                clean = [100 * results[family, seed, "clean"][metric] for seed in seeds]
                drops = [base - masked for base, masked in zip(clean, values)]
                for seed, value, drop in zip(seeds, values, drops):
                    per_seed.append(dict(split=split, model=family, seed=seed, condition=condition, metric=metric,
                                         score_percent=value, drop_from_clean_pp=drop))
                aggregate.append(dict(split=split, model=family, condition=condition, metric=metric, runs=len(values),
                                      mean_percent=mean(values), sd_pp=stdev(values) if len(values) > 1 else "",
                                      mean_drop_from_clean_pp=mean(drops),
                                      drop_sd_pp=stdev(drops) if len(drops) > 1 else ""))
    # Each augmented TCN against the baseline TCN with the same seed.
    for family in (name for name in TCN_FAMILIES if name != "tcn-baseline"):
        for condition in CONDITIONS:
            for metric in METRICS:
                deltas = [100 * (results[family, seed, condition][metric]
                                 - results["tcn-baseline", seed, condition][metric]) for seed in SEEDS]
                paired.append(dict(split=split, model=family, condition=condition, metric=metric,
                                   seed_0_pp=deltas[0], seed_1_pp=deltas[1], seed_2_pp=deltas[2],
                                   mean_change_pp=mean(deltas), sd_pp=stdev(deltas),
                                   seeds_improved=sum(delta > 0 for delta in deltas)))
    write_csv(root / "aggregate.csv", aggregate)
    write_csv(root / "per-seed.csv", per_seed)
    write_csv(root / "paired-tcn.csv", paired)


def score(split):
    if split == "test":
        validation = LOGS / "val.runtime.json"
        require(validation.is_file() and read_json(validation)["exit_code"] == 0, "Run validation first.")
    index, split_rows, _ = dataset_scope()
    models = loaded_models(split_rows)
    root = EVALUATION / split
    root.mkdir(parents=True, exist_ok=False)
    dataset = LandmarkDataset(split=split)
    examples = [dataset[i] for i in range(len(dataset))]
    require(len(examples) == SPLIT_COUNTS[split], f"{split} clip count differs")
    results = {}
    summaries = []
    for condition in CONDITIONS:
        inputs = masked_examples(examples, condition)
        features, targets = svm_batch(inputs)
        require(np.array_equal(targets, [example.label for example in examples]) and np.isfinite(features).all(),
                "SVM features or labels invalid")
        for (family, seed), (model, channels, settings) in models.items():
            if channels is None:
                predicted = model.predict(features)
            else:
                scores = predict(model, channels, inputs)
                require(scores.shape == (len(examples), len(LABELS)) and np.isfinite(scores).all()
                        and np.allclose(scores.sum(axis=1), 1), "TCN probabilities invalid")
                predicted = scores.argmax(axis=1)
            require(len(predicted) == len(examples), "Wrong number of predictions")
            name = f"{family}-{condition}" if seed is None else f"{checkpoint_name(family, seed)}-{condition}"
            rows = validate_predictions([
                {"sample_id": example.metadata["sample_id"], "split": split, "true_label_id": example.label,
                 "predicted_label_id": int(label)} for example, label in zip(examples, predicted)
            ], index, split)
            summary = save_evaluation(rows, root / name, {
                "run_id": name, "model": "svm" if seed is None else "tcn", "feature_set": "hands_body_face",
                "training_condition": family, "evaluation_condition": condition, "split": split,
                "dataset_index": "dataset/index.json", "settings": settings,
            })
            if seed is not None and condition == "clean" and split == "val":
                require(summary["accuracy"] == settings["eval_accuracy"], f"Validation accuracy differs for {name}")
            results[family, seed, condition] = summary
            summaries.append(relative(root / name / "summary.json"))
            print(f"{split} {name} acc={summary['accuracy']:.4f} macro-F1={summary['macro_f1']:.4f}", flush=True)
    previous_argv = sys.argv
    sys.argv = ["evaluations/compare.py", *summaries, "--output", relative(root / "comparison")]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = previous_argv
    require(len(read_csv(root / "comparison/comparison.csv")) == len(summaries), "Incomplete comparison table")
    require(len(read_csv(root / "comparison/per_sign_comparison.csv")) == len(summaries) * len(LABELS),
            "Incomplete per-sign table")
    summarize(root, split, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("val", "test"))
    score(parser.parse_args().phase)


if __name__ == "__main__":
    main()
