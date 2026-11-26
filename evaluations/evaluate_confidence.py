"""Fit confidence on validation and evaluate rejection on held-out clips."""
import argparse
from math import ceil
from os.path import relpath
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from asl_pipeline.common import ROOT, read_csv, read_json, write_csv, write_json
from asl_pipeline.confidence import temperature_scores
from asl_pipeline.loader import Example, LandmarkDataset, validate_arrays
from asl_pipeline.temporal_model import load_checkpoint, predict_logits
from evaluations.prepare_unfamiliar import select_clips

POLICIES = {
    "always_predict": "Always predict",
    "raw_rejection": "Raw confidence",
    "calibrated_rejection": "Calibrated confidence",
}


def choose_checkpoint():
    table = read_csv(ROOT / "runs/evaluation/val/comparison/comparison.csv")
    candidates = [row for row in table
                  if (row["model"], row["split"], row["evaluation_condition"]) == ("tcn", "val", "clean")]
    best = min(candidates, key=lambda row: (-float(row["macro_f1"]), row["run_id"]))
    return Path("runs/models") / f"{best['run_id'].removesuffix('-clean')}.pt", float(best["macro_f1"])


def negative_log_likelihood(logits, labels, temperature):
    scaled = (logits - logits.max(axis=1, keepdims=True)) / temperature
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    logits = logits.astype(np.float64)
    result = minimize_scalar(lambda log_t: negative_log_likelihood(logits, labels, np.exp(log_t)),
                             bounds=(-5, 5), method="bounded")
    if not result.success:
        raise RuntimeError("Could not fit confidence temperature on validation")
    return float(np.exp(result.x))


def coverage_threshold(confidences, usable, target):
    count = ceil(len(confidences) * target)
    available = np.sort(confidences[usable])[::-1]
    if len(available) < count:
        raise ValueError("Too few usable validation clips for the target coverage")
    if count == len(available):
        return 0.0
    return float((available[count - 1] + available[count]) / 2)


def calibration_error(confidence, correct, bins=10):
    bin_ids = np.minimum((confidence * bins).astype(int), bins - 1)
    error = 0.0
    for i in range(bins):
        selected = bin_ids == i
        if selected.any():
            error += selected.mean() * abs(confidence[selected].mean() - correct[selected].mean())
    return float(error)


def examples_for(split):
    dataset = LandmarkDataset(split=split)
    return [dataset[i] for i in range(len(dataset))]


def unfamiliar_examples(index, metadata):
    rows = read_json(index)["samples"]
    selected = select_clips(metadata)
    identity_fields = ("sample_id", "label_id", "gloss", "asl_lex_code", "split", "signer_id", "video_file")
    if [{key: row[key] for key in identity_fields} for row in rows] != selected:
        raise ValueError("Unfamiliar landmark index differs from the official test selection")
    examples = []
    for row in rows:
        path = index.parent / "inputs" / f"{row['sample_id']}.npz"
        with np.load(path, allow_pickle=False) as data:
            inputs = {key: data[key] for key in data.files}
        if validate_arrays(inputs) != row["length"]:
            raise ValueError(f"Unexpected length for {path.name}")
        examples.append(Example(inputs, -1, row))
    return examples


def summarize(split, examples, raw, calibrated, settings, label_names, logits):
    labels = np.array([e.label for e in examples])
    usable = np.array([e.inputs["landmark_mask"].any() for e in examples])
    predicted = logits.argmax(axis=1)
    correct = predicted == labels
    raw_max, scaled_max = raw.max(axis=1), calibrated.max(axis=1)
    accepted = {
        "always_predict": np.ones(len(examples), dtype=bool),
        "raw_rejection": usable & (raw_max >= settings["raw_threshold"]),
        "calibrated_rejection": usable & (scaled_max >= settings["threshold"]),
    }
    known = split != "unfamiliar_test"
    metrics = []
    for policy, mask in accepted.items():
        is_calibrated = policy == "calibrated_rejection"
        metrics.append({
            "split": split, "policy": policy, "clips": len(examples),
            "accepted": int(mask.sum()), "coverage": float(mask.mean()),
            "accuracy_among_accepted": float(correct[mask].mean()) if known and mask.any() else None,
            "wrong_answers": int((mask & ~correct).sum()),
            "negative_log_likelihood": negative_log_likelihood(
                logits, labels, settings["temperature"] if is_calibrated else 1.0) if known else None,
            "calibration_error": calibration_error(scaled_max if is_calibrated else raw_max, correct) if known else None,
        })
    rows = [
        {"sample_id": example.metadata["sample_id"], "split": split, "signer_id": example.metadata["signer_id"],
         "true_sign": example.metadata["gloss"], "suggested_sign": label_names[predicted[i]] if usable[i] else "",
         "raw_confidence": float(raw_max[i]) if usable[i] else 0.0,
         "confidence": float(scaled_max[i]) if usable[i] else 0.0, "correct": bool(correct[i]),
         "raw_accepted": bool(accepted["raw_rejection"][i]), "accepted": bool(accepted["calibrated_rejection"][i])}
        for i, example in enumerate(examples)
    ]
    return metrics, rows


def risk_coverage_plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    correct = np.array([row["correct"] for row in rows])
    for field, accepted_field, label, color in [
        ("raw_confidence", "raw_accepted", "Raw confidence", "#3564A6"),
        ("confidence", "accepted", "Calibrated confidence", "#007B65"),
    ]:
        confidence = np.array([row[field] for row in rows])
        usable = np.flatnonzero(confidence > 0)
        order = usable[np.argsort(-confidence[usable], kind="stable")]
        ends = np.flatnonzero(np.r_[np.diff(confidence[order]) != 0, True]) if len(order) else []
        if len(ends):
            ax.plot(100 * (ends + 1) / len(rows), 100 * (~correct[order]).cumsum()[ends] / (ends + 1),
                    label=label, color=color)
        accepted = np.array([row[accepted_field] for row in rows])
        if accepted.any():
            ax.scatter(100 * accepted.mean(), 100 * (~correct[accepted]).mean(), color=color, zorder=3)
    ax.axhline(100 * (~correct).mean(), color="#64748B", linestyle="--", label="Always predict")
    ax.set(xlabel="Test clips accepted (%)", ylabel="Error among accepted clips (%)",
           title="Confidence and rejection on the official test split", xlim=(0, 101), ylim=(0, None))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def write_report(output, settings, metrics, rows):
    checkpoint = ROOT / settings["checkpoint"]
    checkpoint_link = Path(relpath(checkpoint, output)).as_posix()
    split_names = {"val": "Validation", "test": "Official test", "unfamiliar_test": "Unfamiliar signs"}
    lines = [
        "# Confidence and rejection", "",
        f"Selected [{checkpoint.name}]({checkpoint_link}) "
        f"by macro-F1 on the original validation clips ({settings['validation_macro_f1']:.2%}). "
        "The same saved model produced all predictions in this comparison.", "",
        f"Temperature and both cutoffs were fitted on the 190 validation clips, targeting "
        f"{settings['target_validation_coverage']:.0%} coverage. The raw cutoff is {settings['raw_threshold']:.4f}. "
        f"The calibrated cutoff is {settings['threshold']:.4f} at temperature {settings['temperature']:.4f}. "
        "A prediction at or above its cutoff is accepted. Both rejection policies withhold clips with no usable landmarks.", "",
        "| Split | Policy | Accepted / clips | Coverage | Accuracy among accepted | Wrong answers |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        accuracy = row["accuracy_among_accepted"]
        value = f"{accuracy:.2%}" if accuracy is not None else "—"
        lines.append(f"| {split_names[row['split']]} | {POLICIES[row['policy']]} | {row['accepted']} / {row['clips']} | "
                     f"{row['coverage']:.2%} | {value} | {row['wrong_answers']} |")
    lines.extend(["", "Coverage is the share of clips receiving a suggestion. For unfamiliar signs, every accepted "
                  "known-label suggestion counts as a wrong answer. The cutoffs were set at the same validation target, "
                  "and the measured coverage can differ on test.", "",
                  "| Split | Confidence | Negative log-likelihood | Calibration error (10 bins) |",
                  "| --- | --- | ---: | ---: |"])
    for row in metrics:
        if row["negative_log_likelihood"] is not None and row["policy"] != "always_predict":
            lines.append(f"| {split_names[row['split']]} | {POLICIES[row['policy']]} | {row['negative_log_likelihood']:.4f} "
                         f"| {row['calibration_error']:.2%} |")
    unfamiliar = [r for r in rows if r["split"] == "unfamiliar_test"]
    signs = sorted({r["true_sign"] for r in unfamiliar})
    lines.extend(["", f"The unfamiliar-sign check uses {len(unfamiliar)} clips, one per sign and official test signer, "
                  f"for {', '.join(signs)}. It measures false acceptance for this small set of signs.", "",
                  "[Settings](settings.json) · [Metrics](metrics.csv) · [Clip decisions](predictions.csv) · "
                  "[Held-out risk and coverage plot](risk-coverage.png)", ""])
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unfamiliar", type=Path, default=ROOT / "outputs/confidence/unfamiliar/index.json")
    parser.add_argument("--unfamiliar-metadata", type=Path, default=ROOT / "cache/asl-citizen/metadata/test.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/confidence")
    parser.add_argument("--coverage", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 < args.coverage <= 1:
        parser.error("--coverage must be in (0, 1]")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    if not args.unfamiliar.is_file():
        parser.error("Prepare the unfamiliar test clips first")

    checkpoint_path, validation_f1 = choose_checkpoint()
    model, checkpoint = load_checkpoint(ROOT / checkpoint_path)
    validation = examples_for("val")
    validation_logits = predict_logits(model, checkpoint["channels"], validation)
    labels = np.array([e.label for e in validation])
    temperature = fit_temperature(validation_logits, labels)
    raw = temperature_scores(validation_logits, 1.0)
    calibrated = temperature_scores(validation_logits, temperature)
    usable = np.array([e.inputs["landmark_mask"].any() for e in validation])
    settings = {
        "checkpoint": checkpoint_path.as_posix(), "validation_macro_f1": validation_f1,
        "target_validation_coverage": args.coverage, "temperature": temperature,
        "raw_threshold": coverage_threshold(raw.max(axis=1), usable, args.coverage),
        "threshold": coverage_threshold(calibrated.max(axis=1), usable, args.coverage),
    }
    write_json(args.output / "settings.json", settings)
    print(f"Fitted {checkpoint_path.name} on {len(validation)} validation clips", flush=True)

    metrics, rows = summarize("val", validation, raw, calibrated, settings, checkpoint["label_order"],
                              validation_logits.astype(np.float64))
    for split, clips in (("test", examples_for("test")),
                         ("unfamiliar_test", unfamiliar_examples(args.unfamiliar, args.unfamiliar_metadata))):
        logits = predict_logits(model, checkpoint["channels"], clips).astype(np.float64)
        measured, details = summarize(split, clips, temperature_scores(logits, 1.0),
                                      temperature_scores(logits, temperature), settings, checkpoint["label_order"], logits)
        metrics.extend(measured)
        rows.extend(details)
        print(f"Scored {len(clips)} {split} clips", flush=True)
    write_csv(args.output / "metrics.csv", metrics)
    write_csv(args.output / "predictions.csv", rows)
    risk_coverage_plot([row for row in rows if row["split"] == "test"], args.output / "risk-coverage.png")
    write_report(args.output, settings, metrics, rows)


if __name__ == "__main__":
    main()
