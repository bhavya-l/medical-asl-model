"""Build comparison plots and a Markdown report from the saved evaluation tables."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from asl_pipeline.common import read_csv
from runs.reproduce import (
    CONDITIONS, EVAL_SPEEDS, LOGS, PROBABILITIES, RUN, SEEDS, SPEED_CONDITIONS, SPEED_PROB, SPEED_RANGE, SPLIT_COUNTS,
    checkpoint_name, read_json,
)

EVAL = RUN / "evaluation"
PLOTS = RUN / "plots"
FAMILIES = ("svm", *PROBABILITIES)
NAMES = {"svm": "SVM", "tcn-baseline": "TCN baseline", "tcn-group-dropout": "TCN + group dropout",
         "tcn-speed": "TCN + speed", "tcn-combined": "TCN + both"}
AUGMENTED = [family for family in PROBABILITIES if family != "tcn-baseline"]
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1"}
INPUT_NAMES = {
    "clean": "Original landmarks", "masked_left_hand": "Left hand hidden",
    "masked_right_hand": "Right hand hidden", "masked_face": "Face hidden",
    **{condition: f"Played at {speed}x speed" for condition, speed in zip(SPEED_CONDITIONS, EVAL_SPEEDS)},
}
COLORS = ("#677484", "#305DA3", "#007B65", "#C0731B", "#7A4FA3")


def comparison(split):
    root = EVAL / split
    rows = read_csv(root / "aggregate.csv")
    return {(row["model"], row["condition"], row["metric"]): row for row in rows}


def save_figure(figure, name):
    for suffix in ("png", "pdf"):
        figure.savefig(PLOTS / f"{name}.{suffix}", dpi=200)
    plt.close(figure)


def add_bars(ax, lookup, conditions, metric, value, spread):
    positions = np.arange(len(conditions))
    width = 0.8 / len(FAMILIES)
    for position, (family, color) in enumerate(zip(FAMILIES, COLORS)):
        rows = [lookup[family, cond, metric] for cond in conditions]
        ax.bar(positions + (position - (len(FAMILIES) - 1) / 2) * width, [float(row[value]) for row in rows], width=width,
               yerr=None if family == "svm" else [float(row[spread]) for row in rows],
               capsize=3, color=color, label=NAMES[family], zorder=3)
    ax.set_xticks(positions, [INPUT_NAMES[cond].replace(" ", "\n", 1) for cond in conditions])
    ax.grid(axis="y", color="#DCE2EA", linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def performance_plot(split, lookup):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, (metric, name) in zip(axes, METRICS.items()):
        add_bars(ax, lookup, CONDITIONS, metric, "mean_percent", "sd_pp")
        ax.set_title(name, fontsize=13, fontweight="semibold")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=len(FAMILIES), loc="upper center", bbox_to_anchor=(0.5, 0.92), frameon=False)
    name = "Official test" if split == "test" else "Validation"
    figure.suptitle(f"{name} performance on {SPLIT_COUNTS[split]} clips", fontweight="semibold")
    figure.text(0.5, 0.03, "TCN bars show the mean of three seeds. Error bars show ±1 sample SD.", ha="center")
    figure.subplots_adjust(left=0.085, right=0.98, top=0.78, bottom=0.19, wspace=0.15)
    save_figure(figure, f"{name.lower().replace('official ', '')}-performance")


def robustness_plot(lookup):
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, (metric, name) in zip(axes, METRICS.items()):
        add_bars(ax, lookup, CONDITIONS[1:], metric, "mean_drop_from_clean_pp", "drop_sd_pp")
        ax.axhline(0, color="#27364A", linewidth=0.8)
        ax.set_title(name, fontsize=13, fontweight="semibold")
    axes[0].set_ylabel("Original score minus changed-input score (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=len(FAMILIES), loc="upper center", bbox_to_anchor=(0.5, 0.92), frameon=False)
    figure.suptitle("Performance change under masking and speed changes on the official test split", fontweight="semibold")
    figure.text(0.5, 0.03, "Positive values indicate a drop. TCN error bars show ±1 sample SD across three paired drops.", ha="center")
    figure.subplots_adjust(left=0.10, right=0.98, top=0.78, bottom=0.19, wspace=0.15)
    save_figure(figure, "test-robustness")


def result_table(split, lookup):
    lines = [
        "| Input | Metric | " + " | ".join(NAMES[family] for family in FAMILIES) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in FAMILIES) + " |",
    ]
    for condition in CONDITIONS:
        for metric, metric_name in METRICS.items():
            values = [float(lookup[family, condition, metric]["mean_percent"]) for family in FAMILIES]
            lines.append(f"| {INPUT_NAMES[condition]} | {metric_name} | " + " | ".join(f"{v:.2f}%" for v in values) + " |")
    return lines


def change_table(split):
    pairs = {(row["model"], row["condition"], row["metric"]): row
             for row in read_csv(EVAL / split / "paired-tcn.csv")}
    lines = [
        "| Input | Metric | " + " | ".join(NAMES[family] for family in AUGMENTED) + " |",
        "| --- | --- | " + " | ".join("---:" for _ in AUGMENTED) + " |",
    ]
    for condition in CONDITIONS:
        for metric, metric_name in METRICS.items():
            cells = []
            for family in AUGMENTED:
                row = pairs[family, condition, metric]
                cells.append(f"{float(row['mean_change_pp']):+.2f} ({row['seeds_improved']}/3)")
            lines.append(f"| {INPUT_NAMES[condition]} | {metric_name} | " + " | ".join(cells) + " |")
    return lines


def write_report(lookups):
    text = [
        "# 50-sign model comparison", "",
        f"The SVM and {len(PROBABILITIES) * len(SEEDS)} TCNs were trained from scratch on the same 739 training clips. "
        "The SVM used an RBF kernel "
        "with C=1 and a training-fitted scaler. The TCNs used the hands/body/face features, layer dropout of 0.2, "
        "three residual blocks, width 128, kernel size 5, and 150 epochs. All four TCN versions used "
        "the same seeds (0, 1, 2), batch size of 8, and AdamW with a learning rate of 0.001.", "",
        "The four TCN versions differ only in training augmentation. Group dropout was fixed at 0.2 before training "
        "and applied only to the left hand, right hand, or face. Speed augmentation was also fixed before training: "
        f"each epoch, {SPEED_PROB:.0%} of training clips played at a log-uniform random speed between "
        f"{SPEED_RANGE[0]}x and {SPEED_RANGE[1]}x, resampled at the original frame interval. "
        "The combined version used both. Each final checkpoint was scored first on validation, then on the official "
        "test split.", "",
        "Each masking condition removed one whole group after shoulder normalization. Each speed condition replayed "
        f"every clip at {' or '.join(f'{v}x' for v in EVAL_SPEEDS)} speed, interpolating coordinates only between "
        "usable points. Every model saw the same changed clips.", "",
        "[Run settings](settings.json) · "
        "[Training and evaluation logs](logs/) · [SVM training scores](models/svm/training_report.json)", "",
        "The `evaluation/val/` and `evaluation/test/` folders hold the predictions and scores for each model and "
        "input condition. The `plots/` folder has the comparison figures in PNG and PDF.", "",
    ]
    for split, title, plot in (("test", "Official test", "test"), ("val", "Validation", "validation")):
        text.extend([f"## {title} ({SPLIT_COUNTS[split]} clips)", "", *result_table(split, lookups[split]), "",
                     "TCN scores are the mean across three seeds.", "",
                     "### Change from the TCN baseline (pp)", "", *change_table(split), "",
                     "Each cell is the augmented TCN minus the baseline TCN with the same seed, averaged over three "
                     "seeds. The count shows how many of the three seeds improved.", "",
                     f"[Performance plot](plots/{plot}-performance.png) · "
                     f"[Comparison table](evaluation/{split}/comparison/comparison.csv) · "
                     f"[Per-sign scores](evaluation/{split}/comparison/per_sign_comparison.csv) · "
                     f"[Per-seed scores and masking drops](evaluation/{split}/per-seed.csv) · "
                     f"[Matched seed changes](evaluation/{split}/paired-tcn.csv)", ""])
    text.extend(["[Official test masking and speed drops plot](plots/test-robustness.png)", "",
                 "## Wall time", "", "| Run | Minutes |", "| --- | ---: |"])
    for name in ("train-svm", *(f"train-{checkpoint_name(family, seed)}" for family in PROBABILITIES for seed in SEEDS),
                 "val", "test"):
        runtime = read_json(LOGS / f"{name}.runtime.json")
        if runtime["exit_code"] != 0:
            raise ValueError(f"Run {name} did not finish")
        text.append(f"| {name} | {runtime['seconds'] / 60:.2f} |")
    text.extend(["", "## Reproduce", "",
                 "From the repository root, run these commands in the project environment. `train` only trains models "
                 "that are missing from `runs/models/`, so it can add new TCN versions to an existing run. "
                 "Add `--replace` to `val`, `test`, and `report` to move earlier outputs to `runs/archive/` and "
                 "score again. To reproduce everything from scratch, start from a `runs/` folder that holds only "
                 "`reproduce.py`, `score.py`, and `report.py`.", "", "```text",
                 "python -B runs/reproduce.py train",
                 "python -B runs/reproduce.py val",
                 "python -B runs/reproduce.py test",
                 "python -B runs/reproduce.py report",
                 "```", "", "[reproduce.py](reproduce.py) runs the existing trainers, [score.py](score.py) scores the saved "
                 "models, and [report.py](report.py) builds the tables and plots.", ""])
    (RUN / "RESULTS.md").write_text("\n".join(text), encoding="utf-8")


def main():
    PLOTS.mkdir(exist_ok=False)
    lookups = {split: comparison(split) for split in ("val", "test")}
    for split, lookup in lookups.items():
        performance_plot(split, lookup)
    robustness_plot(lookups["test"])
    write_report(lookups)
    print("Wrote runs/RESULTS.md and all comparison plots.", flush=True)


if __name__ == "__main__":
    main()
