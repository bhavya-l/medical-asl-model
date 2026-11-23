"""Train the Temporal CNN on the official training split and score validation.

Optional augmentation: --group-dropout hides one landmark group per clip, and
--speed-range plays clips faster or slower. Both can be combined.
"""
from functools import partial
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from asl_pipeline.common import ROOT
from asl_pipeline.config import GROUPS
from asl_pipeline.loader import Example, LandmarkDataset, temporal_batch, temporal_channels
from asl_pipeline.temporal_model import PRESETS, TemporalCNN, channel_indices, save_checkpoint
from asl_pipeline.timing import change_speed, random_speed


def drop_landmark_groups(batch, probability, active_groups, eligible_groups, rng):
    """Hide at most one available group per clip in a newly built training batch."""
    if probability == 0:
        return
    inputs = batch["inputs"]
    observed = inputs["group_mask"].any(axis=1)
    for clip in np.flatnonzero(rng.random(len(observed)) < probability):
        if np.count_nonzero(observed[clip, active_groups]) < 2:
            continue
        candidates = [group for group in eligible_groups if observed[clip, group]]
        if not candidates:
            continue
        group = rng.choice(candidates)
        _, start, end = GROUPS[group]
        inputs["x"][clip, :, start:end] = 0
        inputs["landmark_mask"][clip, :, start:end] = False
        inputs["group_mask"][clip, :, group] = False
        inputs["usable_frame_mask"][clip] = (
            inputs["frame_mask"][clip] & inputs["landmark_mask"][clip].any(axis=1)
        )


def vary_speed(examples, probability, low, high, rng):
    """Play each training clip at a random speed in [low, high] with the given probability."""
    varied = []
    for example in examples:
        if rng.random() < probability:
            inputs = change_speed(example.inputs, random_speed(rng, low, high))
            example = Example(inputs, example.label, example.metadata)
        varied.append(example)
    return varied


def make_batch(examples, channels, augment=None, speed=None):
    if speed is not None:
        examples = speed(examples)
    batch = temporal_batch(examples)
    if augment is not None:
        augment(batch)
    x = temporal_channels(batch)[:, channels, :]
    return (torch.from_numpy(x), torch.from_numpy(batch["inputs"]["frame_mask"]),
            torch.from_numpy(batch["targets"]))


@torch.no_grad()
def evaluate(model, examples, channels, batch_size):
    model.eval()
    correct, preds = 0, []
    for i in range(0, len(examples), batch_size):
        x, m, y = make_batch(examples[i:i + batch_size], channels)
        p = model(x, m).argmax(dim=1)
        correct += int((p == y).sum())
        preds += p.tolist()
    return correct / len(examples), preds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    p.add_argument("--landmarks", choices=sorted(PRESETS), default="hands_body_face")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--group-dropout", type=float, default=0.0,
                   help="Training probability of hiding one landmark group per clip (default: 0)")
    group_names = [name for name, _, _ in GROUPS]
    p.add_argument("--group-dropout-groups", nargs="+", choices=group_names,
                   default=["left_hand", "right_hand", "face"],
                   help="Groups eligible for masking (default: left_hand right_hand face)")
    p.add_argument("--speed-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Speed augmentation: play training clips at a log-uniform random speed in "
                        "[LOW, HIGH], e.g. 0.75 1.33 (default: off)")
    p.add_argument("--speed-prob", type=float, default=0.5,
                   help="Chance that a training clip gets a random speed each epoch (default: 0.5)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--save", type=Path, help="Checkpoint file (default: under outputs/tcn/checkpoints/)")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("--epochs and --batch-size must be positive")
    if not 0 <= args.group_dropout <= 1:
        p.error("--group-dropout must be between 0 and 1")
    if args.speed_range and not 0 < args.speed_range[0] <= args.speed_range[1]:
        p.error("--speed-range needs 0 < LOW <= HIGH")
    if not 0 <= args.speed_prob <= 1:
        p.error("--speed-prob must be between 0 and 1")
    active_groups = [i for i, name in enumerate(group_names) if name in PRESETS[args.landmarks]]
    eligible_groups = [i for i in active_groups if group_names[i] in args.group_dropout_groups]

    # Child 0 drives group dropout and child 1 drives speed, so adding speed
    # augmentation leaves the group-dropout random stream unchanged.
    dropout_seed, speed_seed = np.random.SeedSequence(args.seed).spawn(2)
    speed = None
    if args.speed_range:
        speed = partial(vary_speed, probability=args.speed_prob, low=args.speed_range[0],
                        high=args.speed_range[1], rng=np.random.default_rng(speed_seed))

    augment = None
    if args.group_dropout:
        if not eligible_groups:
            p.error("--group-dropout-groups must include a group in the selected landmark preset")
        augment = partial(drop_landmark_groups, probability=args.group_dropout, active_groups=active_groups,
                          eligible_groups=eligible_groups, rng=np.random.default_rng(dropout_seed))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dataset = LandmarkDataset(args.data, split="train")
    labels = dataset.labels
    validation = LandmarkDataset(args.data, split="val")
    if not len(dataset) or not len(validation):
        p.error("The dataset must contain both train and val clips")
    train = [dataset[i] for i in range(len(dataset))]
    val = [validation[i] for i in range(len(validation))]
    channels = channel_indices(args.landmarks)

    hparams = {"width": args.width, "depth": args.depth, "kernel": args.kernel, "dropout": args.dropout}
    model = TemporalCNN(len(channels), num_classes=len(labels), **hparams)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))  # index order is sorted by label, so shuffle
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            x, m, y = make_batch([train[k] for k in order[i:i + args.batch_size]], channels, augment=augment, speed=speed)
            loss = loss_fn(model(x, m), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            train_acc, _ = evaluate(model, train, channels, args.batch_size)
            val_acc, _ = evaluate(model, val, channels, args.batch_size)
            print(json.dumps({"epoch": epoch, "loss": round(total / len(train), 4),
                              "train_acc": round(train_acc, 3), "val_acc": round(val_acc, 3)}))

    val_acc, preds = evaluate(model, val, channels, args.batch_size)
    print(json.dumps({
        "landmarks": args.landmarks, "in_channels": int(len(channels)),
        "parameters": sum(t.numel() for t in model.parameters()),
        "train_clips": len(train), "eval_clips": len(val),
        "eval_accuracy": round(val_acc, 3), "chance": round(1 / len(labels), 3),
        "eval_predictions": [{"true": labels[e.label][0], "pred": labels[q][0]} for e, q in zip(val, preds)]
    }))
    suffix = ("_group_dropout" if args.group_dropout else "") + ("_speed" if args.speed_range else "")
    save = args.save or ROOT / "outputs" / "tcn" / "checkpoints" / f"tcn_{args.landmarks}{suffix}_s{args.seed}.pt"
    save_checkpoint(save, model, args.landmarks, hparams, extra={
        "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "group_dropout": args.group_dropout, "group_dropout_groups": [group_names[i] for i in eligible_groups],
        "speed_range": list(args.speed_range) if args.speed_range else None,
        "speed_prob": args.speed_prob if args.speed_range else 0.0,
        "batch_size": args.batch_size, "train_ids": [e.metadata["sample_id"] for e in train],
        "eval_ids": [e.metadata["sample_id"] for e in val], "eval_accuracy": val_acc})
    print(json.dumps({"checkpoint": str(save)}))

if __name__ == "__main__":
    main()
