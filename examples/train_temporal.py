"""Train the Temporal CNN on the starter clips.

Two modes:
  --mode overfit  Train and score on all 60 clips. A working pipeline should
                  reach ~100% train accuracy. This checks the plumbing, not
                  generalization.
  --mode holdout  Hold out one clip per sign (20 clips) and train on the other
                  40. With only 2 training clips per sign, expect low accuracy;
                  chance is 5%. The real numbers come once we have more data.

Examples:
  python examples/train_temporal.py --mode overfit
  python examples/train_temporal.py --mode holdout --landmarks hands --epochs 150
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from asl_starter.common import ROOT
from asl_starter.config import LABELS
from asl_starter.loader import StarterDataset, temporal_batch, temporal_channels
from asl_starter.temporal_model import PRESETS, TemporalCNN, channel_indices, save_checkpoint


def make_batch(examples, channels):
    batch = temporal_batch(examples)
    x = temporal_channels(batch)[:, channels, :]
    return (torch.from_numpy(x), torch.from_numpy(batch["inputs"]["frame_mask"]),
            torch.from_numpy(batch["targets"]))


def split(examples, mode, rng):
    if mode == "overfit":
        return examples, examples
    by_label = {}
    for e in examples:
        by_label.setdefault(e.label, []).append(e)
    train, val = [], []
    for label in sorted(by_label):
        group = by_label[label]
        k = int(rng.integers(len(group)))
        val.append(group[k])
        train.extend(g for i, g in enumerate(group) if i != k)
    return train, val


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
    p.add_argument("--mode", choices=["overfit", "holdout"], default="overfit")
    p.add_argument("--landmarks", choices=sorted(PRESETS), default="hands")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--save", type=Path, help="Checkpoint path (default: outputs/tcn/checkpoints/tcn_<mode>_<landmarks>_s<seed>.pt)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dataset = StarterDataset(args.data, split="train")
    examples = [dataset[i] for i in range(len(dataset))]
    train, val = split(examples, args.mode, rng)
    channels = channel_indices(args.landmarks)
    dropout = 0.0 if args.mode == "overfit" else args.dropout

    hparams = {"width": args.width, "depth": args.depth, "kernel": args.kernel, "dropout": dropout}
    model = TemporalCNN(len(channels), **hparams)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))  # index order is sorted by label, so shuffle
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            x, m, y = make_batch([train[k] for k in order[i:i + args.batch_size]], channels)
            loss = loss_fn(model(x, m), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
            train_acc, _ = evaluate(model, train, channels, args.batch_size)
            row = {"epoch": epoch, "loss": round(total / len(train), 4), "train_acc": round(train_acc, 3)}
            if args.mode == "holdout":
                row["val_acc"] = round(evaluate(model, val, channels, args.batch_size)[0], 3)
            print(json.dumps(row))

    val_acc, preds = evaluate(model, val, channels, args.batch_size)
    print(json.dumps({
        "mode": args.mode, "landmarks": args.landmarks, "in_channels": int(len(channels)),
        "parameters": sum(t.numel() for t in model.parameters()),
        "train_clips": len(train), "eval_clips": len(val),
        "eval_accuracy": round(val_acc, 3), "chance": round(1 / len(LABELS), 3),
        "eval_predictions": [{"true": LABELS[e.label][0], "pred": LABELS[q][0]} for e, q in zip(val, preds)]
        if args.mode == "holdout" else "omitted in overfit mode",
    }))
    save = args.save or ROOT / "outputs" / "tcn" / "checkpoints" / f"tcn_{args.mode}_{args.landmarks}_s{args.seed}.pt"
    save_checkpoint(save, model, args.landmarks, hparams, extra={
        "mode": args.mode, "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "train_ids": [e.metadata["sample_id"] for e in train],
        "eval_ids": [e.metadata["sample_id"] for e in val], "eval_accuracy": val_acc})
    print(json.dumps({"checkpoint": str(save)}))

if __name__ == "__main__":
    main()
