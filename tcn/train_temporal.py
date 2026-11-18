"""Train the Temporal CNN on the official training split and score validation."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch import nn

from asl_pipeline.common import ROOT
from asl_pipeline.loader import LandmarkDataset, temporal_batch, temporal_channels
from asl_pipeline.temporal_model import PRESETS, TemporalCNN, channel_indices, save_checkpoint


def make_batch(examples, channels):
    batch = temporal_batch(examples)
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--kernel", type=int, default=5)
    p.add_argument("--save", type=Path, help="Checkpoint path (default: outputs/tcn/checkpoints/tcn_<landmarks>_s<seed>.pt)")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("--epochs and --batch-size must be positive")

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
            x, m, y = make_batch([train[k] for k in order[i:i + args.batch_size]], channels)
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
    save = args.save or ROOT / "outputs" / "tcn" / "checkpoints" / f"tcn_{args.landmarks}_s{args.seed}.pt"
    save_checkpoint(save, model, args.landmarks, hparams, extra={
        "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "batch_size": args.batch_size, "train_ids": [e.metadata["sample_id"] for e in train],
        "eval_ids": [e.metadata["sample_id"] for e in val], "eval_accuracy": val_acc})
    print(json.dumps({"checkpoint": str(save)}))

if __name__ == "__main__":
    main()
