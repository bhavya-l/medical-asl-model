"""Score a dataset split with a saved Temporal CNN checkpoint."""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_pipeline.common import ROOT, write_csv, write_json
from asl_pipeline.confidence import ConfidencePredictor
from asl_pipeline.loader import LandmarkDataset
from asl_pipeline.temporal_model import load_checkpoint, predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--out", type=Path, help="CSV path (default: outputs/tcn/predictions/<checkpoint name>_<split>.csv)")
    p.add_argument("--confidence-settings", type=Path, help="Add calibrated confidence and an accepted column")
    args = p.parse_args()

    confidence = ConfidencePredictor(args.confidence_settings) if args.confidence_settings else None
    if confidence is not None:
        if args.checkpoint.resolve() != confidence.checkpoint_path:
            p.error("Confidence settings were fitted for a different checkpoint")
        ckpt = confidence.checkpoint
    else:
        model, ckpt = load_checkpoint(args.checkpoint)
    dataset = LandmarkDataset(args.data, split=args.split)
    labels = dataset.labels
    if not len(dataset):
        p.error(f"No clips to score for split {args.split!r}.")
    examples = [dataset[i] for i in range(len(dataset))]
    probs = confidence.score_examples(examples) if confidence is not None else predict(model, ckpt["channels"], examples)

    rows = []
    for e, s in zip(examples, probs):
        k = int(s.argmax())
        row = {"sample_id": e.metadata["sample_id"], "signer_id": e.metadata.get("signer_id", ""),
               "split": e.metadata.get("split", ""),
               "true_label_id": e.label, "predicted_label_id": k,
               "true_gloss": labels[e.label][0], "pred_gloss": labels[k][0], "correct": int(k == e.label)}
        row.update({f"score_{i}": f"{v:.6f}" for i, v in enumerate(s)})
        if confidence is not None:
            decision = confidence.decision(s, e.inputs)
            row.update(confidence=decision["confidence"], accepted=decision["accepted"])
        rows.append(row)
    suffix = "_confidence" if confidence is not None else ""
    out = args.out or ROOT / "outputs" / "tcn" / "predictions" / f"{args.checkpoint.stem}_{args.split}{suffix}.csv"
    write_csv(out, rows)
    # Settings sidecar for evaluations/evaluate.py --settings
    settings = {"checkpoint": str(args.checkpoint), "landmarks": ckpt["landmarks"],
                "hparams": ckpt["hparams"],
                "label_order": ckpt["label_order"],
                "split": args.split,
                **{k: v for k, v in ckpt["extra"].items() if k not in ("train_ids", "eval_ids")}}
    if confidence is not None:
        settings.update(temperature=confidence.temperature, confidence_threshold=confidence.threshold)
    write_json(out.with_suffix(".settings.json"), settings)
    print(json.dumps({"checkpoint": str(args.checkpoint), "landmarks": ckpt["landmarks"],
                      "clips": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
                      "scores_shape": list(probs.shape), "csv": str(out)}))


if __name__ == "__main__":
    main()
