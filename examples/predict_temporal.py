"""Score clips with a saved Temporal CNN checkpoint and write a predictions CSV.

Examples:
  python examples/predict_temporal.py outputs/tcn/checkpoints/tcn_holdout_hands_s0.pt
  python examples/predict_temporal.py CKPT --only eval --out outputs/tcn/predictions/preds.csv
"""
from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_starter.common import ROOT, write_csv, write_json
from asl_starter.config import LABELS
from asl_starter.loader import StarterDataset
from asl_starter.temporal_model import load_checkpoint, predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "dataset")
    p.add_argument("--split", default="train", help="Split in index.json to score")
    p.add_argument("--only", choices=["all", "eval"], default="all",
                   help="'eval' scores only the clips this checkpoint held out")
    p.add_argument("--out", type=Path, help="CSV path (default: outputs/tcn/predictions/<checkpoint name>_<only>.csv)")
    args = p.parse_args()

    model, ckpt = load_checkpoint(args.checkpoint)
    dataset = StarterDataset(args.data, split=args.split)
    examples = [dataset[i] for i in range(len(dataset))]
    if args.only == "eval":
        keep = set(ckpt["extra"].get("eval_ids", []))
        examples = [e for e in examples if e.metadata["sample_id"] in keep]
    probs = predict(model, ckpt["channels"], examples)

    rows = []
    for e, s in zip(examples, probs):
        k = int(s.argmax())
        row = {"sample_id": e.metadata["sample_id"], "signer_id": e.metadata.get("signer_id", ""),
               "split": e.metadata.get("split", ""),
               "true_label_id": e.label, "predicted_label_id": k,
               "true_gloss": LABELS[e.label][0], "pred_gloss": LABELS[k][0], "correct": int(k == e.label)}
        row.update({f"score_{i}": f"{v:.6f}" for i, v in enumerate(s)})
        rows.append(row)
    out = args.out or ROOT / "outputs" / "tcn" / "predictions" / f"{args.checkpoint.stem}_{args.only}.csv"
    write_csv(out, rows)
    # Settings sidecar for evaluations/evaluate.py --settings
    settings = {"checkpoint": str(args.checkpoint), "landmarks": ckpt["landmarks"],
                "hparams": ckpt["hparams"], "schema_version": ckpt["schema_version"],
                "settings_sha256": ckpt["settings_sha256"], "scored": args.only,
                **{k: v for k, v in ckpt["extra"].items() if k not in ("train_ids", "eval_ids")}}
    write_json(out.with_suffix(".settings.json"), settings)
    print(json.dumps({"checkpoint": str(args.checkpoint), "landmarks": ckpt["landmarks"],
                      "clips": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
                      "scores_shape": list(probs.shape), "csv": str(out)}))


if __name__ == "__main__":
    main()
