# Repository file map

| Path | Purpose |
| --- | --- |
| [README.md](README.md) | Project goals, setup, and commands for data preparation and training. |
| [requirements.txt](requirements.txt) | Python dependencies for training and extraction. |
| [run.py](run.py) | Prepare the manifest, fetch source clips, and extract landmarks. |
| [config/](config/) | Sign labels and landmark array format. |
| [dataset/](dataset/) | Landmark arrays and index for all 1,537 study clips. |
| [asl_pipeline/](asl_pipeline/) | Data preparation, shared loader and feature builders, and temporal model. |
| [baseline/](baseline/) | SVM training and clip feature summaries. |
| [tcn/](tcn/) | TCN training, prediction, and frame batching. |
| [evaluations/](evaluations/) | Prediction format, model scoring, and comparisons. |
| [runs/](runs/) | Comparison scripts, trained models, run settings, logs, scores, and plots. |
| `cache/`, `outputs/` | Local source videos, dataset exports, and model outputs. |
