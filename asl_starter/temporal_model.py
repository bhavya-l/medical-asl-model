"""Temporal CNN (Conv1D) for sign classification on landmark sequences.

Input is the (B, C, T) array produced by ``loader.temporal_channels`` plus the
``frame_mask`` from ``loader.temporal_batch``. Padded frames are zeroed after
every block and ignored when pooling over time, so clip length doesn't leak
into the prediction.
"""
import numpy as np
import torch
from torch import nn

from .config import GROUPS, J, LABELS

_GROUP_INDEX = {name: i for i, (name, _, _) in enumerate(GROUPS)}

# Named presets. The team scoped the project to hand recognition, so "hands"
# is the default; "hands_body_face" keeps all 277 channels. Names match
# the --feature-set choices in evaluations/evaluate.py.
PRESETS = {
    "hands": ["left_hand", "right_hand"],
    "hands_body": ["left_hand", "right_hand", "body"],
    "hands_body_face": ["left_hand", "right_hand", "body", "face"],
}
PRESETS["all"] = PRESETS["hands_body_face"]  # older alias


def channel_indices(groups):
    """Return the indices into the 277 channels that belong to ``groups``."""
    if isinstance(groups, str):
        groups = PRESETS[groups]
    coords, lmask, gmask = [], [], []
    for name, start, end in GROUPS:
        if name not in groups:
            continue
        for j in range(start, end):
            coords += [2 * j, 2 * j + 1]
            lmask.append(2 * J + j)
        gmask.append(3 * J + _GROUP_INDEX[name])
    return np.array(coords + lmask + gmask, dtype=np.int64)


class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, kernel=5, dilation=1, dropout=0.2):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(c_in, c_out, kernel, padding=pad, dilation=dilation)
        self.norm = nn.BatchNorm1d(c_out)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, mask):
        y = self.drop(self.act(self.norm(self.conv(x))))
        return (y + self.skip(x)) * mask


class TemporalCNN(nn.Module):
    """Stack of residual Conv1D blocks, masked mean+max pooling, linear head."""

    def __init__(self, in_channels, num_classes=len(LABELS), width=128,
                 depth=3, kernel=5, dropout=0.2):
        super().__init__()
        blocks, c = [], in_channels
        for i in range(depth):
            blocks.append(TemporalBlock(c, width, kernel, dilation=2 ** i, dropout=dropout))
            c = width
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, num_classes))

    def forward(self, x, frame_mask):
        """x: (B, C, T) float; frame_mask: (B, T) bool. Returns (B, num_classes) logits."""
        m = frame_mask.unsqueeze(1).to(x.dtype)  # (B, 1, T)
        x = x * m
        for block in self.blocks:
            x = block(x, m)
        count = m.sum(dim=2).clamp(min=1.0)
        mean = x.sum(dim=2) / count
        maxed = x.masked_fill(m == 0, float("-inf")).amax(dim=2)
        maxed = torch.where(torch.isfinite(maxed), maxed, torch.zeros_like(maxed))
        return self.head(torch.cat([mean, maxed], dim=1))


# ---------------------------------------------------------------------------
# Checkpoints and prediction
# ---------------------------------------------------------------------------
def save_checkpoint(path, model, landmarks, hparams, extra=None):
    """Save weights plus everything needed to rebuild the model and its inputs."""
    from pathlib import Path
    from .config import SCHEMA_VERSION, settings_hash
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "landmarks": landmarks,
                "channels": channel_indices(landmarks).tolist(), "hparams": dict(hparams),
                "schema_version": SCHEMA_VERSION, "settings_sha256": settings_hash(),
                "label_order": [g for g, _ in LABELS], "extra": extra or {}}, path)


def load_checkpoint(path, map_location="cpu"):
    """Rebuild a TemporalCNN from ``save_checkpoint`` output. Returns (model, ckpt)."""
    from .config import SCHEMA_VERSION
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if ckpt["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Checkpoint schema {ckpt['schema_version']} != data schema {SCHEMA_VERSION}")
    if ckpt["label_order"] != [g for g, _ in LABELS]:
        raise ValueError("Checkpoint label order differs from config.LABELS")
    h = ckpt["hparams"]
    model = TemporalCNN(len(ckpt["channels"]), width=h["width"], depth=h["depth"],
                        kernel=h["kernel"], dropout=h["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, channels, examples, batch_size=16):
    """Score loader Examples. Returns (N, 20) softmax probabilities.

    Column k is the score for label_id k (ascending 0..19), matching
    config/labels.json "prediction_score_axis".
    """
    from .loader import temporal_batch, temporal_channels
    examples = list(examples)
    model.eval()
    channels = np.asarray(channels)
    out = []
    for i in range(0, len(examples), batch_size):
        batch = temporal_batch(examples[i:i + batch_size])
        x = torch.from_numpy(temporal_channels(batch)[:, channels, :])
        m = torch.from_numpy(batch["inputs"]["frame_mask"])
        out.append(torch.softmax(model(x, m), dim=1).numpy())
    return np.concatenate(out, axis=0)
