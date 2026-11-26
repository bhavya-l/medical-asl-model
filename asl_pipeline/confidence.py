"""Apply a validation-fitted confidence cutoff to a saved TCN."""
from pathlib import Path

import numpy as np

from .common import ROOT, read_json
from .loader import Example, validate_arrays
from .temporal_model import load_checkpoint, predict_logits


def temperature_scores(logits, temperature):
    """Convert raw model scores to probabilities at a positive temperature."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    logits = np.asarray(logits, dtype=np.float64)
    scaled = (logits - logits.max(axis=1, keepdims=True)) / temperature
    weights = np.exp(scaled)
    return weights / weights.sum(axis=1, keepdims=True)


class ConfidencePredictor:
    """Load the selected checkpoint once and decide whether to suggest a sign."""

    def __init__(self, settings_path=ROOT / "runs/confidence/settings.json"):
        settings = read_json(settings_path)
        self.checkpoint_path = (ROOT / Path(settings["checkpoint"])).resolve()
        self.temperature = float(settings["temperature"])
        self.threshold = float(settings["threshold"])
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Temperature must be positive and finite")
        if not 0 <= self.threshold <= 1:
            raise ValueError("Confidence threshold must be between 0 and 1")
        self.model, self.checkpoint = load_checkpoint(self.checkpoint_path)

    def score_examples(self, examples):
        logits = predict_logits(self.model, self.checkpoint["channels"], examples)
        return temperature_scores(logits, self.temperature)

    def decision(self, scores, inputs):
        if not inputs["landmark_mask"].any():
            return {"sign": None, "confidence": 0.0, "accepted": False}
        label = int(scores.argmax())
        confidence = float(scores[label])
        return {"sign": self.checkpoint["label_order"][label], "confidence": confidence,
                "accepted": confidence >= self.threshold}

    def predict_clip(self, inputs):
        """Score one clip in the project's normalized landmark format."""
        validate_arrays(inputs)
        scores = self.score_examples([Example(inputs=inputs, label=-1, metadata={})])[0]
        return self.decision(scores, inputs)
