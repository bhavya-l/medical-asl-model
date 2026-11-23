"""Change how fast a landmark clip plays by resampling its frames.

A speed of 2.0 plays the sign twice as fast, so the clip has about half as many
frames. A speed of 0.5 plays it at half speed with about twice as many frames.
The new frames keep the original sampling interval, which is what a faster or
slower signer recorded at the same frame rate would look like.

Coordinates are linearly interpolated only where the point is usable in both
neighbouring source frames. Otherwise the nearest source frame is copied,
including its masks, so missing points stay missing and are never invented.
Every result passes ``loader.validate_arrays``.
"""
import numpy as np

from .config import GROUPS


def change_speed(inputs, speed):
    """Return a new arrays dict for ``inputs`` played at ``speed`` times normal speed."""
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be a positive number")
    t = len(inputs["x"])
    if t == 1 or speed == 1:
        return {key: value.copy() for key, value in inputs.items()}
    new_t = max(1, int(round((t - 1) / speed))) + 1

    position = np.linspace(0.0, t - 1, new_t)
    lo = np.floor(position).astype(np.int64)
    hi = np.minimum(lo + 1, t - 1)
    weight = (position - lo).astype(np.float32)
    nearest = np.where(weight < 0.5, lo, hi)

    mask = inputs["landmark_mask"]
    both = mask[lo] & mask[hi]
    x = np.where(both[..., None],
                 (1 - weight)[:, None, None] * inputs["x"][lo] + weight[:, None, None] * inputs["x"][hi],
                 inputs["x"][nearest]).astype(np.float32)
    # Usable if interpolated from two usable neighbours, or copied from a usable
    # nearest frame. A point usable only in the farther neighbour stays missing.
    landmark_mask = both | mask[nearest]
    x[~landmark_mask] = 0

    start_time = float(inputs["time_s"][0])
    duration = (float(inputs["time_s"][-1]) - start_time) / speed
    return {
        "x": x,
        "landmark_mask": landmark_mask,
        "group_mask": np.stack([landmark_mask[:, a:b].any(axis=1) for _, a, b in GROUPS], axis=1),
        # Every usable point is usable in the nearest frame too, so its group was detected there.
        "detected_group_mask": inputs["detected_group_mask"][nearest].copy(),
        "frame_valid": inputs["frame_valid"][nearest].copy(),
        "normalization_valid": inputs["normalization_valid"][nearest].copy(),
        "frame_index": np.arange(new_t, dtype=np.int32),
        "time_s": start_time + np.linspace(0.0, duration, new_t),
    }


def random_speed(rng, low, high):
    """Draw a speed log-uniformly from [low, high], so 0.8x and 1.25x are equally likely."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))
