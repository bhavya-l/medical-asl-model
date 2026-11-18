"""Use MediaPipe Holistic to turn videos into normalized landmarks and masks."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path

from .common import ROOT, read_csv, write_json
from .config import FACE, GROUPS, J, POSE, SETTINGS
from .prepare import MANIFEST, VIDEOS
from .vocabulary import validate_manifest


def extract_one(row, videos, output):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import cv2
    import mediapipe as mp
    import numpy as np
    cv2.setNumThreads(1)
    path = videos / row["video_file"]
    sample_id = row["sample_id"]
    target = output / "inputs" / (sample_id + ".npz")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError("Video cannot be opened: " + row["video_file"])
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid nominal video FPS or dimensions")
    settings = SETTINGS
    step = max(1.0, fps / settings["target_fps"])
    raw_frames, masks, observed, indices = [], [], [], []
    detection_options = {k: settings[k] for k in ("static_image_mode", "model_complexity", "smooth_landmarks",
                         "enable_segmentation", "refine_face_landmarks", "min_detection_confidence", "min_tracking_confidence")}
    frame_number, sampled_n, actual_width, actual_height = 0, 0, width, height
    with mp.solutions.holistic.Holistic(**detection_options) as detector:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            # Pick the decoded frame closest to each sample time. Keep every frame below 15 fps.
            export_frame = frame_number == int(np.floor(sampled_n * step + 0.5))
            if not export_frame:
                frame_number += 1
                continue
            actual_height, actual_width = bgr.shape[:2]
            factor = min(1.0, settings["max_detection_image_side_px"] / max(actual_width, actual_height))
            image = cv2.resize(bgr, (round(actual_width * factor), round(actual_height * factor))) if factor < 1 else bgr
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = detector.process(rgb)
            raw = np.zeros((J, 2), dtype=np.float32)
            mask = np.zeros(J, dtype=bool)
            obs = np.zeros(4, dtype=bool)
            for group_index, (group, a, b) in enumerate(GROUPS):
                landmarks = getattr(result, {"left_hand": "left_hand_landmarks", "right_hand": "right_hand_landmarks",
                                            "body": "pose_landmarks", "face": "face_landmarks"}[group])
                if landmarks is None:
                    continue
                obs[group_index] = True
                selected = list(range(21)) if "hand" in group else POSE if group == "body" else FACE
                for j, k in enumerate(selected):
                    point = landmarks.landmark[k]
                    valid = np.isfinite([point.x, point.y]).all() and 0 <= point.x <= 1 and 0 <= point.y <= 1
                    if group == "body":
                        valid = valid and point.visibility >= settings["pose_visibility_min"]
                    if valid:
                        raw[a + j] = point.x, point.y
                        mask[a + j] = True
            raw_frames.append(raw)
            masks.append(mask)
            observed.append(obs)
            indices.append(frame_number)
            sampled_n += 1
            frame_number += 1
    cap.release()
    if not raw_frames:
        raise RuntimeError("No decodable sampled frames")
    raw = np.stack(raw_frames)
    raw_mask = np.stack(masks)
    detected = np.stack(observed)
    pixels = raw * np.array([actual_width, actual_height], dtype=np.float32)
    # These are the shoulder positions in our array, from MediaPipe pose points 11 and 12.
    left, right = 43, 44
    origin = (pixels[:, left] + pixels[:, right]) / 2
    scale = np.linalg.norm(pixels[:, left] - pixels[:, right], axis=1)
    norm_valid = raw_mask[:, left] & raw_mask[:, right] & (scale >= settings["min_shoulder_width_px"])
    norm_valid &= np.isfinite(scale)
    landmark_mask = raw_mask & norm_valid[:, None]
    x = np.zeros_like(raw, dtype=np.float32)
    x[norm_valid] = (pixels[norm_valid] - origin[norm_valid, None, :]) / scale[norm_valid, None, None]
    x[~landmark_mask] = 0
    if not np.isfinite(x).all():
        raise RuntimeError("Nonfinite normalized inputs")
    group_mask = np.stack([landmark_mask[:, a:b].any(axis=1) for _, a, b in GROUPS], axis=1)
    frame_index = np.array(indices, dtype=np.int32)
    time_s = frame_index.astype(np.float64) / fps
    frame_valid = np.ones(len(x), dtype=bool)
    np.savez_compressed(target, x=x, landmark_mask=landmark_mask, group_mask=group_mask,
                        detected_group_mask=detected, frame_valid=frame_valid,
                        normalization_valid=norm_valid, frame_index=frame_index, time_s=time_s)
    return {"sample_id": sample_id, "label_id": int(row["label_id"]), "gloss": row["gloss"],
            "asl_lex_code": row["asl_lex_code"], "split": row["split"], "signer_id": row["signer_id"],
            "video_file": row["video_file"],
            "input_file": f"inputs/{sample_id}.npz", "length": len(x),
            "nominal_fps": fps, "width": actual_width, "height": actual_height}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--videos", type=Path, default=VIDEOS)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "landmarks")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    reserved = (ROOT / "dataset").resolve()
    output = args.output.resolve()
    if output.is_relative_to(reserved):
        p.error("Choose an output folder outside the bundled dataset")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        p.error(f"Choose an empty output folder: {output}")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        p.error("workers and limit must be positive")
    rows = read_csv(args.manifest)
    validate_manifest(rows)
    rows = rows[:args.limit]
    (output / "inputs").mkdir(parents=True, exist_ok=True)

    samples = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(extract_one, row, args.videos, output): row for row in rows}
        for i, task in enumerate(as_completed(tasks), 1):
            row = tasks[task]
            try:
                samples.append(task.result())
            except Exception as exc:
                raise RuntimeError(f"Extraction failed for {row['video_file']}: {exc}") from exc
            print(f"Extracted {i}/{len(rows)}: {row['gloss']}", flush=True)

    samples.sort(key=lambda clip: (clip["label_id"], clip["sample_id"]))
    write_json(output / "index.json", {"samples": samples})
    print(f"Saved {len(samples)} clips to {output}")


if __name__ == "__main__":
    main()
