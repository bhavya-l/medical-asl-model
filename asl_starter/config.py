"""Define the labels, landmark order, and settings for this schema version."""
import hashlib
import json

SCHEMA_VERSION = "1.0.0"
LABELS = [
    ("ACCIDENT", "B_02_059"), ("BLEED", "J_03_075"), ("BLOOD", "C_01_087"),
    ("BREATHE", "D_03_051"), ("BURN", "J_02_037"), ("CHOKE", "G_01_079"),
    ("COUGH", "C_02_071"), ("CUT", "E_02_046"), ("DIZZY", "H_02_102"),
    ("HEADACHE", "B_01_027"), ("HELP", "D_01_042"), ("HOSPITAL1", "B_02_026"),
    ("MEDICINE", "C_03_040"), ("NOSEBLEED", "K_01_092"), ("PAIN", "C_03_033"),
    ("SICK", "B_01_072"), ("STOMACH", "C_03_054"), ("VOMIT", "D_02_072"),
    ("DOCTOR1", "A_03_020"), ("NURSE", "C_03_065"),
]
HAND_NAMES = ["wrist", "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
              "index_mcp", "index_pip", "index_dip", "index_tip",
              "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
              "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
              "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip"]
POSE = [0, 11, 12, 13, 14, 15, 16, 23, 24]
POSE_NAMES = ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip"]
FACE_MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
              291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_EYES = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
FACE_BROWS = [70, 105, 107, 66, 336, 296, 334, 300]
FACE = FACE_MOUTH + FACE_EYES + FACE_BROWS
GROUPS = [("left_hand", 0, 21), ("right_hand", 21, 42),
          ("body", 42, 51), ("face", 51, 91)]
J = 91
SETTINGS = {
    "schema_version": SCHEMA_VERSION, "target_fps": 15.0,
    "model_complexity": 1, "static_image_mode": False, "smooth_landmarks": True,
    "enable_segmentation": False, "refine_face_landmarks": False,
    "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5,
    "pose_visibility_min": 0.5, "min_shoulder_width_px": 10.0,
    "max_detection_image_side_px": 1280,
    "normalization": "per_frame_shoulder_midpoint_and_width_in_pixels_v1",
    "missing": "zero_with_false_masks_no_imputation", "augmentation": "none",
    "left_right": "anatomical_from_holistic_no_flip",
    "timing": "decoded_frame_index_divided_by_container_nominal_fps",
}


def settings_hash():
    return hashlib.sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()


def vocabulary():
    return {"schema_version": SCHEMA_VERSION, "prediction_score_axis": "label_id ascending, 0..19",
            "labels": [{"label_id": i, "gloss": g, "asl_lex_code": c}
                       for i, (g, c) in enumerate(LABELS)]}


def schema():
    points = []
    for group, start, end in GROUPS:
        ids = list(range(21)) if "hand" in group else POSE if group == "body" else FACE
        names = HAND_NAMES if "hand" in group else POSE_NAMES if group == "body" else [f"face_mesh_{i}" for i in FACE]
        points.extend({"index": start + i, "group": group, "mediapipe_index": k, "name": n}
                      for i, (k, n) in enumerate(zip(ids, names)))
    return {"schema_version": SCHEMA_VERSION, "coordinates": ["x", "y"],
            "landmark_count": J, "landmarks": points,
            "groups": [{"name": g, "start_inclusive": a, "end_exclusive": b} for g, a, b in GROUPS],
            "arrays": {"x": {"shape": ["T", J, 2], "dtype": "float32"},
                       "landmark_mask": {"shape": ["T", J], "dtype": "bool"},
                       "group_mask": {"shape": ["T", 4], "dtype": "bool"},
                       "detected_group_mask": {"shape": ["T", 4], "dtype": "bool"},
                       "frame_valid": {"shape": ["T"], "dtype": "bool"},
                       "normalization_valid": {"shape": ["T"], "dtype": "bool"},
                       "frame_index": {"shape": ["T"], "dtype": "int32"},
                       "time_s": {"shape": ["T"], "dtype": "float64"}},
            "settings": SETTINGS, "settings_sha256": settings_hash(),
            "model_input_allowlist": ["x", "landmark_mask", "group_mask", "frame_valid"],
            "temporal_channels": 277,
            "svm_summary": {"bins": 4, "per_landmark": ["mean_x", "mean_y", "std_x", "std_y",
                                                          "mean_velocity_x", "mean_velocity_y", "observed_fraction"],
                            "dimension": 2548, "flatten_order": "bin, landmark, statistic"}}
