"""Landmark groups, point indices, and detector settings."""

POSE = [0, 11, 12, 13, 14, 15, 16, 23, 24]
FACE_MOUTH = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
              291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FACE_EYES = [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]
FACE_BROWS = [70, 105, 107, 66, 336, 296, 334, 300]
FACE = FACE_MOUTH + FACE_EYES + FACE_BROWS
GROUPS = [("left_hand", 0, 21), ("right_hand", 21, 42),
          ("body", 42, 51), ("face", 51, 91)]
J = 91
SETTINGS = {
    "target_fps": 15.0,
    "model_complexity": 1, "static_image_mode": False, "smooth_landmarks": True,
    "enable_segmentation": False, "refine_face_landmarks": False,
    "min_detection_confidence": 0.5, "min_tracking_confidence": 0.5,
    "pose_visibility_min": 0.5, "min_shoulder_width_px": 10.0,
    "max_detection_image_side_px": 1280,
    "normalization": "per_frame_shoulder_midpoint_and_width_in_pixels",
    "missing": "zero_with_false_masks_no_imputation", "augmentation": "none",
    "left_right": "anatomical_from_holistic_no_flip",
    "timing": "decoded_frame_index_divided_by_container_nominal_fps",
}
