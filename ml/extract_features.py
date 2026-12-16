"""
Exact 204-dimensional ISL Feature Extractor per frame:
  1. Upper-Body Pose (27 dims): 9 joints (nose, L/R shoulder, L/R elbow, L/R wrist, L/R hip)
     centered at mid-shoulder and normalized by shoulder width.
  2. Hand Shapes (126 dims): 21 landmarks x 3 per hand (left + right), centered at each wrist
     and normalized by palm length (wrist to middle_mcp).
  3. Spatial Contact Distances (10 dims): Euclidean distances from both wrists (5 each)
     to nose, chin, forehead, chest, and opposite wrist (normalized by shoulder width).
  4. Facial Grammar / NMMs (15 dims): 12 MediaPipe Face Blendshapes + 3 head rotation angles
     (pitch, yaw, roll) normalized to [-1, 1] / [0, 1].
  5. Motion Velocity (26 dims): Frame-to-frame (dx, dy) of L/R wrists, L/R elbows,
     and 9 key fingertips/thumbs (13 points * 2 = 26 dims).
Total = 27 + 126 + 10 + 15 + 26 = 204 dims.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional
import numpy as np

POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24]
NMM_BLENDSHAPES = [
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "jawOpen",
    "mouthPucker",
    "mouthFrownLeft",
    "mouthFrownRight",
    "cheekPuff",
]
HAND_TIP_INDICES = [4, 8, 12, 16, 20]


def _rotation_matrix_to_euler(mat: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(mat[0, 0] ** 2 + mat[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(mat[2, 1], mat[2, 2])
        yaw = math.atan2(-mat[2, 0], sy)
        roll = math.atan2(mat[1, 0], mat[0, 0])
    else:
        pitch = math.atan2(-mat[1, 2], mat[1, 1])
        yaw = math.atan2(-mat[2, 0], sy)
        roll = 0.0
    return (pitch / math.pi, yaw / math.pi, roll / math.pi)


def extract_frame_features(
    pose_landmarks: Optional[np.ndarray],
    left_hand_landmarks: Optional[np.ndarray],
    right_hand_landmarks: Optional[np.ndarray],
    face_blendshapes: Optional[dict[str, float]] = None,
    face_transform_matrix: Optional[np.ndarray] = None,
    face_landmarks: Optional[np.ndarray] = None,
    prev_velocity_points: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    feat = np.zeros(204, dtype=np.float32)

    if pose_landmarks is not None and len(pose_landmarks) >= 25:
        l_sh = pose_landmarks[11]
        r_sh = pose_landmarks[12]
        mid_sh = 0.5 * (l_sh + r_sh)
        sh_width = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
        sh_width = max(sh_width, 1e-4)
        pose_pts = (pose_landmarks[POSE_INDICES] - mid_sh) / sh_width
        feat[0:27] = pose_pts.reshape(-1)
    else:
        mid_sh = np.array([0.5, 0.5, 0.0], dtype=np.float32)
        sh_width = 0.25

    for hand_idx, hand in enumerate((left_hand_landmarks, right_hand_landmarks)):
        offset = 27 + hand_idx * 63
        if hand is not None and len(hand) == 21:
            wrist = hand[0]
            mid_mcp = hand[9]
            palm_len = max(float(np.linalg.norm(mid_mcp[:2] - wrist[:2])), 1e-4)
            norm_hand = (hand - wrist) / palm_len
            feat[offset : offset + 63] = norm_hand.reshape(-1)

    if pose_landmarks is not None and len(pose_landmarks) >= 17:
        nose = pose_landmarks[0]
        l_wr = left_hand_landmarks[0] if (left_hand_landmarks is not None and len(left_hand_landmarks) == 21) else pose_landmarks[15]
        r_wr = right_hand_landmarks[0] if (right_hand_landmarks is not None and len(right_hand_landmarks) == 21) else pose_landmarks[16]
        chest = mid_sh
        if face_landmarks is not None and len(face_landmarks) >= 153:
            forehead = face_landmarks[10]
            chin = face_landmarks[152]
        else:
            forehead = nose + np.array([0.0, -0.06 * sh_width / 0.25, 0.0], dtype=np.float32)
            chin = nose + np.array([0.0, 0.06 * sh_width / 0.25, 0.0], dtype=np.float32)

        dists = [
            np.linalg.norm(l_wr[:2] - nose[:2]) / sh_width,
            np.linalg.norm(l_wr[:2] - chin[:2]) / sh_width,
            np.linalg.norm(l_wr[:2] - forehead[:2]) / sh_width,
            np.linalg.norm(l_wr[:2] - chest[:2]) / sh_width,
            np.linalg.norm(l_wr[:2] - r_wr[:2]) / sh_width,
            np.linalg.norm(r_wr[:2] - nose[:2]) / sh_width,
            np.linalg.norm(r_wr[:2] - chin[:2]) / sh_width,
            np.linalg.norm(r_wr[:2] - forehead[:2]) / sh_width,
            np.linalg.norm(r_wr[:2] - chest[:2]) / sh_width,
            np.linalg.norm(r_wr[:2] - l_wr[:2]) / sh_width,
        ]
        feat[153:163] = np.clip(np.array(dists, dtype=np.float32), 0.0, 5.0)

    if face_blendshapes is not None:
        for i, name in enumerate(NMM_BLENDSHAPES):
            feat[163 + i] = float(face_blendshapes.get(name, 0.0))
    if face_transform_matrix is not None and face_transform_matrix.shape[0] >= 3:
        pitch, yaw, roll = _rotation_matrix_to_euler(face_transform_matrix[:3, :3])
        feat[175] = pitch
        feat[176] = yaw
        feat[177] = roll

    vel_pts = np.zeros((13, 2), dtype=np.float32)
    if pose_landmarks is not None and len(pose_landmarks) >= 17:
        vel_pts[0] = (pose_landmarks[13, :2] - mid_sh[:2]) / sh_width
        vel_pts[1] = (pose_landmarks[14, :2] - mid_sh[:2]) / sh_width
        vel_pts[2] = (pose_landmarks[15, :2] - mid_sh[:2]) / sh_width
        vel_pts[3] = (pose_landmarks[16, :2] - mid_sh[:2]) / sh_width
    if left_hand_landmarks is not None and len(left_hand_landmarks) == 21:
        for idx, tip in enumerate(HAND_TIP_INDICES):
            vel_pts[4 + idx] = (left_hand_landmarks[tip, :2] - mid_sh[:2]) / sh_width
    if right_hand_landmarks is not None and len(right_hand_landmarks) == 21:
        for idx, tip in enumerate([4, 8, 12, 20]):
            vel_pts[9 + idx] = (right_hand_landmarks[tip, :2] - mid_sh[:2]) / sh_width

    if prev_velocity_points is not None:
        feat[178:204] = np.clip((vel_pts - prev_velocity_points).reshape(-1), -2.0, 2.0)

    return feat, vel_pts


class MediaPipeTasksExtractor:
    """Identical MediaPipe Tasks pipeline to the offline browser PWA (zero train-serve skew)."""

    def __init__(self, models_dir: Path = Path("app/public/mediapipe")):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self.pose = mp_vision.PoseLandmarker.create_from_options(
            mp_vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "pose_landmarker_lite.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_poses=1,
            )
        )
        self.hands = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "hand_landmarker.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
            )
        )
        self.face = mp_vision.FaceLandmarker.create_from_options(
            mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(models_dir / "face_landmarker.task")),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )
        self.prev_vel: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.prev_vel = None

    def process_bgr_frame(self, bgr_frame: np.ndarray, timestamp_ms: int) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        import cv2

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        p_res = self.pose.detect_for_video(mp_img, timestamp_ms)
        h_res = self.hands.detect_for_video(mp_img, timestamp_ms)
        f_res = self.face.detect_for_video(mp_img, timestamp_ms)

        pose = (
            np.array([[lm.x, lm.y, lm.z] for lm in p_res.pose_landmarks[0]], dtype=np.float32)
            if p_res.pose_landmarks
            else None
        )

        lh, rh = None, None
        if h_res.hand_landmarks and h_res.handedness:
            for lms, cats in zip(h_res.hand_landmarks, h_res.handedness):
                arr = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
                if cats[0].category_name == "Left":
                    lh = arr
                else:
                    rh = arr

        face = (
            np.array([[lm.x, lm.y, lm.z] for lm in f_res.face_landmarks[0]], dtype=np.float32)
            if f_res.face_landmarks
            else None
        )
        blend = (
            {b.category_name: b.score for b in f_res.face_blendshapes[0]}
            if f_res.face_blendshapes
            else None
        )
        fmat = (
            np.array(f_res.facial_transformation_matrixes[0], dtype=np.float32)
            if f_res.facial_transformation_matrixes
            else None
        )

        feat, self.prev_vel = extract_frame_features(pose, lh, rh, blend, fmat, face, self.prev_vel)
        return feat, lh, rh

    def close(self) -> None:
        self.pose.close()
        self.hands.close()
        self.face.close()


def extract_video_features(video_path: str, max_frames: int = 240, models_dir: Path = Path("app/public/mediapipe")) -> np.ndarray:
    import cv2

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    extractor = MediaPipeTasksExtractor(models_dir=models_dir)
    frames_feat = []
    idx = 0
    try:
        while len(frames_feat) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            ts_ms = int((idx * 1000.0) / fps)
            feat, _, _ = extractor.process_bgr_frame(frame, ts_ms)
            frames_feat.append(feat)
            idx += 1
    finally:
        cap.release()
        extractor.close()

    if not frames_feat:
        return np.zeros((1, 204), dtype=np.float32)
    return np.stack(frames_feat, axis=0)
