"""
6 Skeleton-Level Augmentations for Unseen-Signer Generalization:
  1. 3D Viewpoint Rotation (+-15 deg around X/Y/Z on pose & hand 3D coords)
  2. Speed Perturbation / Time Warping (0.75x - 1.30x)
  3. Limb-Ratio Scaling (+-10% per segment group)
  4. Temporal Dropout (randomly drop/interpolate 5-10% of frames)
  5. Gaussian Jitter (sigma=0.005 on spatial coordinates)
  6. Synthetic Continuous Concatenation (stitch isolated clips with 4-6 frame transitions)
"""

from __future__ import annotations

import numpy as np


def _rot_matrix_3d(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def augment_rotation_3d(seq: np.ndarray, rng: np.random.Generator, max_deg: float = 15.0) -> np.ndarray:
    out = seq.copy()
    angles = rng.uniform(-max_deg, max_deg, size=3) * (np.pi / 180.0)
    R = _rot_matrix_3d(float(angles[0]), float(angles[1]), float(angles[2]))
    # Pose: 9x3 (0:27), Left hand: 21x3 (27:90), Right hand: 21x3 (90:153)
    T = out.shape[0]
    out[:, 0:27] = (out[:, 0:27].reshape(T, 9, 3) @ R.T).reshape(T, 27)
    out[:, 27:90] = (out[:, 27:90].reshape(T, 21, 3) @ R.T).reshape(T, 63)
    out[:, 90:153] = (out[:, 90:153].reshape(T, 21, 3) @ R.T).reshape(T, 63)
    return out


def augment_speed_warp(seq: np.ndarray, rng: np.random.Generator, low: float = 0.75, high: float = 1.30) -> np.ndarray:
    T = seq.shape[0]
    if T < 4:
        return seq.copy()
    factor = float(rng.uniform(low, high))
    new_T = max(4, int(round(T / factor)))
    old_t = np.linspace(0, T - 1, T)
    new_t = np.linspace(0, T - 1, new_T)
    out = np.empty((new_T, seq.shape[1]), dtype=np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(new_t, old_t, seq[:, d])
    return out


def augment_limb_scale(seq: np.ndarray, rng: np.random.Generator, max_delta: float = 0.10) -> np.ndarray:
    out = seq.copy()
    pose_scale = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))
    lhand_scale = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))
    rhand_scale = float(rng.uniform(1.0 - max_delta, 1.0 + max_delta))
    out[:, 0:27] *= pose_scale
    out[:, 27:90] *= lhand_scale
    out[:, 90:153] *= rhand_scale
    return out


def augment_temporal_dropout(seq: np.ndarray, rng: np.random.Generator, min_p: float = 0.05, max_p: float = 0.10) -> np.ndarray:
    T = seq.shape[0]
    if T < 8:
        return seq.copy()
    out = seq.copy()
    p = float(rng.uniform(min_p, max_p))
    drop_mask = rng.random(T) < p
    drop_mask[0] = False
    drop_mask[-1] = False
    for t in np.where(drop_mask)[0]:
        out[t] = 0.5 * (out[t - 1] + out[t + 1])
    return out


def augment_gaussian_jitter(seq: np.ndarray, rng: np.random.Generator, sigma: float = 0.005) -> np.ndarray:
    out = seq.copy()
    noise = rng.normal(0.0, sigma, size=(seq.shape[0], 153)).astype(np.float32)
    out[:, :153] += noise
    return out


def augment_webcam_framing(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Simulate close-up vs wide laptop/phone webcam framing so single-hand signs
    (INDIAN, FEVER, COUGH, HELLO, PLEASE, WAIT) and torso signs (STOMACH, PAIN)
    work identically whether the resting arm is visible at the waist or cropped off-screen.
    """
    out = seq.copy()
    # Add slight hip offset noise so model never relies on off-screen hip guesses
    out[:, 21:27] += rng.normal(0.0, 0.06, size=(1, 6)).astype(np.float32)

    if rng.random() > 0.55:
        return out

    mean_l_wy = float(np.mean(out[:, 16]))
    mean_r_wy = float(np.mean(out[:, 19]))

    def _adjust_side(wrist_slice: slice, hand_slice: slice, dist_slice: slice, side_sign: float, mode: str):
        if mode == "crop_offscreen":
            out[:, hand_slice] = 0.0
            wy = float(rng.uniform(2.1, 3.4))
            out[:, wrist_slice] = np.array([side_sign * 0.55, wy, 0.1], dtype=np.float32)
            out[:, dist_slice] = np.clip(wy + rng.uniform(-0.2, 0.4, size=5), 1.8, 4.5).astype(np.float32)
        else:  # bring resting hand comfortably into waist frame
            wy = float(rng.uniform(1.15, 1.55))
            out[:, wrist_slice] = np.array([side_sign * 0.48, wy, 0.05], dtype=np.float32)
            out[:, dist_slice] = np.clip(wy + rng.uniform(-0.15, 0.3, size=5), 0.9, 2.2).astype(np.float32)

    # If left arm is resting noticeably lower than right arm
    if mean_l_wy > 0.70 and mean_l_wy > mean_r_wy + 0.40:
        _adjust_side(slice(15, 18), slice(27, 90), slice(153, 158), 1.0, "crop_offscreen" if rng.random() < 0.6 else "waist")
    # If right arm is resting noticeably lower than left arm
    elif mean_r_wy > 0.70 and mean_r_wy > mean_l_wy + 0.40:
        _adjust_side(slice(18, 21), slice(90, 153), slice(158, 163), -1.0, "crop_offscreen" if rng.random() < 0.6 else "waist")
    return out


def apply_skeleton_augmentations(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = augment_rotation_3d(seq, rng)
    out = augment_speed_warp(out, rng)
    out = augment_limb_scale(out, rng)
    out = augment_temporal_dropout(out, rng)
    out = augment_gaussian_jitter(out, rng)
    out = augment_webcam_framing(out, rng)
    return out


def concatenate_continuous_clips(
    clips: list[np.ndarray],
    transition_frames: int = 5,
) -> np.ndarray:
    """Stitch isolated sign clips together with smooth linear interpolation transitions."""
    if not clips:
        return np.zeros((1, 204), dtype=np.float32)
    parts = [clips[0]]
    for nxt in clips[1:]:
        prev_end = parts[-1][-1]
        nxt_start = nxt[0]
        alphas = np.linspace(0.0, 1.0, transition_frames + 2, dtype=np.float32)[1:-1, None]
        bridge = (1.0 - alphas) * prev_end[None, :] + alphas * nxt_start[None, :]
        parts.append(bridge)
        parts.append(nxt)
    return np.concatenate(parts, axis=0).astype(np.float32)
