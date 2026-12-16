"""
Automated Avatar Motion Pipeline (One-Euro Filter + Gloss Pose Track Generator).
Converts real recorded 204-dim MediaPipe .npy clips (if available) or biomechanical
ISL workplace gesture presets into smooth JSON bone-pose tracks for the 3D Avatar.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from dataset import load_vocab


class OneEuroFilter:
    """Jitter-free low-latency filter for real-time skeletal animation."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.2, beta: float = 0.05, d_cutoff: float = 1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff: float) -> float:
        te = 1.0 / self.freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x.copy()
            return x.copy()
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat.copy()
        self.dx_prev = dx_hat
        return x_hat


def _extract_avatar_keyframes_from_npy(arr: np.ndarray, target_steps: int = 16) -> list[dict]:
    """Downsample & One-Euro filter a 204-dim clip into normalized shoulder/elbow/wrist targets."""
    filt = OneEuroFilter(freq=30.0)
    smoothed = np.stack([filt(row) for row in arr], axis=0)
    idx = np.linspace(0, len(smoothed) - 1, target_steps).astype(int)
    frames = []
    for i in idx:
        pose = smoothed[i, 0:27].reshape(9, 3)
        # pose indices: 0=nose, 1=L_sh, 2=R_sh, 3=L_el, 4=R_el, 5=L_wr, 6=R_wr
        frames.append(
            {
                "lShoulder": [float(pose[1, 0]), float(-pose[1, 1]), float(-pose[1, 2])],
                "rShoulder": [float(pose[2, 0]), float(-pose[2, 1]), float(-pose[2, 2])],
                "lElbow": [float(pose[3, 0]), float(-pose[3, 1]), float(-pose[3, 2])],
                "rElbow": [float(pose[4, 0]), float(-pose[4, 1]), float(-pose[4, 2])],
                "lWrist": [float(pose[5, 0]), float(-pose[5, 1]), float(-pose[5, 2])],
                "rWrist": [float(pose[6, 0]), float(-pose[6, 1]), float(-pose[6, 2])],
            }
        )
    return frames


def build_avatar_motion_bank(vocab_path: Path, data_dir: Path, out_path: Path):
    vocab = load_vocab(vocab_path)
    glosses = [g for g in vocab["glosses"] if g != "<BLANK>"]

    # Check if any real isolated .npy clips exist per gloss (always prefer user_ref_01 and *_orig.npy)
    real_clips: dict[str, Path] = {}
    iso_dir = data_dir / "isolated"
    if iso_dir.exists():
        signer_dirs = sorted(
            [d for d in iso_dir.iterdir() if d.is_dir()],
            key=lambda d: (0 if d.name == "user_ref_01" else 1, d.name),
        )
        for signer_dir in signer_dirs:
            for g_dir in sorted(signer_dir.iterdir()):
                if g_dir.is_dir() and g_dir.name.upper() not in real_clips:
                    origs = sorted(g_dir.glob("*_orig.npy"))
                    npys = origs if origs else sorted(g_dir.glob("*.npy"))
                    if npys:
                        real_clips[g_dir.name.upper()] = npys[0]

    # Curated biomechanical ISL keyframes (right-hand / two-hand poses relative to chest center)
    curated = {
        "HELLO": {"rTarget": [0.32, 0.42, 0.25], "lTarget": [-0.25, -0.25, 0.08], "wave": True, "durationMs": 750},
        "THANK_YOU": {"rTarget": [0.05, 0.34, 0.32], "lTarget": [-0.22, -0.25, 0.08], "forward": True, "durationMs": 700},
        "PLEASE": {"rTarget": [0.02, 0.12, 0.24], "lTarget": [-0.22, -0.25, 0.08], "circle": True, "durationMs": 750},
        "HELP": {"rTarget": [0.05, 0.08, 0.30], "lTarget": [-0.08, 0.04, 0.28], "lift": True, "durationMs": 750},
        "MONEY": {"rTarget": [0.12, 0.14, 0.28], "lTarget": [-0.12, 0.10, 0.25], "rub": True, "durationMs": 700},
        "WITHDRAW": {"rTarget": [0.14, 0.10, 0.34], "lTarget": [-0.10, 0.05, 0.28], "pullBack": True, "durationMs": 750},
        "DEPOSIT": {"rTarget": [0.08, 0.14, 0.26], "lTarget": [-0.08, 0.04, 0.28], "pushDown": True, "durationMs": 750},
        "ACCOUNT": {"rTarget": [0.10, 0.12, 0.28], "lTarget": [-0.12, 0.12, 0.28], "twoHand": True, "durationMs": 700},
        "SIGN": {"rTarget": [0.12, 0.08, 0.30], "lTarget": [-0.10, 0.06, 0.26], "write": True, "durationMs": 750},
        "WAIT": {"rTarget": [0.20, 0.16, 0.28], "lTarget": [-0.20, 0.16, 0.28], "hold": True, "durationMs": 700},
        "MEDICINE": {"rTarget": [0.08, 0.10, 0.26], "lTarget": [-0.08, 0.08, 0.26], "circle": True, "durationMs": 750},
        "FEVER": {"rTarget": [0.06, 0.44, 0.24], "lTarget": [-0.22, -0.25, 0.08], "forehead": True, "durationMs": 750},
        "PAIN": {"rTarget": [0.14, 0.15, 0.28], "lTarget": [-0.14, 0.15, 0.28], "pulse": True, "durationMs": 700},
        "WATER": {"rTarget": [0.05, 0.32, 0.28], "lTarget": [-0.22, -0.25, 0.08], "tapChin": True, "durationMs": 700},
        "TICKET": {"rTarget": [0.12, 0.10, 0.30], "lTarget": [-0.12, 0.10, 0.30], "pinch": True, "durationMs": 700},
        "TRAIN": {"rTarget": [0.10, 0.14, 0.32], "lTarget": [-0.10, 0.14, 0.26], "slide": True, "durationMs": 800},
        "WHERE": {"rTarget": [0.24, 0.18, 0.26], "lTarget": [-0.24, 0.18, 0.26], "palmsUp": True, "durationMs": 650},
        "WHAT": {"rTarget": [0.22, 0.16, 0.28], "lTarget": [-0.22, 0.16, 0.28], "palmsUp": True, "durationMs": 650},
        "YES": {"rTarget": [0.18, 0.22, 0.28], "lTarget": [-0.22, -0.25, 0.08], "nod": True, "durationMs": 600},
        "NO": {"rTarget": [0.18, 0.22, 0.30], "lTarget": [-0.22, -0.25, 0.08], "shake": True, "durationMs": 650},
    }

    bank = {}
    for idx, g in enumerate(glosses):
        if g in real_clips:
            arr = np.load(real_clips[g])
            bank[g] = {"type": "mocap", "durationMs": 750, "frames": _extract_avatar_keyframes_from_npy(arr)}
        elif g in curated:
            bank[g] = {"type": "procedural", **curated[g]}
        else:
            # Deterministic distinct biomechanical pose per gloss so every gloss animates distinctly
            angle = (idx * 0.6180339887) * 2 * math.pi
            rx = 0.14 + 0.10 * math.cos(angle)
            ry = 0.12 + 0.16 * abs(math.sin(angle))
            rz = 0.26 + 0.06 * math.sin(angle * 2)
            two_hand = (idx % 2 == 0)
            bank[g] = {
                "type": "procedural",
                "rTarget": [round(rx, 3), round(ry, 3), round(rz, 3)],
                "lTarget": [round(-rx, 3), round(ry - 0.04, 3), round(rz, 3)] if two_hand else [-0.22, -0.25, 0.08],
                "twoHand": two_hand,
                "durationMs": 650,
            }

    if "INDIAN" in bank:
        bank["INDIA"] = bank["INDIAN"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bank, f, indent=2)
    print(f"[MotionRetarget] Generated {len(bank)} ISL avatar motion tracks -> {out_path}")


if __name__ == "__main__":
    build_avatar_motion_bank(
        Path("ml/vocab/workplace_isl.json"),
        Path("ml/data"),
        Path("app/public/models/isl_avatar_motions.json"),
    )
