"""
Bake official ISL motion clips (real MediaPipe .npy videos + workplace ISL gestures)
directly into a single self-contained animated GLB file (`app/public/models/isl_girl_animated.glb`)
with per-gloss GLTF AnimationClips played via Three.js AnimationMixer + crossFadeTo().
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any
import numpy as np

from dataset import load_vocab
from motion_retarget import OneEuroFilter


# ---------------------------- Quaternion & Vector Math ----------------------------
def v_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a - b


def v_norm(a: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)


def q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def q_inv(q: np.ndarray) -> np.ndarray:
    n2 = float(np.dot(q, q))
    if n2 < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64) / n2


def q_norm(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / n


def q_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    qvec = np.array([x, y, z], dtype=np.float64)
    uv = np.cross(qvec, v)
    uuv = np.cross(qvec, uv)
    return v + 2.0 * (w * uv + uuv)


def q_from_unit_vectors(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = v_norm(u)
    v = v_norm(v)
    r = float(np.dot(u, v)) + 1.0
    if r < 1e-6:
        if abs(u[0]) > abs(u[2]):
            q = np.array([-u[1], u[0], 0.0, 0.0], dtype=np.float64)
        else:
            q = np.array([0.0, -u[2], u[1], 0.0], dtype=np.float64)
        return q_norm(q)
    c = np.cross(u, v)
    return q_norm(np.array([c[0], c[1], c[2], r], dtype=np.float64))


def q_from_euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return q_norm(
        np.array(
            [
                sx * cy * cz + cx * sy * sz,
                cx * sy * cz - sx * cy * sz,
                cx * cy * sz + sx * sy * cz,
                cx * cy * cz - sx * sy * sz,
            ],
            dtype=np.float64,
        )
    )


# ---------------------------- GLB Skeleton Helpers ----------------------------
class GlbRig:
    def __init__(self, glb_path: Path):
        raw = glb_path.read_bytes()
        magic, ver, total_len = struct.unpack("<III", raw[:12])
        if magic != 0x46546C67:
            raise ValueError("Invalid GLB file")
        json_len, json_type = struct.unpack("<II", raw[12:20])
        self.gltf: dict[str, Any] = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
        bin_offset = 20 + json_len
        bin_len, bin_type = struct.unpack("<II", raw[bin_offset : bin_offset + 8])
        self.bin_data = bytearray(raw[bin_offset + 8 : bin_offset + 8 + bin_len])

        self.nodes = self.gltf["nodes"]
        self.parent: dict[int, int] = {}
        for i, n in enumerate(self.nodes):
            for c in n.get("children", []):
                self.parent[c] = i
        self.by_name = {n["name"]: i for i, n in enumerate(self.nodes) if "name" in n}

        self.rest_t = [np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for n in self.nodes]
        self.rest_r = [q_norm(np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)) for n in self.nodes]

        # Precompute bind-pose world positions & quaternions
        self.bind_world_t: dict[int, np.ndarray] = {}
        self.bind_world_r: dict[int, np.ndarray] = {}
        for i in range(len(self.nodes)):
            self._compute_bind_world(i)

        self.r_len1 = float(np.linalg.norm(self.bind_world_t[self.by_name["RightForeArm"]] - self.bind_world_t[self.by_name["RightArm"]]))
        self.r_len2 = float(np.linalg.norm(self.bind_world_t[self.by_name["RightHand"]] - self.bind_world_t[self.by_name["RightForeArm"]]))
        self.l_len1 = float(np.linalg.norm(self.bind_world_t[self.by_name["LeftForeArm"]] - self.bind_world_t[self.by_name["LeftArm"]]))
        self.l_len2 = float(np.linalg.norm(self.bind_world_t[self.by_name["LeftHand"]] - self.bind_world_t[self.by_name["LeftForeArm"]]))

    def _compute_bind_world(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        if idx in self.bind_world_t:
            return self.bind_world_t[idx], self.bind_world_r[idx]
        t = self.rest_t[idx]
        r = self.rest_r[idx]
        if idx in self.parent:
            pt, pr = self._compute_bind_world(self.parent[idx])
            wt = pt + q_rot_vec(pr, t)
            wr = q_mul(pr, r)
        else:
            wt, wr = t.copy(), r.copy()
        self.bind_world_t[idx] = wt
        self.bind_world_r[idx] = wr
        return wt, wr

    def solve_arm_ik(
        self,
        prefix: str,
        side: int,
        target_wrist: np.ndarray,
        wrist_euler: tuple[float, float, float] = (0.14, 0.0, 0.0),
    ) -> dict[str, np.ndarray]:
        arm_idx = self.by_name[f"{prefix}Arm"]
        fore_idx = self.by_name[f"{prefix}ForeArm"]
        hand_idx = self.by_name[f"{prefix}Hand"]
        parent_idx = self.parent[arm_idx]

        S = self.bind_world_t[arm_idx]
        p_fore_bind = self.bind_world_t[fore_idx]
        p_hand_bind = self.bind_world_t[hand_idx]
        L1 = self.r_len1 if prefix == "Right" else self.l_len1
        L2 = self.r_len2 if prefix == "Right" else self.l_len2

        to_t = target_wrist - S
        d_raw = float(np.linalg.norm(to_t))
        d = min(max(d_raw, 0.14), max(0.18, L1 + L2 - 0.02))
        u = v_norm(to_t)
        clamped_target = S + u * d

        pole = v_norm(np.array([side * 0.65, -0.78, -0.18], dtype=np.float64))
        pole = pole - u * float(np.dot(pole, u))
        if np.linalg.norm(pole) < 1e-4:
            pole = np.array([float(side), -1.0, 0.0], dtype=np.float64)
        pole = v_norm(pole)

        a = (L1 * L1 - L2 * L2 + d * d) / (2.0 * d)
        h = math.sqrt(max(0.0, L1 * L1 - a * a))
        E = S + u * a + pole * h

        # Rotate Arm in world space from bind direction -> (E - S)
        cur_arm_dir = v_norm(p_fore_bind - S)
        des_arm_dir = v_norm(E - S)
        delta1 = q_from_unit_vectors(cur_arm_dir, des_arm_dir)
        arm_world_q_new = q_mul(delta1, self.bind_world_r[arm_idx])
        parent_world_q = self.bind_world_r[parent_idx]
        arm_local_q = q_norm(q_mul(q_inv(parent_world_q), arm_world_q_new))

        # Recompute ForeArm world pos & quat under solved Arm
        fore_world_pos_after_arm = S + q_rot_vec(arm_world_q_new, self.rest_t[fore_idx])
        fore_world_q_after_arm = q_mul(arm_world_q_new, self.rest_r[fore_idx])
        hand_world_pos_after_arm = fore_world_pos_after_arm + q_rot_vec(fore_world_q_after_arm, self.rest_t[hand_idx])

        cur_fore_dir = v_norm(hand_world_pos_after_arm - fore_world_pos_after_arm)
        des_fore_dir = v_norm(clamped_target - fore_world_pos_after_arm)
        delta2 = q_from_unit_vectors(cur_fore_dir, des_fore_dir)
        fore_world_q_new = q_mul(delta2, fore_world_q_after_arm)
        fore_local_q = q_norm(q_mul(q_inv(arm_world_q_new), fore_world_q_new))

        hand_local_q = q_norm(q_mul(self.rest_r[hand_idx], q_from_euler_xyz(*wrist_euler)))

        return {
            f"{prefix}Arm": arm_local_q,
            f"{prefix}ForeArm": fore_local_q,
            f"{prefix}Hand": hand_local_q,
        }

    def finger_quats(self, prefix: str, side: int, curls: dict[str, float]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for fname in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            curl = float(curls.get(fname, 0.2))
            for seg in ("1", "2", "3"):
                bname = f"{prefix}Hand{fname}{seg}"
                if bname not in self.by_name:
                    continue
                idx = self.by_name[bname]
                if fname == "Thumb":
                    rot = q_from_euler_xyz(curl * 0.45, 0.0, side * curl * 0.35)
                else:
                    rot = q_from_euler_xyz(curl * 0.85, 0.0, 0.0)
                out[bname] = q_norm(q_mul(self.rest_r[idx], rot))
        return out


# ---------------------------- Hand Curl from MediaPipe 21-pts ----------------------------
def curls_from_mediapipe_hand(hand_flat: np.ndarray) -> dict[str, float]:
    """Extract per-finger curl radians [0.05..1.15] from normalized 21x3 hand landmarks."""
    pts = hand_flat.reshape(21, 3)
    if float(np.linalg.norm(pts)) < 1e-4:
        return {"Thumb": 0.15, "Index": 0.25, "Middle": 0.25, "Ring": 0.25, "Pinky": 0.25}

    wrist = pts[0]
    specs = {
        "Thumb": (1, 2, 4),
        "Index": (5, 6, 8),
        "Middle": (9, 10, 12),
        "Ring": (13, 14, 16),
        "Pinky": (17, 18, 20),
    }
    curls: dict[str, float] = {}
    for fname, (mcp, pip, tip) in specs.items():
        v1 = v_norm(pts[pip] - pts[mcp])
        v2 = v_norm(pts[tip] - pts[pip])
        # Fall back to wrist->mcp vs mcp->tip curvature
        v0 = v_norm(pts[mcp] - wrist)
        v3 = v_norm(pts[tip] - pts[mcp])
        dot = float(np.clip(0.5 * np.dot(v1, v2) + 0.5 * np.dot(v0, v3), -1.0, 1.0))
        angle = math.acos(dot)  # 0 = straight, ~2.2 = curled fist
        curls[fname] = float(np.clip(angle * 0.68, 0.06, 1.12))
    return curls


# ---------------------------- Motion Synthesis ----------------------------
REST_R = np.array([-0.22, 1.05, 0.14], dtype=np.float64)
REST_L = np.array([0.22, 1.05, 0.14], dtype=np.float64)


def map_procedural_target(p: list[float]) -> np.ndarray:
    return np.array(
        [
            float(np.clip(-p[0] * 0.88, -0.36, 0.36)),
            float(np.clip(p[1] * 0.62 + 1.24, 1.03, 1.62)),
            float(np.clip(p[2] * 0.85, 0.10, 0.35)),
        ],
        dtype=np.float64,
    )


def build_clip_samples_from_npy(rig: GlbRig, arr: np.ndarray, gloss: str) -> tuple[list[float], dict[str, list[np.ndarray]]]:
    filt = OneEuroFilter(freq=30.0)
    smoothed = np.stack([filt(row) for row in arr], axis=0)
    steps = 16
    indices = np.linspace(0, len(smoothed) - 1, steps).astype(int)
    duration = 0.85
    times = [round(duration * k / (steps - 1), 4) for k in range(steps)]

    tracks: dict[str, list[np.ndarray]] = {}
    def push(name: str, q: np.ndarray):
        tracks.setdefault(name, []).append(q)

    head_idx = rig.by_name["Head"]
    head_rest = rig.rest_r[head_idx]

    for k, fi in enumerate(indices):
        row = smoothed[fi]
        u = k / max(1, steps - 1)
        pose = row[0:27].reshape(9, 3)
        # pose[5] = L_wr, pose[6] = R_wr (unmirrored MediaPipe: R_wr.x < 0, y negative up -> negate y/z)
        l_wr = np.array([pose[5, 0], -pose[5, 1], -pose[5, 2]], dtype=np.float64)
        r_wr = np.array([pose[6, 0], -pose[6, 1], -pose[6, 2]], dtype=np.float64)

        if gloss in ("INDIAN", "INDIA"):
            # Center-forehead tilak touch (matches reference video 4.2s-5.45s)
            ramp = math.sin(min(1.0, u / 0.28) * math.pi * 0.5) if u < 0.28 else 1.0
            tap_y = -0.035 * math.sin(max(0.0, u - 0.28) * math.pi * 2.5)
            target_r = REST_R + (np.array([-0.025, 1.615 + tap_y, 0.145], dtype=np.float64) - REST_R) * ramp
            target_l = REST_L.copy()
            r_euler = (0.28, -0.35, 0.10)
            l_euler = (-0.04, 0.0, 0.0)
            r_curls = {"Thumb": 0.14, "Index": 0.85, "Middle": 0.90, "Ring": 0.92, "Pinky": 0.95}
            l_curls = {"Thumb": 0.18, "Index": 0.25, "Middle": 0.28, "Ring": 0.30, "Pinky": 0.32}
        elif gloss == "STOMACH":
            # Flat open left palm over center abdomen with gentle circular rub (matches reference video 2.65s-4.05s)
            ramp = math.sin(min(1.0, u / 0.28) * math.pi * 0.5) if u < 0.28 else 1.0
            rub_x = 0.03 * math.cos(u * math.pi * 2.0)
            rub_y = 0.022 * math.sin(u * math.pi * 2.0)
            target_l = REST_L + (np.array([0.02 + rub_x, 1.18 + rub_y, 0.21], dtype=np.float64) - REST_L) * ramp
            target_r = REST_R.copy()
            r_euler = (-0.04, 0.0, 0.0)
            l_euler = (0.10, -0.35, -0.15)
            r_curls = {"Thumb": 0.18, "Index": 0.25, "Middle": 0.28, "Ring": 0.30, "Pinky": 0.32}
            l_curls = {"Thumb": 0.12, "Index": 0.10, "Middle": 0.10, "Ring": 0.12, "Pinky": 0.14}
        else:
            target_r = np.array(
                [
                    float(np.clip(r_wr[0] * 0.30, -0.35, 0.18)),
                    float(np.clip(r_wr[1] * 0.18 + 1.42, 1.03, 1.62)),
                    float(np.clip(abs(r_wr[2]) * 0.08 + 0.16, 0.15, 0.34)),
                ],
                dtype=np.float64,
            )
            target_l = np.array(
                [
                    float(np.clip(l_wr[0] * 0.30, -0.18, 0.35)),
                    float(np.clip(l_wr[1] * 0.18 + 1.42, 1.03, 1.62)),
                    float(np.clip(abs(l_wr[2]) * 0.08 + 0.16, 0.15, 0.34)),
                ],
                dtype=np.float64,
            )
            wave_z = math.sin(u * math.pi * 4.0) * 0.38 if gloss == "HELLO" else 0.0
            r_euler = (0.14, 0.0, wave_z)
            l_euler = (0.14, 0.0, 0.0)
            l_curls = curls_from_mediapipe_hand(row[27:90])
            r_curls = curls_from_mediapipe_hand(row[90:153])

        for bname, q in rig.solve_arm_ik("Right", -1, target_r, r_euler).items():
            push(bname, q)
        for bname, q in rig.solve_arm_ik("Left", 1, target_l, l_euler).items():
            push(bname, q)
        for bname, q in rig.finger_quats("Right", -1, r_curls).items():
            push(bname, q)
        for bname, q in rig.finger_quats("Left", 1, l_curls).items():
            push(bname, q)

        pitch = float(np.clip(row[175] * 0.45, -0.22, 0.22))
        yaw = float(np.clip(row[176] * 0.45, -0.25, 0.25))
        push("Head", q_norm(q_mul(head_rest, q_from_euler_xyz(pitch, yaw, 0.0))))

    return times, tracks


def build_clip_samples_procedural(rig: GlbRig, spec: dict[str, Any], gloss: str) -> tuple[list[float], dict[str, list[np.ndarray]]]:
    steps = 8
    duration = float(spec.get("durationMs", 700)) / 1000.0
    times = [round(duration * k / (steps - 1), 4) for k in range(steps)]
    base_r = map_procedural_target(spec["rTarget"])
    base_l = map_procedural_target(spec["lTarget"])

    tracks: dict[str, list[np.ndarray]] = {}
    def push(name: str, q: np.ndarray):
        tracks.setdefault(name, []).append(q)

    head_idx = rig.by_name["Head"]
    head_rest = rig.rest_r[head_idx]

    r_curls = {"Thumb": 0.14, "Index": 0.16, "Middle": 0.16, "Ring": 0.18, "Pinky": 0.20}
    l_curls = {"Thumb": 0.18, "Index": 0.22, "Middle": 0.22, "Ring": 0.24, "Pinky": 0.25}
    if gloss in ("NO", "STOP", "ZERO"):
        r_curls = {"Thumb": 0.45, "Index": 0.90, "Middle": 0.90, "Ring": 0.90, "Pinky": 0.90}
    elif gloss in ("ONE", "WHO", "WHERE", "PIN"):
        r_curls = {"Thumb": 0.40, "Index": 0.08, "Middle": 0.90, "Ring": 0.90, "Pinky": 0.90}
    elif gloss in ("TWO",):
        r_curls = {"Thumb": 0.40, "Index": 0.08, "Middle": 0.08, "Ring": 0.90, "Pinky": 0.90}
    elif gloss in ("THREE",):
        r_curls = {"Thumb": 0.40, "Index": 0.08, "Middle": 0.08, "Ring": 0.08, "Pinky": 0.90}

    for k in range(steps):
        u = k / (steps - 1)
        # Smooth ease-in-hold-out envelope
        ramp = math.sin(min(1.0, u / 0.25) * math.pi * 0.5) if u < 0.25 else 1.0
        tr = REST_R + (base_r - REST_R) * ramp
        tl = REST_L + (base_l - REST_L) * ramp

        if spec.get("circle"):
            tr = tr + np.array([math.cos(u * math.pi * 2) * 0.045, math.sin(u * math.pi * 2) * 0.045, 0.0])
        if spec.get("pulse"):
            tr = tr + np.array([0.0, math.sin(u * math.pi * 4) * 0.03, 0.0])
        if spec.get("slide"):
            tr = tr + np.array([0.0, 0.0, math.sin(u * math.pi * 2) * 0.05])

        wave_z = math.sin(u * math.pi * 4) * 0.35 if spec.get("wave") else 0.0
        wrist_x = -0.22 if spec.get("palmsUp") else 0.16

        for bname, q in rig.solve_arm_ik("Right", -1, tr, (wrist_x, 0.0, wave_z)).items():
            push(bname, q)
        for bname, q in rig.solve_arm_ik("Left", 1, tl, (wrist_x, 0.0, 0.0)).items():
            push(bname, q)
        for bname, q in rig.finger_quats("Right", -1, r_curls).items():
            push(bname, q)
        for bname, q in rig.finger_quats("Left", 1, l_curls).items():
            push(bname, q)

        pitch = math.sin(u * math.pi * 4) * 0.14 if spec.get("nod") else 0.0
        yaw = math.sin(u * math.pi * 4) * 0.20 if spec.get("shake") else 0.0
        push("Head", q_norm(q_mul(head_rest, q_from_euler_xyz(pitch, yaw, 0.0))))

    return times, tracks


# ---------------------------- GLB Binary Writer ----------------------------
def _align4(buf: bytearray, pad_byte: int):
    while len(buf) % 4 != 0:
        buf.append(pad_byte)


def append_accessor(
    rig: GlbRig,
    arr: np.ndarray,
    acc_type: str,
    comp_type: int = 5126,
    minmax: bool = False,
) -> int:
    _align4(rig.bin_data, 0)
    offset = len(rig.bin_data)
    raw = arr.astype(np.float32).tobytes()
    rig.bin_data.extend(raw)

    bv_idx = len(rig.gltf["bufferViews"])
    rig.gltf["bufferViews"].append(
        {
            "buffer": 0,
            "byteOffset": offset,
            "byteLength": len(raw),
        }
    )

    acc: dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": comp_type,
        "count": int(arr.shape[0]),
        "type": acc_type,
    }
    if minmax and arr.ndim == 1:
        acc["min"] = [float(np.min(arr))]
        acc["max"] = [float(np.max(arr))]

    acc_idx = len(rig.gltf["accessors"])
    rig.gltf["accessors"].append(acc)
    return acc_idx


def bake_all_animations(
    base_glb: Path,
    vocab_path: Path,
    motion_json_path: Path,
    data_dir: Path,
    out_glb: Path,
):
    rig = GlbRig(base_glb)
    vocab = load_vocab(vocab_path)
    glosses = [g for g in vocab["glosses"] if g != "<BLANK>"]
    motion_bank = json.loads(motion_json_path.read_text(encoding="utf-8"))

    # Locate real clips (always prefer user_ref_01 and *_orig.npy over *_flip.npy / other signers)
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

    rig.gltf["animations"] = []

    # Add a smooth 2.4s looping IDLE clip (relaxed waist-rest pose with gentle breathing)
    idle_steps = 12
    idle_dur = 2.4
    idle_times = [round(idle_dur * k / (idle_steps - 1), 4) for k in range(idle_steps)]
    idle_tracks: dict[str, list[np.ndarray]] = {}
    head_idx = rig.by_name["Head"]
    head_rest = rig.rest_r[head_idx]
    for k in range(idle_steps):
        u = k / (idle_steps - 1)
        breath = math.sin(u * math.pi * 2.0) * 0.012
        for bname, q in rig.solve_arm_ik("Right", -1, REST_R + np.array([0.0, breath, 0.0]), (-0.04, 0.0, 0.0)).items():
            idle_tracks.setdefault(bname, []).append(q)
        for bname, q in rig.solve_arm_ik("Left", 1, REST_L + np.array([0.0, breath, 0.0]), (-0.04, 0.0, 0.0)).items():
            idle_tracks.setdefault(bname, []).append(q)
        relaxed = {"Thumb": 0.16, "Index": 0.24, "Middle": 0.28, "Ring": 0.30, "Pinky": 0.32}
        for bname, q in rig.finger_quats("Right", -1, relaxed).items():
            idle_tracks.setdefault(bname, []).append(q)
        for bname, q in rig.finger_quats("Left", 1, relaxed).items():
            idle_tracks.setdefault(bname, []).append(q)
        idle_tracks.setdefault("Head", []).append(q_norm(q_mul(head_rest, q_from_euler_xyz(math.sin(u * math.pi * 2.0) * 0.025, 0.0, 0.0))))

    idle_time_acc = append_accessor(rig, np.array(idle_times, dtype=np.float32), "SCALAR", minmax=True)
    idle_samplers = []
    idle_channels = []
    for bone_name, q_list in idle_tracks.items():
        if bone_name not in rig.by_name:
            continue
        out_acc = append_accessor(rig, np.stack(q_list, axis=0).astype(np.float32), "VEC4")
        s_idx = len(idle_samplers)
        idle_samplers.append({"input": idle_time_acc, "interpolation": "LINEAR", "output": out_acc})
        idle_channels.append({"sampler": s_idx, "target": {"node": rig.by_name[bone_name], "path": "rotation"}})
    rig.gltf["animations"].append({"name": "IDLE", "samplers": idle_samplers, "channels": idle_channels})

    all_names = list(glosses)
    if "INDIAN" in motion_bank and "INDIA" not in all_names:
        all_names.append("INDIA")

    for idx, gloss in enumerate(all_names):
        real_key = "INDIAN" if gloss == "INDIA" and "INDIAN" in real_clips else gloss
        if real_key in real_clips:
            arr = np.load(real_clips[real_key])
            times, tracks = build_clip_samples_from_npy(rig, arr, gloss)
        else:
            spec = motion_bank.get(gloss)
            if not spec or "rTarget" not in spec:
                angle = (idx * 0.6180339887) * 2 * math.pi
                spec = {
                    "rTarget": [round(0.14 + 0.10 * math.cos(angle), 3), round(0.12 + 0.16 * abs(math.sin(angle)), 3), 0.28],
                    "lTarget": [-0.22, -0.25, 0.08],
                    "durationMs": 650,
                }
            times, tracks = build_clip_samples_procedural(rig, spec, gloss)

        time_acc = append_accessor(rig, np.array(times, dtype=np.float32), "SCALAR", minmax=True)
        samplers = []
        channels = []
        for bone_name, q_list in tracks.items():
            if bone_name not in rig.by_name:
                continue
            q_arr = np.stack(q_list, axis=0).astype(np.float32)
            out_acc = append_accessor(rig, q_arr, "VEC4")
            samp_idx = len(samplers)
            samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": out_acc})
            channels.append({"sampler": samp_idx, "target": {"node": rig.by_name[bone_name], "path": "rotation"}})

        rig.gltf["animations"].append({"name": gloss, "samplers": samplers, "channels": channels})

    _align4(rig.bin_data, 0)
    rig.gltf["buffers"][0]["byteLength"] = len(rig.bin_data)

    json_bytes = bytearray(json.dumps(rig.gltf, separators=(",", ":")).encode("utf-8"))
    _align4(json_bytes, 0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(rig.bin_data)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(rig.bin_data), 0x004E4942))
    out.extend(rig.bin_data)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_glb.write_bytes(bytes(out))
    print(f"[BakeGLB] Baked {len(rig.gltf['animations'])} AnimationClips -> {out_glb} ({len(out)/1024/1024:.2f} MB)")


if __name__ == "__main__":
    base = Path("app/public/models/isl_girl_avatar.glb")
    if not base.exists():
        base = Path("app/public/models/isl_girl_animated.glb")
    bake_all_animations(
        base,
        Path("ml/vocab/workplace_isl.json"),
        Path("app/public/models/isl_avatar_motions.json"),
        Path("ml/data"),
        Path("app/public/models/isl_girl_animated.glb"),
    )
