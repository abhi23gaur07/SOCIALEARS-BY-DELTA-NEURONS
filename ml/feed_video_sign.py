r"""
Extract real 204-dim MediaPipe features from an ISL sign video (original + mirrored),
filter/trim to active signing frames, save into ml/data/isolated/ for GPU training,
and register a real MediaPipe prototype in ml/vocab/builtin_prototypes.json.

Usage:
  ml\.venv\Scripts\python.exe ml\feed_video_sign.py --video "<path>" --gloss PAIN --sentence "I have pain." --start-sec 2.5 --end-sec 5.3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from extract_features import MediaPipeTasksExtractor


def extract_video_window(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    mirror: bool = False,
    target_fps: float = 24.0,
    max_wrist_y: float | None = None,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(start_sec * src_fps))
    end_f = min(total_frames - 1, int(end_sec * src_fps)) if end_sec > 0 else total_frames - 1
    step = max(1, int(round(src_fps / target_fps)))

    extractor = MediaPipeTasksExtractor()
    feats = []
    active_feats = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        cur = start_f
        ts_idx = 0
        while cur <= end_f:
            ok, frame = cap.read()
            if not ok:
                break
            if (cur - start_f) % step == 0:
                if mirror:
                    frame = cv2.flip(frame, 1)
                ts_ms = int(ts_idx * (1000.0 / target_fps))
                feat, lh, rh = extractor.process_bgr_frame(frame, ts_ms)
                feats.append(feat)
                # Keep frames where hands are detected AND (if max_wrist_y set) at least one wrist is raised
                min_wy = min(float(feat[16]), float(feat[19]))
                wrist_ok = (max_wrist_y is None) or (min_wy <= max_wrist_y)
                if (lh is not None or rh is not None) and wrist_ok:
                    active_feats.append(feat)
                ts_idx += 1
            cur += 1
    finally:
        cap.release()
        extractor.close()

    chosen = active_feats if len(active_feats) >= 6 else feats
    if not chosen:
        return np.zeros((1, 204), dtype=np.float32)
    return np.stack(chosen, axis=0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--gloss", required=True)
    parser.add_argument("--sentence", default="")
    parser.add_argument("--modality", default="STATEMENT")
    parser.add_argument("--signer", default="user_ref_01")
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--end-sec", type=float, default=0.0)
    parser.add_argument("--max-wrist-y", type=float, default=None, help="Keep only frames with wrist y <= threshold (e.g. 0.4 for face/upper signs)")
    parser.add_argument("--out-data", type=Path, default=Path("ml/data/isolated"))
    parser.add_argument("--proto-file", type=Path, default=Path("ml/vocab/builtin_prototypes.json"))
    args = parser.parse_args()

    gloss = args.gloss.strip().upper()
    sentence = args.sentence.strip() or f"{gloss.replace('_', ' ').lower()}."

    seq_orig = extract_video_window(args.video, args.start_sec, args.end_sec, mirror=False, max_wrist_y=args.max_wrist_y)
    seq_flip = extract_video_window(args.video, args.start_sec, args.end_sec, mirror=True, max_wrist_y=args.max_wrist_y)

    print(f"[FeedVideo] {gloss} original active frames: {seq_orig.shape}")
    print(f"[FeedVideo] {gloss} mirrored active frames: {seq_flip.shape}")

    save_dir = args.out_data / args.signer / gloss
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"{gloss.lower()}_vid_orig.npy", seq_orig)
    np.save(save_dir / f"{gloss.lower()}_vid_flip.npy", seq_flip)

    protos = []
    if args.proto_file.exists():
        with open(args.proto_file, "r", encoding="utf-8") as f:
            protos = json.load(f)

    def three_phases(arr: np.ndarray) -> list[list[float]]:
        chunks = np.array_split(arr, 3, axis=0)
        return [np.mean(c, axis=0).tolist() for c in chunks if len(c) > 0]

    finger_motion_energy = float(np.mean(np.linalg.norm(seq_orig[:, 178:204], axis=1)))

    protos = [p for p in protos if p.get("gloss") != gloss]
    protos.append(
        {
            "gloss": gloss,
            "sentence": sentence,
            "modality": args.modality,
            "centroid": np.mean(seq_orig, axis=0).tolist(),
            "centroid_mirrored": np.mean(seq_flip, axis=0).tolist(),
            "phases": three_phases(seq_orig),
            "phases_mirrored": three_phases(seq_flip),
            "requires_motion": finger_motion_energy > 0.08,
            "source": "real_user_video_mediapipe",
        }
    )

    args.proto_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.proto_file, "w", encoding="utf-8") as f:
        json.dump(protos, f, indent=2)

    print(f"[FeedVideo] Saved real MediaPipe prototype for '{gloss}' -> {args.proto_file}")


if __name__ == "__main__":
    main()
