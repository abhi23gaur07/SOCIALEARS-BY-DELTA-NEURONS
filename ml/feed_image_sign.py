"""
Extract real 204-dim MediaPipe features from a reference ISL photo (or folder of photos),
save into ml/data/isolated/ for GPU training, and register a real MediaPipe prototype
in ml/vocab/builtin_prototypes.json so the offline PWA recognizes the sign immediately.

Usage:
  ml\.venv\Scripts\python.exe ml\feed_image_sign.py --image "<path>" --gloss INDIAN --sentence "I am Indian."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from extract_features import MediaPipeTasksExtractor


def extract_from_image(img_bgr: np.ndarray, frames: int = 24) -> tuple[np.ndarray, bool, bool]:
    extractor = MediaPipeTasksExtractor()
    seq = []
    has_hand = False
    has_pose = False
    try:
        for i in range(frames):
            feat, lh, rh = extractor.process_bgr_frame(img_bgr, i * 40)
            if lh is not None or rh is not None:
                has_hand = True
            if np.any(feat[:27] != 0):
                has_pose = True
            seq.append(feat)
    finally:
        extractor.close()
    return np.stack(seq, axis=0).astype(np.float32), has_pose, has_hand


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--gloss", required=True)
    parser.add_argument("--sentence", default="")
    parser.add_argument("--modality", default="STATEMENT")
    parser.add_argument("--signer", default="user_ref_01")
    parser.add_argument("--out-data", type=Path, default=Path("ml/data/isolated"))
    parser.add_argument("--proto-file", type=Path, default=Path("ml/vocab/builtin_prototypes.json"))
    args = parser.parse_args()

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"Failed to read image: {args.image}")

    gloss = args.gloss.strip().upper()
    sentence = args.sentence.strip() or f"{gloss.replace('_', ' ').lower()}."

    seq_orig, has_pose, has_hand = extract_from_image(img)
    seq_flip, _, has_hand_flip = extract_from_image(cv2.flip(img, 1))

    print(f"[FeedSign] {gloss} original: shape={seq_orig.shape}, pose={has_pose}, hand={has_hand}")
    print(f"[FeedSign] {gloss} mirrored: shape={seq_flip.shape}, hand={has_hand_flip}")

    # Save to ml/data/isolated/<signer>/<GLOSS>/ for PyTorch GPU training
    save_dir = args.out_data / args.signer / gloss
    save_dir.mkdir(parents=True, exist_ok=True)
    np.save(save_dir / f"{gloss.lower()}_orig.npy", seq_orig)
    np.save(save_dir / f"{gloss.lower()}_flip.npy", seq_flip)

    # Also save into builtin_prototypes.json (both orig & mirrored centroids)
    protos = []
    if args.proto_file.exists():
        with open(args.proto_file, "r", encoding="utf-8") as f:
            protos = json.load(f)

    protos = [p for p in protos if p.get("gloss") != gloss]
    protos.append(
        {
            "gloss": gloss,
            "sentence": sentence,
            "modality": args.modality,
            "centroid": np.mean(seq_orig, axis=0).tolist(),
            "centroid_mirrored": np.mean(seq_flip, axis=0).tolist(),
            "requires_motion": False,
            "source": "real_user_image_mediapipe",
        }
    )

    args.proto_file.parent.mkdir(parents=True, exist_ok=True)
    with open(args.proto_file, "w", encoding="utf-8") as f:
        json.dump(protos, f, indent=2)

    print(f"[FeedSign] Saved real MediaPipe prototype for '{gloss}' -> {args.proto_file}")


if __name__ == "__main__":
    main()
