"""
Batch Video-to-204-Dim Feature Importer for Public ISL Datasets (INCLUDE / INCLUDE-50 / ISL-CSLTR / Custom MP4s).
Expected folder layout:
  raw_videos/<GLOSS>/<signer_or_clip>.mp4   (or raw_videos/<signer_id>/<GLOSS>/<clip>.mp4)
Outputs:
  ml/data/isolated/<signer_id>/<GLOSS>/<clip>.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from tqdm import tqdm

from dataset import load_vocab
from extract_features import extract_video_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with raw MP4/AVI ISL clips")
    parser.add_argument("--vocab", type=Path, default=Path("ml/vocab/workplace_isl.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/isolated"))
    args = parser.parse_args()

    vocab = load_vocab(args.vocab)
    valid_glosses = {g.upper() for g in vocab["glosses"] if g != "<BLANK>"}

    videos = list(args.raw_dir.rglob("*.mp4")) + list(args.raw_dir.rglob("*.avi")) + list(args.raw_dir.rglob("*.mov"))
    if not videos:
        raise SystemExit(f"No video files found in {args.raw_dir}")

    converted = 0
    for vid in tqdm(videos, desc="Extracting 204-dim MediaPipe features"):
        rel_parts = vid.relative_to(args.raw_dir).parts
        # Detect layout: <signer>/<GLOSS>/clip.mp4 vs <GLOSS>/clip.mp4
        if len(rel_parts) >= 3:
            signer_id = rel_parts[0]
            gloss = rel_parts[1].upper()
        elif len(rel_parts) == 2:
            gloss = rel_parts[0].upper()
            # Infer signer ID prefix if named like s01_clip.mp4
            signer_id = vid.stem.split("_")[0] if "_" in vid.stem else "public_signer_01"
        else:
            continue

        if gloss not in valid_glosses:
            continue

        out_folder = args.out_dir / signer_id / gloss
        out_folder.mkdir(parents=True, exist_ok=True)
        out_file = out_folder / f"{vid.stem}.npy"
        if out_file.exists():
            continue

        arr = extract_video_features(str(vid))
        if arr.shape[0] >= 6:
            np.save(out_file, arr)
            converted += 1

    print(f"[Importer] Extracted {converted} clips -> {args.out_dir}")


if __name__ == "__main__":
    main()
