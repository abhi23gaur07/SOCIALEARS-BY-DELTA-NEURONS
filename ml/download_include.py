r"""
Fetch real Indian Sign Language (AI4Bharat INCLUDE) dataset files from Zenodo (Record 4010759)
and extract 204-dim MediaPipe features for real-signer training.
Usage:
  ml\.venv\Scripts\python.exe ml\download_include.py --list
  ml\.venv\Scripts\python.exe ml\download_include.py --zips Greetings_1of2.zip Pronouns.zip Days_and_Time_1of3.zip
"""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path
import numpy as np
import requests
from tqdm import tqdm

from extract_features import extract_video_features

ZENODO_API = "https://zenodo.org/api/records/4010759"


def fetch_zenodo_files() -> list[dict]:
    r = requests.get(ZENODO_API, timeout=120)
    r.raise_for_status()
    data = r.json()
    return data.get("files", [])


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"[INCLUDE] Already downloaded: {dest.name}")
        return
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def normalize_gloss_from_folder(folder_name: str) -> str:
    # INCLUDE folders look like "48. Hello" -> "HELLO", "10. Thank you" -> "THANK_YOU"
    cleaned = re.sub(r"^\d+\.\s*", "", folder_name).strip().upper()
    cleaned = re.sub(r"[^A-Z0-9]+", "_", cleaned).strip("_")
    return cleaned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--zips", nargs="*", default=[])
    parser.add_argument("--max-clips-per-sign", type=int, default=12)
    parser.add_argument("--raw-dir", type=Path, default=Path("ml/raw_include"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/isolated"))
    args = parser.parse_args()

    files = fetch_zenodo_files()
    if args.list or not args.zips:
        for f in sorted(files, key=lambda x: x["size"]):
            print(f"{f['key']:36s} | {f['size'] / (1024*1024):7.1f} MB")
        return

    by_key = {f["key"]: f for f in files}
    for key in args.zips:
        if key not in by_key:
            print(f"[INCLUDE] Skipping unknown key: {key}")
            continue
        zip_path = args.raw_dir / "zips" / key
        download_file(by_key[key]["links"]["self"], zip_path)

        extract_dir = args.raw_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"[INCLUDE] Extracting {key}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    # Extract 204-dim features from all discovered videos
    videos = sorted(
        list((args.raw_dir / "extracted").rglob("*.MOV"))
        + list((args.raw_dir / "extracted").rglob("*.mov"))
        + list((args.raw_dir / "extracted").rglob("*.mp4"))
        + list((args.raw_dir / "extracted").rglob("*.MP4"))
    )
    print(f"[INCLUDE] Found {len(videos)} real ISL videos. Extracting 204-dim MediaPipe features...")

    per_gloss_count: dict[str, int] = {}
    extracted_glosses: set[str] = set()
    converted = 0

    for vid in tqdm(videos, desc="Extracting 204-dim landmarks"):
        gloss = normalize_gloss_from_folder(vid.parent.name)
        if not gloss:
            continue
        cnt = per_gloss_count.get(gloss, 0)
        if cnt >= args.max_clips_per_sign:
            continue

        # Assign signer buckets deterministically across 6 virtual signer IDs or filename prefix
        # INCLUDE clips are recorded across multiple signers; MVI_XXXX order rotates signers cleanly
        signer_bucket = f"include_signer_{cnt % 6:02d}"
        out_file = args.out_dir / signer_bucket / gloss / f"{vid.stem}.npy"
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if not out_file.exists():
            arr = extract_video_features(str(vid), max_frames=120)
            if arr.shape[0] < 8:
                continue
            np.save(out_file, arr)
            converted += 1

        per_gloss_count[gloss] = cnt + 1
        extracted_glosses.add(gloss)

    print(f"[INCLUDE] Extracted {converted} real ISL clips across {len(extracted_glosses)} signs -> {args.out_dir}")
    print("[INCLUDE] Signs:", sorted(extracted_glosses))


if __name__ == "__main__":
    main()
