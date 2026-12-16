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


import json as _json
import struct as _struct

INCLUDE_ALIASES = {
    "THANKYOU": "THANK_YOU",
    "THANKS": "THANK_YOU",
    "THANK": "THANK_YOU",
    "GOOD_MORNING": "MORNING",
    "GOOD_NIGHT": "NIGHT",
    "DO_NOT": "NOT",
    "DON_T": "NOT",
    "TELEPHONE": "PHONE",
    "CELLPHONE": "PHONE",
    "MOBILE": "PHONE",
    "HOUSE": "HOME",
    "ME": "I",
    "RUPEE": "MONEY",
    "RUPEES": "MONEY",
    "CASH": "MONEY",
    "MEDICAL": "MEDICINE",
    "TABLET": "MEDICINE",
    "PILL": "MEDICINE",
    "ALRIGHT": "OK",
    "OKAY": "OK",
    "TICKETS": "TICKET",
    "TRAINS": "TRAIN",
    "DOCTORS": "DOCTOR",
    "HOSPITALS": "HOSPITAL",
}


def normalize_gloss_from_folder(folder_name: str) -> str:
    # INCLUDE folders look like "48. Hello" -> "HELLO", "10. Thank you" -> "THANK_YOU"
    cleaned = re.sub(r"^\d+\.\s*", "", folder_name).strip().upper()
    cleaned = re.sub(r"[^A-Z0-9]+", "_", cleaned).strip("_")
    return INCLUDE_ALIASES.get(cleaned, cleaned)


def _read_remote_central_directory(url: str, total_size: int) -> bytes:
    if total_size < 64:
        return b""
    tail_len = min(total_size, 524288)
    start = total_size - tail_len
    r = requests.get(url, headers={"Range": f"bytes={start}-{total_size - 1}"}, timeout=60)
    if r.status_code not in (200, 206):
        return b""
    buf = r.content
    eocd = buf.rfind(b"PK\x05\x06")
    if eocd == -1 or eocd + 22 > len(buf):
        return b""
    cd_size, cd_offset = _struct.unpack("<II", buf[eocd + 12 : eocd + 20])
    if cd_offset >= start and (cd_offset - start + cd_size) <= len(buf):
        return buf[cd_offset - start : cd_offset - start + cd_size]
    r2 = requests.get(url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}, timeout=60)
    if r2.status_code not in (200, 206):
        return b""
    return r2.content


def _iter_remote_cd_entries(cd: bytes):
    pos = 0
    while pos + 46 <= len(cd) and cd[pos : pos + 4] == b"PK\x01\x02":
        compress_type = _struct.unpack("<H", cd[pos + 10 : pos + 12])[0]
        comp_size, uncomp_size = _struct.unpack("<II", cd[pos + 20 : pos + 28])
        fn_len, ex_len, cm_len = _struct.unpack("<HHH", cd[pos + 28 : pos + 34])
        local_offset = _struct.unpack("<I", cd[pos + 42 : pos + 46])[0]
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="ignore")
        pos += 46 + fn_len + ex_len + cm_len
        yield name, compress_type, comp_size, uncomp_size, local_offset


def inspect_remote_zip_glosses(url: str, total_size: int) -> set[str]:
    """Fetch only the ZIP central directory via HTTP Range to list sign folders without downloading gigabytes."""
    cd = _read_remote_central_directory(url, total_size)
    glosses: set[str] = set()
    for name, _, _, _, _ in _iter_remote_cd_entries(cd):
        if name.lower().endswith((".mov", ".mp4")):
            g = normalize_gloss_from_folder(Path(name).parent.name)
            if g:
                glosses.add(g)
    return glosses


def download_matching_entries_via_range(
    url: str,
    total_size: int,
    extract_dir: Path,
    vocab_glosses: set[str],
    max_clips_per_sign: int,
) -> list[str]:
    """Fetch only matching video files concurrently from remote ZIP over HTTP Range."""
    import concurrent.futures
    import threading
    import zlib

    cd = _read_remote_central_directory(url, total_size)
    by_gloss: dict[str, list[tuple[str, int, int, int, int]]] = {}
    for entry in _iter_remote_cd_entries(cd):
        name = entry[0]
        if name.endswith("/") or not name.lower().endswith((".mov", ".mp4")):
            continue
        g = normalize_gloss_from_folder(Path(name).parent.name)
        if not g or (vocab_glosses and g not in vocab_glosses):
            continue
        by_gloss.setdefault(g, []).append(entry)

    tasks: list[tuple[str, str, int, int, int]] = []
    kept_glosses: list[str] = []
    for g, entries in sorted(by_gloss.items()):
        selected = sorted(entries, key=lambda e: e[0])[:max_clips_per_sign]
        for name, comp_type, comp_size, _, local_offset in selected:
            tasks.append((g, name, comp_type, comp_size, local_offset))
        kept_glosses.append(g)

    tls = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(tls, "session", None)
        if sess is None:
            sess = requests.Session()
            tls.session = sess
        return sess

    def _fetch_one(task: tuple[str, str, int, int, int]) -> str:
        _, name, comp_type, comp_size, local_offset = task
        dest = extract_dir / name
        if dest.exists() and dest.stat().st_size > 1024:
            return f"cached:{name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        sess = _get_session()
        hdr_r = sess.get(url, headers={"Range": f"bytes={local_offset}-{local_offset + 29}"}, timeout=60)
        hdr_r.raise_for_status()
        l_fn_len, l_ex_len = _struct.unpack("<HH", hdr_r.content[26:30])
        data_start = local_offset + 30 + l_fn_len + l_ex_len
        data_end = data_start + comp_size - 1
        body_r = sess.get(url, headers={"Range": f"bytes={data_start}-{data_end}"}, timeout=180)
        body_r.raise_for_status()
        payload = body_r.content
        if comp_type == 8:
            payload = zlib.decompress(payload, -zlib.MAX_WBITS)
        elif comp_type != 0:
            raise RuntimeError(f"Unsupported zip compression {comp_type} for {name}")
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        tmp_dest.write_bytes(payload)
        tmp_dest.replace(dest)
        return name

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for _ in pool.map(_fetch_one, tasks):
            pass
    return kept_glosses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--inspect", action="store_true", help="Inspect vocab overlap across Zenodo zips using HTTP Range")
    parser.add_argument("--fast-range", action="store_true", help="Download only matching videos via HTTP Range instead of full zip")
    parser.add_argument("--auto-matching", action="store_true", help="Automatically select all Zenodo zips with workplace vocab matches")
    parser.add_argument("--vocab", type=Path, default=Path("ml/vocab/workplace_isl.json"))
    parser.add_argument("--zips", nargs="*", default=[])
    parser.add_argument("--max-clips-per-sign", type=int, default=8)
    parser.add_argument("--raw-dir", type=Path, default=Path("ml/raw_include"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/isolated"))
    args = parser.parse_args()

    vocab_glosses: set[str] = set()
    if args.vocab.exists():
        vdata = _json.loads(args.vocab.read_text(encoding="utf-8"))
        vocab_glosses = {g.upper() for g in vdata.get("glosses", []) if g != "<BLANK>"}

    files = fetch_zenodo_files()
    if args.inspect:
        for f in sorted(files, key=lambda x: x["size"]):
            if not f["key"].endswith(".zip"):
                continue
            gset = inspect_remote_zip_glosses(f["links"]["self"], f["size"])
            matches = sorted(gset & vocab_glosses) if vocab_glosses else sorted(gset)
            print(f"{f['key']:36s} | {f['size']/(1024*1024):6.1f} MB | matches={len(matches):2d} {matches[:12]}")
        return

    zip_keys = list(args.zips)
    if args.auto_matching:
        for f in sorted(files, key=lambda x: x["size"]):
            if not f["key"].endswith(".zip"):
                continue
            gset = inspect_remote_zip_glosses(f["links"]["self"], f["size"])
            if gset & vocab_glosses:
                zip_keys.append(f["key"])
        print(f"[INCLUDE] Auto-selected {len(zip_keys)} zips with workplace matches: {zip_keys}")

    if args.list or not zip_keys:
        for f in sorted(files, key=lambda x: x["size"]):
            print(f"{f['key']:36s} | {f['size'] / (1024*1024):7.1f} MB")
        return

    by_key = {f["key"]: f for f in files}
    for key in zip_keys:
        if key not in by_key:
            print(f"[INCLUDE] Skipping unknown key: {key}")
            continue
        extract_dir = args.raw_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        if args.fast_range:
            print(f"[INCLUDE] Fast-Range fetching matching clips from {key}...")
            kept = download_matching_entries_via_range(
                by_key[key]["links"]["self"],
                by_key[key]["size"],
                extract_dir,
                vocab_glosses,
                args.max_clips_per_sign,
            )
            print(f"[INCLUDE] {key}: fetched clips for {kept}")
            continue

        zip_path = args.raw_dir / "zips" / key
        download_file(by_key[key]["links"]["self"], zip_path)

        print(f"[INCLUDE] Extracting matching workplace signs from {key}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members_by_gloss: dict[str, list[zipfile.ZipInfo]] = {}
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith((".mov", ".mp4")):
                    continue
                g = normalize_gloss_from_folder(Path(info.filename).parent.name)
                if not g or (vocab_glosses and g not in vocab_glosses):
                    continue
                members_by_gloss.setdefault(g, []).append(info)
            extracted_files = 0
            for g, infos in sorted(members_by_gloss.items()):
                for info in sorted(infos, key=lambda m: m.filename)[: args.max_clips_per_sign]:
                    zf.extract(info, extract_dir)
                    extracted_files += 1
            print(f"[INCLUDE] {key}: kept {extracted_files} clips across {sorted(members_by_gloss.keys())}")

    # Extract 204-dim features from all discovered matching videos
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
        if not gloss or (vocab_glosses and gloss not in vocab_glosses):
            continue
        cnt = per_gloss_count.get(gloss, 0)
        if cnt >= args.max_clips_per_sign:
            continue

        # Assign signer buckets deterministically across virtual unseen-split signers
        n_buckets = max(1, min(6, args.max_clips_per_sign))
        signer_bucket = f"include_signer_{cnt % n_buckets:02d}"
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
