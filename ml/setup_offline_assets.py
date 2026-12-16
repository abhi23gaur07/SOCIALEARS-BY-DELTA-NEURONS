"""
Bundle all MediaPipe & ONNX Runtime Web WASM + .task model assets into app/public/
so the PWA operates 100% offline with zero external CDN requests.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import requests

MEDIAPIPE_MODELS = {
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
}


def copy_selected_files(src: Path, dst: Path, names: tuple[str, ...]) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    count = 0
    if not src.exists():
        print(f"[Assets] Warning: missing {src}")
        return 0
    for name in names:
        f = src / name
        if f.is_file():
            shutil.copy2(f, dst / f.name)
            count += 1
    return count


def main():
    app_dir = Path("app")
    mp_dir = app_dir / "public" / "mediapipe"
    mp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy required MediaPipe WASM files from node_modules (SIMD + non-SIMD fallback)
    mp_wasm_src = app_dir / "node_modules" / "@mediapipe" / "tasks-vision" / "wasm"
    n_mp = copy_selected_files(
        mp_wasm_src,
        mp_dir / "wasm",
        (
            "vision_wasm_internal.js",
            "vision_wasm_internal.wasm",
            "vision_wasm_nosimd_internal.js",
            "vision_wasm_nosimd_internal.wasm",
        ),
    )
    print(f"[Assets] Copied {n_mp} MediaPipe WASM/JS files -> {mp_dir / 'wasm'}")

    # 2. Copy lean ONNX Runtime Web WASM runtime files (no unused WebGPU/JSPI/Asyncify bloat)
    ort_src = app_dir / "node_modules" / "onnxruntime-web" / "dist"
    ort_dst = app_dir / "public" / "ort"
    n_ort = copy_selected_files(
        ort_src,
        ort_dst,
        ("ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"),
    )
    print(f"[Assets] Copied {n_ort} ONNX Runtime Web files -> {ort_dst}")

    # 3. Download MediaPipe .task models locally for 100% offline vision
    for fname, url in MEDIAPIPE_MODELS.items():
        target = mp_dir / fname
        if target.exists() and target.stat().st_size > 100_000:
            print(f"[Assets] Already present: {target} ({target.stat().st_size // 1024} KB)")
            continue
        print(f"[Assets] Downloading {fname}...")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        target.write_bytes(r.content)
        print(f"[Assets] Saved {target} ({len(r.content) // 1024} KB)")


if __name__ == "__main__":
    main()
