"""
Multi-Signer ISL Webcam Dataset Collector (saves directly to 204-dim .npy clips).
Uses MediaPipe Tasks (identical to the offline browser PWA).
Usage:
  ml\.venv\Scripts\python.exe ml\collect_webcam_data.py --signer signer_01 --gloss WITHDRAW --clips 5
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from extract_features import MediaPipeTasksExtractor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--signer", required=True, help="Unique signer ID, e.g. signer_01")
    parser.add_argument("--gloss", required=True, help="ISL Gloss name, e.g. WITHDRAW, FEVER, TICKET")
    parser.add_argument("--clips", type=int, default=5, help="Number of takes to record")
    parser.add_argument("--seconds", type=float, default=2.2, help="Duration per clip in seconds")
    parser.add_argument("--out-dir", type=Path, default=Path("ml/data/isolated"))
    args = parser.parse_args()

    gloss = args.gloss.upper()
    save_dir = args.out_dir / args.signer / gloss
    save_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam (camera index 0).")

    extractor = MediaPipeTasksExtractor()
    t_start = time.time()

    try:
        for clip_idx in range(args.clips):
            countdown_end = time.time() + 2.0
            while time.time() < countdown_end:
                ok, frame = cap.read()
                if not ok:
                    continue
                rem = max(0.0, countdown_end - time.time())
                vis = cv2.flip(frame, 1)
                cv2.putText(vis, f"Signer: {args.signer} | Sign: {gloss} ({clip_idx + 1}/{args.clips})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.putText(vis, f"Get ready... {rem:.1f}s", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 180, 255), 3)
                cv2.imshow("ISL Multi-Signer Collector", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    return

            frames_feat = []
            extractor.reset()
            rec_end = time.time() + args.seconds
            while time.time() < rec_end:
                ok, frame = cap.read()
                if not ok:
                    continue
                ts_ms = int((time.time() - t_start) * 1000)
                feat, lh, rh = extractor.process_bgr_frame(frame, ts_ms)
                frames_feat.append(feat)

                vis = frame.copy()
                h, w, _ = vis.shape
                for hand, color in ((lh, (0, 255, 0)), (rh, (255, 200, 0))):
                    if hand is not None:
                        for pt in hand:
                            cv2.circle(vis, (int(pt[0] * w), int(pt[1] * h)), 4, color, -1)
                vis = cv2.flip(vis, 1)
                cv2.putText(vis, f"RECORDING {gloss} ({len(frames_feat)} frames)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
                cv2.imshow("ISL Multi-Signer Collector", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            if frames_feat:
                arr = np.stack(frames_feat, axis=0)
                ts = int(time.time() * 1000)
                out_file = save_dir / f"{gloss}_{ts}_{clip_idx:02d}.npy"
                np.save(out_file, arr)
                print(f"[Collector] Saved {out_file} shape={arr.shape}")
    finally:
        extractor.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
