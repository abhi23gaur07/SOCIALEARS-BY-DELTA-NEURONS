# SocialEars by Delta Neurons — Offline-First Two-Way Indian Sign Language Translator

Built for **PS2: Indian Sign Language to Speech, Both Ways** (Banks, Railways, Pharmacies/Hospitals & Government Counters).

## Architecture
- **100% Offline-First PWA (`app/`)**:
  - Service Worker (`sw.js`) pre-caches app shell, local MediaPipe WASM + `.task` models, ONNX Runtime Web WASM, `isl_dual_head.onnx`, and 3D avatar motion tracks.
  - IndexedDB local storage (`LocalOfflineStore`) stores conversation logs & on-device custom sign prototypes with optional online background sync when enabled.
  - **Deaf Signer -> Speech**: 204-dim MediaPipe Pose + Both Hands + Spatial Contacts + Facial NMM Blendshapes + Motion Velocity -> Motion-Energy Endpointing (250 ms settle) -> Dual-Head MS-TCN + Bi-GRU ONNX model -> ISL Grammar -> Offline OS TTS.
  - **Staff Speech/Text -> 3D ISL Avatar**: English/Hinglish text normalization (`₹500` -> `FIVE HUNDRED RUPEES`) + ISL SOV + WH-final syntax + Three.js 3D Avatar with 150ms SLERP crossfading & facial NMM expressions (eyebrow raise/furrow + head shake).
  - **Counter Split-Screen Mode**: Flips top panel 180° for face-to-face counter use.

- **GPU AI/ML Training Pipeline (`ml/`)**:
  - `extract_features.py`: Exact 204-dim MediaPipe feature extractor.
  - `augmentations.py`: 6 skeleton-level augmentations (3D rotation, speed warp, limb scaling, temporal dropout, Gaussian jitter, synthetic continuous concatenation).
  - `model.py` & `train.py`: Dual-Head MS-TCN + Bi-GRU trained with CTC Loss + Modality Cross-Entropy on RTX 5050 CUDA GPU using strict **Leave-N-Signers-Out** validation.
  - `export_onnx.py`: Exports trained PyTorch weights to `app/public/models/isl_dual_head.onnx`.
  - `collect_webcam_data.py` & `import_video_dataset.py`: Multi-signer webcam collector & public ISL video importer (INCLUDE / ISL-CSLTR).
