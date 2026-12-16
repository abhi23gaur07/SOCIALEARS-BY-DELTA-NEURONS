<div align="center">

# SocialEars by Delta Neurons

### Two-Way Offline Indian Sign Language (ISL) ↔ Speech & 3D AI Avatar Translator

[![Offline-First PWA](https://img.shields.io/badge/Mode-FULLY%20OFFLINE%20APP-10b981?style=for-the-badge)]()
[![Language-ISL](https://img.shields.io/badge/Sign%20Language-Indian%20Sign%20Language%20(ISL)-38bdf8?style=for-the-badge)]()
[![ONNX Model](https://img.shields.io/badge/ONNX%20Model-3.08%20MB%20QUInt8-6366f1?style=for-the-badge)]()
[![3D Female Avatar](https://img.shields.io/badge/Female%203D%20Avatar-113%20AnimationClips%20GLB-ec4899?style=for-the-badge)]()
[![Mid-Range Android](https://img.shields.io/badge/Android-Eco%20Mode%2018FPS%20%2F%20320p-f59e0b?style=for-the-badge)]()
[![GPU Training](https://img.shields.io/badge/PyTorch%20CUDA-RTX%205050%20Verified-76b900?style=for-the-badge)]()

> **Bridging Silent Hands and Spoken Words — Purely On-Device, Zero Internet Required.**  
> Built for **Problem Statement PS2: Indian Sign Language to Speech, Both Ways** across Banks, Railway Counters, Hospitals / Pharmacies, and Government Service Desks.

</div>

---

## Why SocialEars by Delta Neurons?

Millions of Deaf and hard-of-hearing citizens in India communicate using **Indian Sign Language (ISL)**. At everyday public counters—applying for a passbook, asking for a railway platform, or explaining symptoms like **fever, cough, or stomach pain** at a pharmacy—staff rarely understand ISL, forcing slow handwritten notes or reliance on a family interpreter.

Most existing tools fail in real-world Indian counters because they only detect isolated single words, use **American Sign Language (ASL)** instead of ISL, require cloud servers, and overheat mid-range phones. **SocialEars by Delta Neurons** solves this end-to-end on-device:

- **True Continuous Two-Way ISL:** Understands continuous multi-sign streams, both hands, and **Non-Manual Markers (NMMs)** like raised/furrowed eyebrows and head shakes, while translating staff replies back into **ISL SOV + WH-final grammar** signed by a **realistic pre-rigged female 3D avatar**.
- **Works in Airplane Mode (`FULLY OFFLINE APP`):** Every `.onnx`, `.task`, `.wasm`, and `.glb` asset (`77.62 MB` total production build) is bundled locally and pre-cached via Service Worker (`sw.js`) + **IndexedDB**.
- **Built for Mid-Range Android Phones:** Auto-activates **Phone Eco Mode (`18 FPS / 320×240`)**, alternates `FaceLandmarker` every 2nd frame, auto-falls back `GPU → CPU`, and runs `THREE.AnimationMixer` in low-power mode so Snapdragon 6xx/7xx phones stay cool and responsive (`< 1 second` target).

---

## 1. Two-Way ISL Communication Architecture

![Two-Way ISL Communication Architecture](./docs/arch_two_way.jpg)

Our system separates **100% offline runtime communication** from **optional consent-based cloud sync**, so Airplane Mode never blocks a single conversation:

- **Sign → Text & Speech (Deaf Signer):** Captures continuous signing from the phone or counter camera, tracks pose, both hands, and facial NMMs locally via MediaPipe Tasks, runs our quantized sequence recognizer, maps ISL glosses + facial modality to natural English, and speaks through pre-warmed local TTS.
- **Speech / Text → 3D ISL Avatar (Hearing Staff):** Captures staff replies via microphone or keyboard/1-tap quick phrases, translates English (`"₹500"`, `"Where is your Aadhaar card?"`, `"Please wait 2 minutes"`) into ISL glosses with fingerspelling fallback, and animates our **female 3D AI interpreter** with synchronized captions.
- **Accessible Counter Controls & Privacy:** Features **180° Counter Split-Screen flip** (for placing a phone flat between signer and staff), high-contrast captions, text correction, local **IndexedDB** logging, and an opt-in **"Sync when online"** toggle that stays completely dormant offline.

---

## 2. Continuous ISL → Text & Speech Pipeline

![Continuous ISL to Text and Speech Pipeline](./docs/arch_isl_to_speech.png)

### How Each Stage Works
1. **Capture & Local Tracking:** Camera frames feed MediaPipe `PoseLandmarker`, `HandLandmarker` (2 hands), and `FaceLandmarker` into a rolling **90-frame ring buffer**. In Eco Mode, face tracking alternates every 2nd frame while hand/wrist motion tracks at full Eco cadence.
2. **204-Dimensional Signer-Normalized Features:** Every frame encodes scale- and distance-invariant geometry so unseen signers generalize cleanly across close-up and wide webcam framing:

![204-Dim Feature Breakdown](./docs/feature_dims_chart.svg)

| Feature Group | Dims | Extraction & Normalization |
|---|---:|---|
| **Upper-Body Pose** | **27** | 9 joints (nose, shoulders, elbows, wrists, hips) centered at mid-shoulder & normalized by shoulder width |
| **Both Hand Landmarks** | **126** | 21 landmarks × 3 per hand (L + R), wrist-centered & normalized by palm length (`wrist → middle MCP`) |
| **Spatial Contact Distances** | **10** | Normalized wrist distances to nose, chin, forehead, chest, and opposite wrist (disambiguates identical handshapes) |
| **Face Blendshapes + Head Pose** | **15** | 12 NMM blendshapes (`browInnerUp`, `browDown`, `jawOpen`, `mouthFrown`, etc.) + pitch, yaw, roll |
| **Frame-to-Frame Motion (Δ)** | **26** | Instant `(Δx, Δy)` velocities across elbows, wrists, and key fingertips for endpointing & idle filtering |

3. **Temporal Inference, Endpointing & Sub-1s Output:**
   - **Quantized Sequence Model (`3.08 MB` QUInt8 ONNX):** Dual-Head **MS-TCN (3× dilated residual blocks) + 2-Layer Bi-GRU + CTC** predicts continuous gloss sequences and facial sentence modality (`STATEMENT`, `YES_NO_Q`, `WH_Q`, `NEGATION`) in **`1.62 ms`** on CPU.
   - **Motion-Energy Endpointing & False-Positive Guards:** Streams live partial previews (~`400 ms` cadence), commits final translation on a `250 ms` hand-drop or `450 ms` hold, and suppresses non-signing frames via `<BLANK>` contrastive training plus `handFrames >= 6` / `fingerMotionEnergy >= 0.025` checks.

![Sub-1-Second Latency Budget](./docs/latency_budget_chart.svg)

---

## 3. Speech → Female 3D ISL Avatar & Acceptance Validation

![Speech to ISL Avatar Building and Validating the System](./docs/arch_speech_to_avatar.jpg)

### A. Offline Runtime (`app/src/avatar/IslAvatar.ts`)
- **ISL SOV + Facial NMM Translation (`app/src/nlp/islGrammar.ts`):** Expands `₹` currency and numbers (`₹500 → FIVE HUNDRED RUPEES`), strips English auxiliaries (`is`, `am`, `are`, `the`), moves WH-words to sentence-final position (`"Where is your Aadhaar card?" → YOUR AADHAAR CARD WHERE [WH_Q]`), and falls back to fingerspelling (`FS:TOKEN`) for names or IFSC codes.
- **Studio-Styled Female 3D Interpreter (`isl_girl_animated.glb`):** A pre-rigged female GLB dressed in a high-contrast solid dark teal top with **113 baked `AnimationClip`s** (`IDLE` + all `111` ISL glosses + `INDIA` alias). Driven at **60 FPS** via `THREE.AnimationMixer` with **`0.22 s` `crossFadeTo()`** transitions, 10-finger curl articulation, and **52 ARKit facial NMM blendshapes** (raised/furrowed brows, squints, blinks, and head shakes).

### B. Offline Preparation & Real-Video Retargeting (`ml/`)
- **Hybrid Real-Video + Signer-Split Training (`ml/train.py`):** Combines real extracted ISLRTC / reference video clips (`user_ref_01`), `500+` stitched continuous pairs, `260` `<BLANK>` idle/jitter negative sequences, and multi-signer bootstrap trajectories with strict **Leave-2-Signers-Out** validation (`synth_signer_08`, `synth_signer_09`).
- **6 + 1 Domain Augmentations (`ml/augmentations.py`):** Training-only 3D rotation (`±15°`), speed warping (`0.75×–1.30×`), limb scaling (`±10%`), temporal dropout, Gaussian jitter, continuous stitching, and **close-up/wide webcam framing simulation** (cropping resting off-screen arms).
- **One-Euro Smooth Mocap Baking (`ml/bake_glb_animations.py`):** Filters real 204-dim video clips with `OneEuroFilter`, extracts 21-landmark 3D finger curls, solves 2-bone analytical arm IK, and bakes smooth GLTF clips directly into `app/public/models/isl_girl_animated.glb`.

### C. Measured Acceptance Checks (`ml/verify_real_signs.py` & `ml/checkpoints/eval_metrics.json`)

| Acceptance Metric | Verified Result | Notes |
|---|---|---|
| **GPU Unseen-Signer Evaluation** | **`1.34%` WER \| `94.5%` Sent Acc \| `100.0%` Modality Acc** | `6,232` train / `328` unseen-signer test clips on NVIDIA RTX 5050 Laptop GPU |
| **Real Uploaded-Video Signs (`9/9`)** | **`20/20 (100%)` each** | `COUGH`, `FEVER`, `HELLO`, `INDIAN` (`INDIA`), `PAIN`, `PLEASE`, `SIGN`, `STOMACH`, `WAIT` |
| **Webcam Framing Invariance** | **`9/9 (100%)` Close-Up & Wide** | Works cleanly whether resting hand is visible at waist or cropped off-screen |
| **Continuous Multi-Sign Decoding** | **`4/4` chains exact** | `PLEASE+WAIT`, `COUGH+FEVER`, `STOMACH+PAIN`, `HELLO+INDIAN` |
| **False-Positive Rejection** | **`[]` Static & Random Jitter** | Zero false triggers on stationary hands or random non-sign motion |
| **ONNX Size & CPU Latency** | **`3.08 MB` \| `1.62 ms`** | QUInt8 dynamic quantized ONNX benchmarked over 60-frame sequences |
| **Offline Bundle Footprint** | **`77.62 MB` (`dist/`)** | Fits comfortably inside Vercel Hobby limits & caches in Airplane Mode (`v25`) |

---

## 4. Supported Workplace Vocabulary (`ml/vocab/workplace_isl.json`)

- **`111` ISL Glosses** (`112` CTC tokens incl. `<BLANK>`), **`48` Continuous Sentence Templates**, **`11` Quick Counter Phrases**, and **IndexedDB 2-Second Custom Sign Teaching** — all inspectable and clickable inside the app's **Supported Signs & Phone Profile** proof drawer:
  - **Bank & Govt Desk:** `BANK`, `ACCOUNT`, `MONEY`, `WITHDRAW`, `DEPOSIT`, `BALANCE`, `PASSBOOK`, `ATM`, `CARD`, `PIN`, `LOAN`, `FORM`, `AADHAAR`, `PAN`, `IFSC`, `TRANSFER`, `RECEIPT`, `STATEMENT_DOC`, `RUPEES`, `INDIAN` (`INDIA`)
  - **Railway Desk:** `TICKET`, `TRAIN`, `PLATFORM`, `SEAT`, `TIME`, `STATION`, `GENERAL`, `SLEEPER`, `AC`, `RETURN`, `COACH`, `DELAY`
  - **Hospital & Pharmacy:** `DOCTOR`, `MEDICINE`, `FEVER`, `PAIN`, `HEAD`, `STOMACH`, `COUGH`, `PRESCRIPTION`, `TABLET`, `MORNING`, `NIGHT`, `BEFORE`, `AFTER`, `FOOD`, `WATER`, `ALLERGY`, `EMERGENCY`, `APPOINTMENT`, `TEST`
  - **Core & Numbers:** `HELLO`, `THANK_YOU`, `PLEASE`, `SORRY`, `HELP`, `YES`, `NO`, `WAIT`, `STOP`, `REPEAT`, `SLOWLY`, `UNDERSTAND`, `WHAT`–`HOW_MANY`, `ZERO`–`THOUSAND`

---

## 5. Quick Start — Windows, Android Phone & Vercel

### Windows PC (1-Click Offline Launcher)
Double-click **[START_OFFLINE_APP.bat](./START_OFFLINE_APP.bat)** or run:
```powershell
cd app
.\node_modules\.bin\vite.cmd preview --host --port 4173
```
Open **`http://localhost:4173/`** in Chrome/Edge → click **Allow Camera** → click **Verify Offline Cache** → enable **Airplane Mode** and test both directions.

### Mid-Range Android Phone (100% Offline PWA)
1. Enable **USB Debugging** on Android, connect via USB, and forward port `4173` (grants full Camera/Mic/PWA privileges over `localhost`):
   ```powershell
   adb reverse tcp:4173 tcp:4173
   ```
2. Open **`http://localhost:4173/`** in phone Chrome → tap **Verify Offline Cache** → **Install app / Add to Home screen**.
3. Unplug USB & turn on **Airplane Mode** — **Phone Eco Mode (`18fps/320p`)** activates automatically on mobile.

### One-Click Cloud HTTPS Deploy (Vercel)
Ready to deploy via root [vercel.json](./vercel.json) & [app/vercel.json](./app/vercel.json) (`COOP`/`COEP` headers + `no-cache` on `sw.js`, `77.62 MB` output):
1. Import **`abhi23gaur07/SOCIALEARS-BY-DELTA-NEURONS`** at **`https://vercel.com/new`** and click **Deploy**.
2. Visit the generated `https://*.vercel.app` URL on any phone → install to Home Screen → run completely offline in Airplane Mode with zero USB setup.

---

## 6. Repository Structure

```text
SOCIALEARS-BY-DELTA-NEURONS/
├── .gitattributes                   # Marks vendored ONNX/MediaPipe runtimes for accurate Python/TS stats
├── vercel.json                      # Monorepo Vercel build & COOP/COEP header config
├── START_OFFLINE_APP.bat            # 1-click Windows offline launcher (http://localhost:4173)
├── README.md                        # System guide, architecture diagrams & verified benchmarks
├── docs/
│   ├── arch_two_way.jpg             # Two-way offline communication architecture diagram
│   ├── arch_isl_to_speech.png       # Continuous ISL -> text & speech pipeline diagram
│   ├── arch_speech_to_avatar.jpg    # Speech -> ISL avatar build & acceptance validation diagram
│   ├── feature_dims_chart.svg       # 204-dim MediaPipe feature breakdown chart
│   └── latency_budget_chart.svg     # Sub-1-second offline latency budget chart
├── ml/                              # Python PyTorch CUDA Training, Extraction & Baking Pipeline
│   ├── vocab/workplace_isl.json     # 111 ISL glosses, 48 templates, 11 quick phrases
│   ├── vocab/builtin_prototypes.json # Verified real-video MediaPipe prototypes (9 signs)
│   ├── feed_video_sign.py           # Active signing window extractor from real ISL videos
│   ├── bake_glb_animations.py       # Bakes 113 AnimationClips into isl_girl_animated.glb
│   ├── extract_features.py          # 204-dim MediaPipe Tasks feature extractor
│   ├── augmentations.py             # 3D rot, speed, scale, dropout, jitter & webcam-framing
│   ├── model.py                     # Dual-Head MS-TCN + Bi-GRU (CTC + Modality)
│   ├── dataset.py                   # Leave-N-Signers-Out loader & continuous builder
│   ├── train.py                     # RTX 5050 CUDA training + negative <BLANK> contrastive trainer
│   ├── export_onnx.py               # QUInt8 dynamic quantized ONNX exporter
│   ├── motion_retarget.py           # One-Euro Filter & JSON fallback motion track generator
│   ├── verify_real_signs.py         # Verifies all 9 real signs, framing, chains & negatives
│   └── setup_offline_assets.py      # Copies lean MediaPipe & ORT WASM + .task files
└── app/                             # Offline-First Progressive Web App (TypeScript + Vite)
    ├── vercel.json                  # App-level Vercel Vite & WASM header configuration
    ├── public/
    │   ├── sw.js                    # Service Worker (v25) for Airplane Mode caching
    │   ├── manifest.webmanifest     # Installable Android/Desktop PWA manifest
    │   ├── models/                  # isl_dual_head.onnx (3.08 MB), isl_girl_animated.glb, bundle, motions
    │   ├── mediapipe/               # Local .task models + SIMD/no-SIMD WASM runtime
    │   └── ort/                     # Lean ONNX Runtime Web WASM runtime (14.16 MB)
    └── src/
        ├── main.ts                  # UI controller, Y-aligned layout, Eco Mode & Proof Explorer
        ├── ml/featureExtractor204.ts # Browser-side exact 204-dim feature extractor
        ├── ml/islRecognizer.ts      # Endpointing, ONNX primary inference & RBF prototype fallback
        ├── ml/visionPipeline.ts     # MediaPipe Tasks + GPU/CPU fallback + Eco frame throttle
        ├── nlp/islGrammar.ts        # Gloss->Sentence & Text->ISL SOV/WH-final + ₹ expansion
        ├── avatar/IslAvatar.ts      # Female 3D Avatar (AnimationMixer + crossFadeTo + ARKit NMM)
        ├── speech/speechEngine.ts   # Pre-warmed local OS TTS + continuous Web Speech ASR
        └── storage/localStore.ts    # IndexedDB logs/custom signs + optional online sync
```

---

<div align="center">
<b>Built by Team Delta Neurons</b> — <i>Making Every Public Counter Accessible in Indian Sign Language, Purely Offline.</i>
</div>
