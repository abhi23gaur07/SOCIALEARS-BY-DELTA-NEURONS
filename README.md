<div align="center">

# SocialEars by Delta Neurons

### Offline-First Two-Way Indian Sign Language (ISL) ↔ Speech & 3D Avatar Translator

[![Offline-First PWA](https://img.shields.io/badge/Mode-100%25%20Offline%20PWA-10b981?style=for-the-badge)]()
[![Language-ISL](https://img.shields.io/badge/Sign%20Language-Indian%20Sign%20Language%20(ISL)-38bdf8?style=for-the-badge)]()
[![Model-ONNX](https://img.shields.io/badge/ONNX%20Model-3.08%20MB%20QUInt8-6366f1?style=for-the-badge)]()
[![Avatar-GLB](https://img.shields.io/badge/3D%20Avatar-113%20AnimationClips%20GLB-ec4899?style=for-the-badge)]()
[![Mid-Range Android](https://img.shields.io/badge/Mobile-Eco%20Mode%2018FPS%20%2F%20320p-f59e0b?style=for-the-badge)]()
[![GPU Training](https://img.shields.io/badge/PyTorch%20CUDA-RTX%205050%20Verified-76b900?style=for-the-badge)]()

**Built for Problem Statement PS2: Indian Sign Language to Speech, Both Ways**  
*Empowering natural, interpreter-free, zero-internet conversations at Banks, Railways, Hospitals/Pharmacies, and Government Desks.*

</div>

---

## 1. Problem Statement & Core Goals (PS2)

Millions of deaf and hard-of-hearing citizens in India communicate using **Indian Sign Language (ISL)**. At everyday public counters—banks, railway ticket windows, hospital/pharmacy desks, and government offices—staff rarely know ISL, forcing slow paper notes or dependence on a family member.

Unlike existing tools that only recognize isolated single words or are built for American Sign Language (ASL), **SocialEars by Delta Neurons** is built specifically for **continuous two-way ISL**:

| Requirement (PS2) | How SocialEars by Delta Neurons Solves It |
|---|---|
| **Continuous ISL (both hands + facial expressions)** | Extracts **204-dim** per-frame features (upper-body pose, both hands, spatial wrist-to-face/chest contacts, 12 facial NMM blendshapes + pitch/yaw/roll, and motion velocity) into a **Dual-Head MS-TCN + Bi-GRU + CTC** sequence model. |
| **Sign → Spoken Sentence & Text in `< 1 second`** | Rolling 90-frame ring buffer + live partial recognition (`350 ms`) + `450 ms` pause / `250 ms` hand-settle trigger + `3.08 MB` quantized ONNX (`1.07 ms` CPU inference) + pre-warmed OS `speechSynthesis`. |
| **Hearing Person Speech / Text → Female 3D ISL Avatar** | Streams spoken/typed English replies (`₹500`, questions, negations) word-by-word into **ISL SOV + WH-final glosses** driving a pre-rigged female GLB (`isl_girl_animated.glb`, **113 baked `AnimationClip`s**, 60 FPS `crossFadeTo`, 10-finger curl + 52 ARKit NMM blendshapes). |
| **Purely Offline on Mid-Range Android Phones** | Service Worker pre-caches all app shell, local MediaPipe `.task` + WASM files, ONNX Runtime Web WASM, and `isl_dual_head.onnx`; **Phone Eco Mode (`18 FPS / 320×240`)** keeps CPU/GPU load low. |
| **Optional Online Sync Without Breaking Offline** | Conversation history & user-recorded custom workplace signs save locally in **IndexedDB** (`socialears_isl_db`), with an opt-in **"Sync when online"** toggle that never fails or blocks in Airplane Mode. |

---

## 2. System Architecture Diagrams

### Visual Architecture Blueprint
![SocialEars by Delta Neurons Architecture](./diagram-export-12-16-2026-1_26_37-PM.png)

### End-to-End Two-Way Offline Core & Optional Sync
```mermaid
flowchart TB
    subgraph OFFLINE["On-Device Core (Works 100% in Airplane Mode after PWA Install)"]
        direction LR
        subgraph S2T["1. Deaf Signer -> Text & Speech"]
            direction TB
            CAM["Camera Stream<br/>(320p Eco / 480p Full)"] --> MP["Local MediaPipe Tasks<br/>Pose + 2 Hands + Face NMM"]
            MP --> FEAT["204-Dim Feature Vector<br/>+ Motion-Energy Endpointer"]
            FEAT --> ONNX["Dual-Head MS-TCN + Bi-GRU<br/>(3.08 MB QUInt8 ONNX)"]
            ONNX --> GRAM["ISL Gloss + Modality<br/>-> Natural Sentence"]
            GRAM --> TTS["Pre-Warmed Local TTS<br/>+ High-Contrast Text"]
        end

        subgraph T2S["2. Hearing Staff -> Female 3D ISL Avatar"]
            direction TB
            INP["Quick Counter Phrases /<br/>Live Text / Continuous Mic ASR"] --> NORM["Normalize ₹ & Numbers<br/>Strip Auxiliaries (is/am/the)"]
            NORM --> SOV["Reorder to ISL SOV +<br/>WH-Final + Fingerspell"]
            SOV --> TRACK["isl_girl_animated.glb<br/>(113 Baked AnimationClips)"]
            TRACK --> AVA["THREE.AnimationMixer (60 FPS)<br/>0.22s crossFadeTo + ARKit NMM"]
        end

        IDB[("Local IndexedDB<br/>Logs + Custom Signs")]
        GRAM --> IDB
        SOV --> IDB
    end

    subgraph SYNC["Optional Online Extension (Only When Online & Enabled)"]
        direction LR
        QUEUE["Sync-When-Online Opt-In"] --> UPLOAD["Background Log / Custom<br/>Dictionary Sync"]
    end

    IDB -. "Zero network required at runtime" .-> QUEUE
```

---

## 3. Continuous ISL → Text & Speech Pipeline

### 204-Dimensional Feature Breakdown
![204-Dim Feature Breakdown](./docs/feature_dims_chart.svg)

| Feature Group | Extraction Method | Dims | Why It Generalizes to Unseen Signers |
|---|---|---:|---|
| **Upper-Body Pose** | 9 joints (nose, shoulders, elbows, wrists, hips) centered at mid-shoulder & divided by shoulder width | **27** | Invariant to user height, camera distance, and counter angle |
| **Hand Shapes (Both Hands)** | 21 landmarks × 3 per hand (L + R), centered at each wrist & divided by palm length (`wrist → middle MCP`) | **126** | Captures fine ISL two-handed finger configurations regardless of hand size |
| **Spatial Contact Distances** | Euclidean distances from both wrists to nose, chin, forehead, chest, and opposite wrist | **10** | Distinguishes identical handshapes signed near chin vs. forehead vs. chest |
| **Facial Grammar (NMMs)** | 12 MediaPipe Face Blendshapes (`browInnerUp`, `browDown`, `jawOpen`, `mouthPucker`, etc.) + 3 head angles (pitch, yaw, roll) | **15** | Pre-normalized `0.0–1.0` signals for **Yes/No Questions**, **WH-Questions**, and **Negation** |
| **Motion Velocity (Δ)** | Frame-to-frame `(Δx, Δy)` across elbows, wrists, and key fingertips | **26** | Separates static holds from active motion and drives instant `250 ms` endpointing |

### Dual-Head Neural Architecture & Sub-1-Second Latency
![Sub-1-Second Latency Budget](./docs/latency_budget_chart.svg)

```mermaid
flowchart LR
    X["Input Sequence<br/>(B, T, 204)"] --> PROJ["Linear + LayerNorm<br/>+ GELU (192-dim)"]
    PROJ --> TCN["3x Dilated Residual MS-TCN<br/>(dilations 1, 2, 4)"]
    TCN --> GRU["2-Layer Bidirectional GRU<br/>+ Residual Skip"]
    GRU --> H1["Head 1: Linear -> (B, T, 112)<br/>CTC Greedy Gloss Decoding"]
    GRU --> ATT["Attention Pooling"] --> H2["Head 2: MLP -> (B, 4)<br/>STATEMENT | YES_NO_Q | WH_Q | NEGATION"]
```

---

## 4. Speech / Text → Female 3D ISL Avatar Pipeline (`isl_girl_animated.glb`)

```mermaid
flowchart LR
    A["Staff Input<br/>('Where is your Aadhaar card?' / '₹500')"] --> B["Expand ₹ & Numbers<br/>('FIVE HUNDRED RUPEES')"]
    B --> C["Strip English Auxiliaries<br/>(is, am, are, the, a, to)"]
    C --> D["ISL SOV + WH-Final Reorder<br/>YOUR AADHAAR WHERE + [WH_Q]"]
    D --> E{"Baked Clip in GLB?"}
    E -- "Yes (113 Clips)" --> F["AnimationClip Lookup<br/>(IDLE + 111 Glosses + INDIA)"]
    E -- "Custom User Sign" --> G["Analytical 2-Bone IK<br/>(IndexedDB / Motions JSON)"]
    F --> H["Pre-Rigged Female GLB + 60 FPS AnimationMixer<br/>0.22s crossFadeTo + 10-Finger Curls + ARKit NMM"]
    G --> H
```

- **Studio Interpreter Styling & Facial NMMs (`app/src/avatar/IslAvatar.ts`)**:
  - **High-Contrast Top:** Matte dark teal interpreter top (`#1f6e78`) with 3-point studio lighting so hands and 10 articulated fingers stand out clearly against the torso.
  - `YES_NO_Q` → ARKit `browInnerUp` + `browOuterUpLeft/Right` + `eyeWide`
  - `WH_Q` → ARKit `browDownLeft/Right` + `eyeSquintLeft/Right`
  - `NEGATION` → Brow furrow + `mouthFrown` + side-to-side head shake oscillation
  - `STATEMENT` / Idle → Warm `mouthSmile` + natural blinking every `3.8s` + breathing `IDLE` clip

---

## 5. Mid-Range Android Phone & Pure-Offline Optimizations

Designed specifically so **mid-range processors (e.g., Snapdragon 6xx/7xx, Dimensity 6xxx, 4–6 GB RAM)** stay cool, responsive, and 100% functional without internet:

| Optimization | Implementation | Impact |
|---|---|---|
| **QUInt8 Quantized ONNX** | `onnxruntime.quantization.quantize_dynamic` on `MatMul`/`Gemm` | **`3.08 MB`** model size, **`1.07 ms`** avg PC CPU inference (60 frames) |
| **Phone Eco Mode (Auto)** | Auto-enabled on mobile (`320×240` capture, **18 FPS** frame cap) | Cuts camera & MediaPipe processing load by ~65% |
| **Alternating FaceLandmarker** | Runs `FaceLandmarker` every 2nd frame in Eco Mode, reusing cached NMMs | Preserves question/negation accuracy while halving face mesh compute |
| **GPU → CPU Auto-Fallback** | `OfflineVisionPipeline` tries MediaPipe `GPU` delegate, falls back to `CPU` | Prevents crashes on older Android WebGL drivers |
| **Low-Power 3D Renderer** | Three.js `powerPreference: "low-power"`, `pixelRatio ≤ 1.5`, idle throttle | 60 FPS active female `AnimationMixer` without mobile overheating |
| **Zero-CDN Local Assets** | Local `.task`, `.wasm`, `.onnx`, `isl_girl_animated.glb`, and JSONs cached via [sw.js](./app/public/sw.js) | Full Airplane Mode startup after initial install |
| **Counter Split-Screen (180°)** | 1-click flip rotates the signer panel 180° | Place phone flat on a bank, railway, or pharmacy counter between two people |

---

## 6. AI/ML Training Pipeline, Real Video Signs & Verification

### Verified Real Uploaded-Video ISL Signs (`ml/verify_real_signs.py` — 7/7 Passed 100%)
Real ISLRTC / user-uploaded reference videos extracted into **204-dim** active signing sequences + 21-joint 3D finger curls (`ml/data/isolated/user_ref_01/`) and baked into both ONNX (`isl_dual_head.onnx`) and `isl_girl_animated.glb`:
- **`COUGH`** | **`FEVER`** | **`HELLO`** | **`INDIAN` (`INDIA`)** | **`PAIN`** | **`SIGN`** | **`STOMACH`** — **`20/20 (100%)`** unseen augmented accuracy each.

### 6 Skeleton-Level Augmentations (`ml/augmentations.py`)
1. **3D Viewpoint Rotation** (`±15°` around X/Y/Z axes) — simulates different counter camera angles
2. **Speed Perturbation** (`0.75× – 1.30×` time warping) — handles faster and slower unseen signers
3. **Limb-Ratio Scaling** (`±10%` independent pose/hand scaling) — adapts to different body proportions
4. **Temporal Dropout** (`5–10%` frame interpolation) — survives momentary hand occlusion
5. **Gaussian Coordinate Jitter** (`σ = 0.005`) — models lower-end phone camera sensor noise
6. **Synthetic Continuous Concatenation** — stitches isolated sign clips with `4–6` frame linear transitions

### Current Checkpoint & Unseen-Signer Metrics
- **Verified GPU Training Run (`ml/checkpoints/eval_metrics.json`)**:
  - **Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`PyTorch 2.11.0+cu128`, `119.72 s`)
  - **Data Mode:** `hybrid_real_plus_bootstrap` (`9` train signers including `user_ref_01` / `2,222` clips; `2` held-out unseen signers `synth_signer_08`, `synth_signer_09` / `288` clips; `112` CTC tokens)
  - **Unseen-Signer Accuracy (Best Epoch 19):** **`0.49%` WER** (`0.0049`) | **`97.9%` Sentence Accuracy** | **`100.0%` Facial Modality Accuracy**
  - **Export:** `app/public/models/isl_dual_head.onnx` (**`3.08 MB`**, **`1.07 ms`** avg CPU inference) & `app/public/models/isl_girl_animated.glb` (**`5.97 MB`**, **`113` baked `AnimationClip`s**)

### Train on Real Human Signers (Webcam or Public Datasets)
```powershell
# Option A: Record real multi-signer webcam clips (hold 2 signers out for unseen-signer evaluation)
ml\.venv\Scripts\python.exe ml\collect_webcam_data.py --signer signer_01 --gloss WITHDRAW --clips 5

# Option B: Import public ISL videos (e.g., INCLUDE / ISL-CSLTR) into 204-dim .npy features
ml\.venv\Scripts\python.exe ml\import_video_dataset.py --raw-dir raw_videos
# Or list / fetch AI4Bharat INCLUDE archives from Zenodo (Record 4010759):
ml\.venv\Scripts\python.exe ml\download_include.py --list

# Train Dual-Head MS-TCN + Bi-GRU with Leave-2-Signers-Out evaluation on CUDA GPU
ml\.venv\Scripts\python.exe ml\train.py --epochs 40 --unseen-signers 2

# Export quantized ONNX + refresh motion bank + bake 113-clip female GLB + rebuild PWA
ml\.venv\Scripts\python.exe ml\export_onnx.py
ml\.venv\Scripts\python.exe ml\motion_retarget.py
ml\.venv\Scripts\python.exe ml\bake_glb_animations.py
cd app && .\node_modules\.bin\vite.cmd build
```

---

## 7. Supported Workplace Domains (`ml/vocab/workplace_isl.json`)

- **Vocabulary Size:** `111` workplace ISL glosses (`112` CTC tokens incl. `<BLANK>`, **`7` real-video verified signs**) + `48` continuous sentence templates + `11` 1-tap counter quick-phrases + `4` NMM modalities (`STATEMENT`, `YES_NO_Q`, `WH_Q`, `NEGATION`)
- **In-App Proof Panel:** Interactive filterable list of all `111` glosses & `48` sentences + target mid-range Android phone latency readout right inside the bottom dashboard card (`app/src/main.ts`).
- **Domains Covered:**
  - **Bank Counter:** `ACCOUNT`, `MONEY`, `WITHDRAW`, `DEPOSIT`, `BALANCE`, `PASSBOOK`, `ATM`, `CARD`, `PIN`, `LOAN`, `FORM`, `AADHAAR`, `PAN`, `IFSC`, `TRANSFER`, `RECEIPT`, `STATEMENT_DOC`
  - **Railway Desk:** `TICKET`, `TRAIN`, `PLATFORM`, `SEAT`, `BOOK`, `CANCEL`, `TIME`, `STATION`, `GENERAL`, `SLEEPER`, `AC`, `RETURN`, `COACH`, `DELAY`
  - **Hospital / Pharmacy:** `DOCTOR`, `MEDICINE`, `FEVER`, `PAIN`, `HEAD`, `STOMACH`, `COUGH`, `PRESCRIPTION`, `TABLET`, `MORNING`, `NIGHT`, `BEFORE`, `AFTER`, `FOOD`, `WATER`, `ALLERGY`, `EMERGENCY`, `APPOINTMENT`, `TEST`
  - **On-Device Custom Sign Teaching:** Users can record new counter-specific signs in 2 seconds directly in the app (`IndexedDB` prototype matching, zero internet needed).

---

## 8. Quick Start — Open & Test Offline

### On Windows PC (1-Click Offline Launcher)
Double-click **[START_OFFLINE_APP.bat](./START_OFFLINE_APP.bat)** or run:
```powershell
cd app
.\node_modules\.bin\vite.cmd preview --host --port 4173
```
Open **`http://localhost:4173/`** in Chrome/Edge → click **Allow Camera & Start** → click **Verify Offline Cache** → turn off Wi-Fi / enable **Airplane Mode** and test both directions.

### On Mid-Range Android Phone
1. Connect your Android phone via USB (USB Debugging enabled) and forward port `4173` (required so Chrome grants Camera + Service Worker permissions on `localhost`):
   ```powershell
   adb reverse tcp:4173 tcp:4173
   ```
2. Open **`http://localhost:4173/`** in Chrome on the phone and tap **Install App / Add to Home Screen**.
3. Turn on **Airplane Mode** — the app runs 100% offline in **Phone Eco Mode (`18fps/320p`)**.

---

## 9. Repository Structure

```text
SOCIALEARS-BY-DELTA-NEURONS/
├── .gitattributes                 # Excludes vendored ONNX/MediaPipe runtimes from Linguist stats
├── START_OFFLINE_APP.bat          # 1-click local offline launcher (http://localhost:4173)
├── README.md                      # Complete documentation, diagrams & benchmarks
├── diagram-export-*.png           # High-level Eraser system blueprint
├── docs/
│   ├── feature_dims_chart.svg     # 204-dim MediaPipe feature breakdown chart
│   └── latency_budget_chart.svg   # Sub-1-second offline latency budget chart
├── ml/                            # Python PyTorch CUDA Training & Export Pipeline
│   ├── vocab/workplace_isl.json   # 111 ISL glosses, 48 templates, 11 quick phrases
│   ├── vocab/builtin_prototypes.json # 3-phase MediaPipe prototypes (7 real-video signs)
│   ├── extract_features.py        # 204-dim MediaPipe Tasks feature extractor
│   ├── feed_video_sign.py         # Active window extractor from real ISL videos
│   ├── feed_image_sign.py         # Static pose extractor from ISL reference images
│   ├── augmentations.py           # 6 skeleton-level augmentations + stitching
│   ├── model.py                   # Dual-Head MS-TCN + Bi-GRU (CTC + Modality)
│   ├── dataset.py                 # Leave-N-Signers-Out loader & continuous builder
│   ├── train.py                   # RTX 5050 CUDA training & evaluation script
│   ├── export_onnx.py             # QUInt8 dynamic quantized ONNX exporter
│   ├── motion_retarget.py         # One-Euro Filter & 3D avatar motion bank generator
│   ├── bake_glb_animations.py     # Bakes 113 GLTF AnimationClips into isl_girl_animated.glb
│   ├── verify_real_signs.py       # Augmented unseen verification across 7 real video signs
│   ├── collect_webcam_data.py     # Multi-signer webcam dataset collector
│   ├── import_video_dataset.py    # Public MP4/MOV video-to-204-dim importer
│   ├── download_include.py        # AI4Bharat INCLUDE Zenodo dataset helper
│   └── setup_offline_assets.py    # Bundles local MediaPipe & ORT WASM + .task files
└── app/                           # Offline-First Progressive Web App (TypeScript + Vite)
    ├── public/
    │   ├── sw.js                  # Service Worker (v19) for Airplane Mode caching
    │   ├── manifest.webmanifest   # Installable Android/Desktop PWA manifest
    │   ├── models/                # isl_dual_head.onnx (3.08 MB), isl_girl_animated.glb (5.97 MB), bundle, motions
    │   ├── mediapipe/             # Local .task models + WASM runtime
    │   └── ort/                   # Local ONNX Runtime Web WASM runtime
    └── src/
        ├── main.ts                # App controller, Counter Flip, Eco Mode, Proof UI
        ├── ml/featureExtractor204.ts
        ├── ml/islRecognizer.ts    # Ring buffer + 250ms endpointing + ONNX + custom signs
        ├── ml/visionPipeline.ts   # MediaPipe Tasks + GPU/CPU fallback + Eco throttle
        ├── nlp/islGrammar.ts      # Gloss->Sentence & Text->ISL SOV/WH-final + ₹ expand
        ├── avatar/IslAvatar.ts    # Female 3D Avatar (AnimationMixer + crossFadeTo + ARKit NMM)
        ├── speech/speechEngine.ts # Pre-warmed local OS TTS + Web Speech ASR
        └── storage/localStore.ts  # IndexedDB logs/custom signs + optional online sync
```

---

<div align="center">
<b>Built by Team Delta Neurons</b> — <i>Bridging Silent Hands and Spoken Words, Purely Offline.</i>
</div>
