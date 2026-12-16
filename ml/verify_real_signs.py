import json
import numpy as np
import onnxruntime as ort
from augmentations import apply_skeleton_augmentations, concatenate_continuous_clips

bundle = json.load(open("app/public/models/isl_bundle.json", encoding="utf-8"))
sess = ort.InferenceSession("app/public/models/isl_dual_head.onnx")
rng = np.random.default_rng(123)
glosses = bundle["glosses"]


def predict(seq: np.ndarray) -> list[str]:
    logits, _ = sess.run(None, {"features": seq[None, :, :].astype(np.float32)})
    preds = []
    prev = -1
    for t in range(logits.shape[1]):
        tok = int(np.argmax(logits[0, t]))
        if tok != 0 and tok != prev:
            preds.append(glosses[tok])
        prev = tok
    return preds


signs = [
    ("PAIN", "ml/data/isolated/user_ref_01/PAIN/pain_vid_orig.npy"),
    ("INDIAN", "ml/data/isolated/user_ref_01/INDIAN/indian_vid_orig.npy"),
    ("STOMACH", "ml/data/isolated/user_ref_01/STOMACH/stomach_vid_orig.npy"),
    ("FEVER", "ml/data/isolated/user_ref_01/FEVER/fever_vid_orig.npy"),
    ("COUGH", "ml/data/isolated/user_ref_01/COUGH/cough_vid_orig.npy"),
    ("SIGN", "ml/data/isolated/user_ref_01/SIGN/sign_vid_orig.npy"),
    ("HELLO", "ml/data/isolated/user_ref_01/HELLO/hello_vid_orig.npy"),
    ("WAIT", "ml/data/isolated/user_ref_01/WAIT/wait_vid_orig.npy"),
    ("PLEASE", "ml/data/isolated/user_ref_01/PLEASE/please_vid_orig.npy"),
    ("ONE", "ml/data/isolated/user_ref_01/ONE/one_v00_orig.npy"),
    ("TWO", "ml/data/isolated/user_ref_01/TWO/two_v00_orig.npy"),
    ("THREE", "ml/data/isolated/user_ref_01/THREE/three_v00_orig.npy"),
    ("FOUR", "ml/data/isolated/user_ref_01/FOUR/four_v00_orig.npy"),
    ("FIVE", "ml/data/isolated/user_ref_01/FIVE/five_v00_orig.npy"),
    ("SIX", "ml/data/isolated/user_ref_01/SIX/six_v00_orig.npy"),
    ("SEVEN", "ml/data/isolated/user_ref_01/SEVEN/seven_v00_orig.npy"),
    ("EIGHT", "ml/data/isolated/user_ref_01/EIGHT/eight_v00_orig.npy"),
    ("NINE", "ml/data/isolated/user_ref_01/NINE/nine_v00_orig.npy"),
]

loaded = {g: np.load(p) for g, p in signs}

for gloss, path in signs:
    orig = loaded[gloss]
    flip = np.load(path.replace("_orig.npy", "_flip.npy"))
    ok = 0
    for i in range(20):
        base = orig if i % 2 == 0 else flip
        aug = apply_skeleton_augmentations(base, rng)
        if gloss in predict(aug):
            ok += 1

    # Check partial, close-up (no resting LH), and wide (LH at waist) framing
    p_cut = predict(orig[: max(14, int(len(orig) * 0.65))])
    no_lh = orig.copy()
    no_lh[:, 27:90] = 0.0
    no_lh[:, 153:158] = 2.5
    p_nolh = predict(no_lh)

    w_lh = orig.copy()
    w_lh[:, 15:18] = [0.5, 1.4, 0.05]
    p_wlh = predict(w_lh)
    print(
        f"[Verify] {gloss:8s}: {ok:2d}/20 ({ok*5:3d}%) | partial={p_cut} | closeCam={p_nolh} | wideCam={p_wlh}"
    )

# Continuous 2-sign chain tests
for a, b in [("PLEASE", "WAIT"), ("COUGH", "FEVER"), ("STOMACH", "PAIN"), ("HELLO", "INDIAN")]:
    seq = concatenate_continuous_clips([loaded[a], loaded[b]], transition_frames=5)
    print(f"[Continuous] {a}+{b} -> {predict(seq)}")

# Held-out unseen INCLUDE signer evaluation
from pathlib import Path
inc_dir = Path("ml/data/isolated/include_signer_03")
if inc_dir.exists():
    inc_hits = 0
    inc_total = 0
    inc_details = []
    for g_dir in sorted(inc_dir.iterdir()):
        if not g_dir.is_dir():
            continue
        for f in sorted(g_dir.glob("*.npy")):
            inc_total += 1
            pred = predict(np.load(f))
            if g_dir.name in pred:
                inc_hits += 1
            inc_details.append(f"{g_dir.name}->{pred}")
    print(f"[INCLUDE Unseen Signer 03] Exact gloss hit: {inc_hits}/{inc_total} ({(100*inc_hits/max(1,inc_total)):.1f}%) | {inc_details}")

# Negative / idle false-positive checks
idle = np.zeros((30, 204), dtype=np.float32)
idle[:, 15:21] = [0.6, 0.4, -0.1, -0.6, 0.4, -0.1]
idle[:, 153:163] = 0.8
noise = np.tile(idle[0], (30, 1)) + rng.normal(0, 0.08, (30, 204)).astype(np.float32)
print(f"[Negative] Static hands -> {predict(idle)} | Random jitter -> {predict(noise)}")
