import json
import numpy as np
import onnxruntime as ort
from augmentations import apply_skeleton_augmentations

bundle = json.load(open("app/public/models/isl_bundle.json"))
sess = ort.InferenceSession("app/public/models/isl_dual_head.onnx")
rng = np.random.default_rng(123)

for gloss, path in [
    ("PAIN", "ml/data/isolated/user_ref_01/PAIN/pain_vid_orig.npy"),
    ("INDIAN", "ml/data/isolated/user_ref_01/INDIAN/indian_vid_orig.npy"),
    ("STOMACH", "ml/data/isolated/user_ref_01/STOMACH/stomach_vid_orig.npy"),
    ("FEVER", "ml/data/isolated/user_ref_01/FEVER/fever_vid_orig.npy"),
    ("COUGH", "ml/data/isolated/user_ref_01/COUGH/cough_vid_orig.npy"),
    ("SIGN", "ml/data/isolated/user_ref_01/SIGN/sign_vid_orig.npy"),
    ("HELLO", "ml/data/isolated/user_ref_01/HELLO/hello_vid_orig.npy"),
    ("WAIT", "ml/data/isolated/user_ref_01/WAIT/wait_vid_orig.npy"),
    ("PLEASE", "ml/data/isolated/user_ref_01/PLEASE/please_vid_orig.npy"),
]:
    base = np.load(path)
    hits = 0
    trials = 20
    for _ in range(trials):
        aug = apply_skeleton_augmentations(base, rng)
        logits = sess.run(None, {"features": aug[None, ...]})[0][0].argmax(-1)
        preds = [bundle["glosses"][t] for t in logits if t != 0]
        if gloss in preds:
            hits += 1
    print(f"[Verify] {gloss}: {hits}/{trials} augmented unseen variations recognized ({hits/trials*100:.0f}%)")
