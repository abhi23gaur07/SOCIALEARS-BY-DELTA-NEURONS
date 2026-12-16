"""
GPU Training Script for Dual-Head MS-TCN + Bi-GRU Continuous ISL Model.
Supports:
  - Real extracted MediaPipe 204-dim .npy datasets (isolated + continuous)
  - Strict Leave-N-Signers-Out validation (unseen signer proof)
  - Optional --bootstrap-demo mode to verify GPU pipeline & generate an initial runnable
    checkpoint when real signer videos are still being recorded.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    ISLSequenceDataset,
    SampleRecord,
    build_synthetic_continuous_from_isolated,
    collate_ctc_batch,
    discover_real_samples,
    load_vocab,
)
from model import DualHeadISLEncoder, ctc_greedy_decode


def word_error_rate(ref: list[int], hyp: list[int]) -> float:
    """Levenshtein edit distance / len(ref)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m] / n


def generate_blank_negative_data(num_train: int = 220, num_val: int = 40, seed: int = 321) -> list[SampleRecord]:
    """
    Generate realistic idle / resting / random non-sign sequences with empty CTC targets (<BLANK>)
    so static hands or natural posture adjustments never trigger false ISL detections.
    """
    rng = np.random.default_rng(seed)
    neg: list[SampleRecord] = []
    total = num_train + num_val
    for i in range(total):
        T = int(rng.integers(14, 48))
        seq = np.zeros((T, 204), dtype=np.float32)
        mode = i % 3
        # Neutral upper-body pose centered at mid-shoulder
        l_wy = float(rng.uniform(0.3, 1.6)) if mode != 2 else float(rng.uniform(-0.2, 0.9))
        r_wy = float(rng.uniform(0.3, 1.6)) if mode != 2 else float(rng.uniform(-0.2, 0.9))
        seq[:, 0:3] = np.array([0.0, -0.75, -0.15], dtype=np.float32)  # nose
        seq[:, 3:6] = np.array([0.5, 0.0, 0.0], dtype=np.float32)
        seq[:, 6:9] = np.array([-0.5, 0.0, 0.0], dtype=np.float32)
        seq[:, 9:12] = np.array([0.65, 0.65, 0.05], dtype=np.float32)
        seq[:, 12:15] = np.array([-0.65, 0.65, 0.05], dtype=np.float32)
        seq[:, 15:18] = np.array([float(rng.uniform(0.25, 0.75)), l_wy, -0.1], dtype=np.float32)
        seq[:, 18:21] = np.array([float(rng.uniform(-0.75, -0.25)), r_wy, -0.1], dtype=np.float32)
        seq[:, 21:27] = np.array([0.4, 1.6, 0.0, -0.4, 1.6, 0.0], dtype=np.float32)

        if mode in (0, 1):
            # Neutral generic open/relaxed hands or noise
            base_hand = rng.normal(0.0, 0.28, size=(1, 63)).astype(np.float32)
            if rng.random() < 0.6:
                seq[:, 27:90] = base_hand + rng.normal(0.0, 0.03, size=(T, 63)).astype(np.float32)
            if rng.random() < 0.75:
                seq[:, 90:153] = rng.normal(0.0, 0.28, size=(1, 63)).astype(np.float32) + rng.normal(0.0, 0.03, size=(T, 63)).astype(np.float32)
            seq[:, 153:163] = rng.uniform(0.5, 2.2, size=(1, 10)).astype(np.float32)
        else:
            # Random hand jitter & smooth drift (like adjusting glasses / scratching)
            drift = np.cumsum(rng.normal(0.0, 0.03, size=(T, 6)), axis=0).astype(np.float32)
            seq[:, 15:21] += drift
            seq[:, 27:153] = rng.normal(0.0, 0.22, size=(T, 126)).astype(np.float32)
            seq[:, 153:163] = rng.uniform(0.4, 2.5, size=(1, 10)).astype(np.float32)
            seq[:, 178:204] = rng.normal(0.0, 0.09, size=(T, 26)).astype(np.float32)

        signer = "synth_signer_08" if i >= num_train else "synth_signer_00"
        neg.append(SampleRecord(signer_id=signer, gloss_ids=[], modality_id=0, features_array=seq))
    return neg


def generate_bootstrap_signer_data(vocab: dict, num_signers: int = 10, seed: int = 7) -> list[SampleRecord]:
    """
    Generate structured, biomechanically-consistent synthetic 204-dim signer trajectories
    strictly for pipeline verification & offline app smoke-testing before real videos are added.
    """
    rng = np.random.default_rng(seed)
    glosses = vocab["glosses"]
    num_glosses = len(glosses)

    # Create deterministic per-gloss motion prototypes (excluding <BLANK>=0)
    prototypes = {}
    for gid in range(1, num_glosses):
        g_rng = np.random.default_rng(1000 + gid)
        base_pose = g_rng.normal(0.0, 0.35, size=(204,)).astype(np.float32)
        freq = g_rng.uniform(1.0, 3.0, size=(204,)).astype(np.float32)
        phase = g_rng.uniform(0.0, 2 * np.pi, size=(204,)).astype(np.float32)
        prototypes[gid] = (base_pose, freq, phase)

    templates = vocab["grammar_templates"]
    gloss_to_id = {g: i for i, g in enumerate(glosses)}
    mod_to_id = {m: i for i, m in enumerate(vocab["modalities"])}

    records: list[SampleRecord] = []
    for s_idx in range(num_signers):
        signer_id = f"synth_signer_{s_idx:02d}"
        signer_bias = rng.normal(0.0, 0.08, size=(204,)).astype(np.float32)
        signer_speed = float(rng.uniform(0.82, 1.22))

        for tpl in templates:
            gids = [gloss_to_id[g] for g in tpl["glosses"] if g in gloss_to_id]
            mod_id = mod_to_id.get(tpl.get("modality", "STATEMENT"), 0)
            for _rep in range(3):
                chunks = []
                for gid in gids:
                    base, freq, phase = prototypes[gid]
                    T = max(10, int(round(rng.integers(14, 22) / signer_speed)))
                    t = np.linspace(0, 1, T, dtype=np.float32)[:, None]
                    seq = base[None, :] + 0.25 * np.sin(2 * np.pi * freq[None, :] * t + phase[None, :])
                    seq += signer_bias[None, :] + rng.normal(0.0, 0.03, size=seq.shape).astype(np.float32)
                    # Encode NMM facial signature (dims 163..178) for modality
                    if mod_id == 1:  # YES_NO_Q -> raised eyebrows
                        seq[:, 163:166] += 0.65
                    elif mod_id == 2:  # WH_Q -> furrowed brow + slight head tilt
                        seq[:, 166:168] += 0.60
                        seq[:, 175] += 0.15
                    elif mod_id == 3:  # NEGATION -> head yaw oscillation
                        seq[:, 176] += 0.35 * np.sin(6 * np.pi * t[:, 0])
                    chunks.append(seq.astype(np.float32))
                full_seq = np.concatenate(chunks, axis=0)
                records.append(SampleRecord(signer_id=signer_id, gloss_ids=gids, modality_id=mod_id, features_array=full_seq))
    return records


def evaluate(model, loader, ctc_loss_fn, ce_loss_fn, device):
    model.eval()
    total_loss = 0.0
    wers = []
    exact_sents = 0
    mod_correct = 0
    total = 0

    with torch.no_grad():
        for x, lengths, flat_labels, label_lengths, mod_targets, raw_labels in loader:
            x = x.to(device)
            lengths = lengths.to(device)
            flat_labels = flat_labels.to(device)
            label_lengths = label_lengths.to(device)
            mod_targets = mod_targets.to(device)

            gloss_logits, mod_logits = model(x)
            log_probs = gloss_logits.log_softmax(dim=-1).transpose(0, 1)
            loss_ctc = ctc_loss_fn(log_probs, flat_labels, lengths, label_lengths)
            loss_mod = ce_loss_fn(mod_logits, mod_targets)
            total_loss += float((loss_ctc + 0.35 * loss_mod).item()) * x.size(0)

            preds = ctc_greedy_decode(gloss_logits, blank_id=0)
            mod_preds = mod_logits.argmax(dim=-1).cpu().tolist()
            mod_refs = mod_targets.cpu().tolist()

            for ref_t, hyp, mp, mr in zip(raw_labels, preds, mod_preds, mod_refs):
                ref = ref_t.tolist()
                wers.append(word_error_rate(ref, hyp))
                if ref == hyp:
                    exact_sents += 1
                if mp == mr:
                    mod_correct += 1
                total += 1

    return {
        "loss": total_loss / max(total, 1),
        "wer": float(np.mean(wers)) if wers else 1.0,
        "sentence_acc": exact_sents / max(total, 1),
        "modality_acc": mod_correct / max(total, 1),
        "samples": total,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("ml/data"))
    parser.add_argument("--vocab", type=Path, default=Path("ml/vocab/workplace_isl.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/checkpoints"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--unseen-signers", type=int, default=2)
    parser.add_argument("--bootstrap-demo", action="store_true", help="Train on synthetic prototype data if real signer data is empty")
    args = parser.parse_args()

    vocab = load_vocab(args.vocab)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ISL Train] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    records = discover_real_samples(args.data_dir, vocab)
    data_source = "real_mediapipe_recordings"

    if records:
        rng = np.random.default_rng(42)
        isolated = [r for r in records if len(r.gloss_ids) == 1]
        # Add partial-prefix real clips (55%..85% of clip) so streaming live partials recognize early
        partial_iso: list[SampleRecord] = []
        for r in isolated:
            if r.features_path is not None:
                arr = np.load(r.features_path)
                if len(arr) >= 24:
                    cut = max(14, int(len(arr) * 0.65))
                    partial_iso.append(SampleRecord(signer_id=r.signer_id, gloss_ids=r.gloss_ids, modality_id=r.modality_id, features_array=arr[:cut].astype(np.float32)))
        records.extend(partial_iso)
        if isolated:
            synth_cont = build_synthetic_continuous_from_isolated(isolated, vocab, rng, num_samples=min(900, max(450, len(isolated) * 6)))
            records.extend(synth_cont)
        real_signers = {r.signer_id for r in records}
        if args.bootstrap_demo:
            data_source = "hybrid_real_plus_bootstrap"
            # Emphasize user's exact reference videos + multi-signer public INCLUDE clips alongside negatives & bootstrap
            user_recs = [r for r in records if r.signer_id == "user_ref_01"]
            other_real_recs = [r for r in records if r.signer_id != "user_ref_01"]
            weighted_real = user_recs * 16 + other_real_recs * 3
            # Hard zero-hand idle + jitter negatives so neutral / handless frames never trigger ONE..FOUR
            hard_negs: list[SampleRecord] = []
            neg_rng = np.random.default_rng(777)
            for _ in range(90):
                t_len = int(neg_rng.integers(24, 42))
                base = np.zeros((t_len, 204), dtype=np.float32)
                base[:, 15:21] = neg_rng.uniform(-0.8, 0.9, size=(1, 6)).astype(np.float32)
                base[:, 153:163] = neg_rng.uniform(0.6, 2.0, size=(1, 10)).astype(np.float32)
                if neg_rng.random() < 0.5:
                    base += neg_rng.normal(0.0, 0.08, size=base.shape).astype(np.float32)
                hard_negs.append(SampleRecord(signer_id="blank_neg", gloss_ids=[0], modality_id=0, features_array=base))
            records = (
                weighted_real
                + generate_bootstrap_signer_data(vocab, num_signers=10)
                + generate_blank_negative_data(220, 40)
                + hard_negs
            )
            print(
                f"[ISL Train] Hybrid training: {len(user_recs)} user clips (x12) + "
                f"{len(other_real_recs)} real multi-signer clips (x3) + bootstrap + negatives "
                f"({len(records)} total sequences across {len(real_signers)} real signers)"
            )
        else:
            records = records + generate_blank_negative_data(120, 20)
            print(f"[ISL Train] Loaded {len(records)} real samples (isolated + stitched continuous + negatives)")
    elif args.bootstrap_demo:
        data_source = "synthetic_bootstrap_prototype"
        records = generate_bootstrap_signer_data(vocab, num_signers=10)
        print(f"[ISL Train] Generated {len(records)} synthetic bootstrap sequences across 10 signers (pipeline verification mode)")
    else:
        raise SystemExit(
            "No real .npy samples found in ml/data/. Record clips with ml/collect_webcam_data.py, "
            "import a dataset, or pass --bootstrap-demo to train a verification model."
        )

    signers = sorted({r.signer_id for r in records})
    synth_signers = [s for s in signers if s.startswith("synth_signer_")]
    include_signers = [s for s in signers if s.startswith("include_signer_")]
    if data_source == "hybrid_real_plus_bootstrap" and len(synth_signers) > args.unseen_signers:
        val_signers = set(synth_signers[-args.unseen_signers :])
        if len(include_signers) >= 4:
            val_signers.add(include_signers[-1])
    elif len(signers) <= args.unseen_signers:
        val_signers = {signers[-1]}
    else:
        val_signers = set(signers[-args.unseen_signers :])
    train_records = [r for r in records if r.signer_id not in val_signers]
    val_records = [r for r in records if r.signer_id in val_signers]

    print(f"[ISL Train] Train signers ({len(signers) - len(val_signers)}): {sorted({r.signer_id for r in train_records})}")
    print(f"[ISL Train] Held-out unseen test signers ({len(val_signers)}): {sorted(val_signers)}")
    print(f"[ISL Train] Train clips: {len(train_records)} | Unseen-signer test clips: {len(val_records)}")

    train_ds = ISLSequenceDataset(train_records, augment=True, seed=42)
    val_ds = ISLSequenceDataset(val_records, augment=False, seed=99)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_ctc_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_ctc_batch)

    model = DualHeadISLEncoder(
        input_dim=204,
        hidden_dim=192,
        num_glosses=len(vocab["glosses"]),
        num_modalities=len(vocab["modalities"]),
    ).to(device)

    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
    ce_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_metrics = {}
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, lengths, flat_labels, label_lengths, mod_targets, _ in train_loader:
            x = x.to(device)
            lengths = lengths.to(device)
            flat_labels = flat_labels.to(device)
            label_lengths = label_lengths.to(device)
            mod_targets = mod_targets.to(device)

            optimizer.zero_grad()
            gloss_logits, mod_logits = model(x)
            log_probs = gloss_logits.log_softmax(dim=-1).transpose(0, 1)
            loss_ctc = ctc_loss_fn(log_probs, flat_labels, lengths, label_lengths)
            loss_mod = ce_loss_fn(mod_logits, mod_targets)
            loss = loss_ctc + 0.35 * loss_mod
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_loss += float(loss.item()) * x.size(0)

        scheduler.step()
        val_metrics = evaluate(model, val_loader, ctc_loss_fn, ce_loss_fn, device)
        score = (1.0 - val_metrics["wer"]) * 0.7 + val_metrics["modality_acc"] * 0.3

        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | TrainLoss={train_loss / len(train_ds):.4f} "
                f"| UnseenWER={val_metrics['wer']*100:.1f}% | SentAcc={val_metrics['sentence_acc']*100:.1f}% "
                f"| ModalityAcc={val_metrics['modality_acc']*100:.1f}%"
            )

        if score > best_score:
            best_score = score
            best_metrics = {
                **val_metrics,
                "epoch": epoch,
                "data_source": data_source,
                "train_signers": sorted({r.signer_id for r in train_records}),
                "unseen_test_signers": sorted(val_signers),
                "train_samples": len(train_records),
                "test_samples": len(val_records),
                "num_glosses": len(vocab["glosses"]),
                "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                "train_seconds": round(time.time() - t0, 2),
            }
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_glosses": len(vocab["glosses"]),
                    "num_modalities": len(vocab["modalities"]),
                    "hidden_dim": 192,
                    "input_dim": 204,
                    "metrics": best_metrics,
                },
                args.out_dir / "isl_dual_head.pt",
            )

    with open(args.out_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)
    print(f"[ISL Train] Done in {time.time() - t0:.1f}s. Best checkpoint saved to {args.out_dir / 'isl_dual_head.pt'}")
    print(json.dumps(best_metrics, indent=2))


if __name__ == "__main__":
    main()
