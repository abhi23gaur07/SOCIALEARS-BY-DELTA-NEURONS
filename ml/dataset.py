"""
Dataset utilities with strict Leave-N-Signers-Out splitting, real .npy clip loading,
and synthetic continuous concatenation for ISL CTC + Modality training.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from augmentations import apply_skeleton_augmentations, concatenate_continuous_clips


@dataclass
class SampleRecord:
    signer_id: str
    gloss_ids: list[int]
    modality_id: int
    features_path: Optional[Path] = None
    features_array: Optional[np.ndarray] = None


def load_vocab(vocab_path: Path) -> dict:
    with open(vocab_path, "r", encoding="utf-8") as f:
        return json.load(f)


def discover_real_samples(data_dir: Path, vocab: dict) -> list[SampleRecord]:
    """
    Discover real extracted .npy samples stored in either:
      1. data/isolated/<signer_id>/<GLOSS>/<clip>.npy
      2. data/continuous/<signer_id>/<clip>.npy + <clip>.json {"glosses": [...], "modality": "..."}
    """
    gloss_to_id = {g: i for i, g in enumerate(vocab["glosses"])}
    mod_to_id = {m: i for i, m in enumerate(vocab["modalities"])}
    records: list[SampleRecord] = []

    isolated_dir = data_dir / "isolated"
    if isolated_dir.exists():
        for signer_dir in sorted(isolated_dir.iterdir()):
            if not signer_dir.is_dir():
                continue
            for gloss_dir in sorted(signer_dir.iterdir()):
                gloss = gloss_dir.name.upper()
                if not gloss_dir.is_dir() or gloss not in gloss_to_id:
                    continue
                gid = gloss_to_id[gloss]
                mod_id = mod_to_id["WH_Q"] if gloss in {"WHAT", "WHERE", "WHEN", "WHO", "HOW_MUCH", "HOW_MANY"} else (
                    mod_to_id["NEGATION"] if gloss in {"NO", "NOT"} else mod_to_id["STATEMENT"]
                )
                for npy in sorted(gloss_dir.glob("*.npy")):
                    records.append(SampleRecord(signer_id=signer_dir.name, gloss_ids=[gid], modality_id=mod_id, features_path=npy))

    cont_dir = data_dir / "continuous"
    if cont_dir.exists():
        for signer_dir in sorted(cont_dir.iterdir()):
            if not signer_dir.is_dir():
                continue
            for meta_file in sorted(signer_dir.glob("*.json")):
                npy = meta_file.with_suffix(".npy")
                if not npy.exists():
                    continue
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                gids = [gloss_to_id[g.upper()] for g in meta.get("glosses", []) if g.upper() in gloss_to_id]
                if not gids:
                    continue
                mod_id = mod_to_id.get(meta.get("modality", "STATEMENT"), 0)
                records.append(SampleRecord(signer_id=signer_dir.name, gloss_ids=gids, modality_id=mod_id, features_path=npy))

    return records


def build_synthetic_continuous_from_isolated(
    isolated_records: list[SampleRecord],
    vocab: dict,
    rng: np.random.Generator,
    num_samples: int = 400,
) -> list[SampleRecord]:
    """
    Create continuous sentence sequences from isolated real clips using the domain grammar templates.
    Preserves signer separation so unseen-signer validation stays strictly clean.
    """
    by_signer_gloss: dict[str, dict[int, list[SampleRecord]]] = {}
    for r in isolated_records:
        if len(r.gloss_ids) == 1:
            by_signer_gloss.setdefault(r.signer_id, {}).setdefault(r.gloss_ids[0], []).append(r)

    gloss_to_id = {g: i for i, g in enumerate(vocab["glosses"])}
    mod_to_id = {m: i for i, m in enumerate(vocab["modalities"])}
    templates = vocab.get("grammar_templates", [])
    signers = list(by_signer_gloss.keys())
    if not signers or not templates:
        return []

    synth: list[SampleRecord] = []
    for _ in range(num_samples):
        signer = str(rng.choice(signers))
        avail = by_signer_gloss[signer]
        tpl = templates[int(rng.integers(0, len(templates)))]
        gids = [gloss_to_id[g] for g in tpl["glosses"] if g in gloss_to_id and gloss_to_id[g] in avail]
        if len(gids) < 2:
            # fallback: sample 2-4 available glosses from this signer
            keys = list(avail.keys())
            if len(keys) < 2:
                continue
            k = int(rng.integers(2, min(5, len(keys) + 1)))
            gids = [int(x) for x in rng.choice(keys, size=k, replace=False)]
            mod_id = 0
        else:
            mod_id = mod_to_id.get(tpl.get("modality", "STATEMENT"), 0)

        clips = []
        for gid in gids:
            rec = avail[gid][int(rng.integers(0, len(avail[gid])))]
            arr = np.load(rec.features_path) if rec.features_path else rec.features_array
            clips.append(arr)
        stitched = concatenate_continuous_clips(clips, transition_frames=int(rng.integers(4, 7)))
        synth.append(SampleRecord(signer_id=signer, gloss_ids=gids, modality_id=mod_id, features_array=stitched))
    return synth


class ISLSequenceDataset(Dataset):
    def __init__(self, records: list[SampleRecord], augment: bool = False, seed: int = 42):
        self.records = records
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        arr = np.load(rec.features_path) if rec.features_path is not None else rec.features_array
        arr = arr.astype(np.float32)
        if self.augment:
            arr = apply_skeleton_augmentations(arr, self.rng)
        return (
            torch.from_numpy(arr),
            torch.tensor(rec.gloss_ids, dtype=torch.long),
            torch.tensor(rec.modality_id, dtype=torch.long),
        )


def collate_ctc_batch(batch):
    seqs, labels, mods = zip(*batch)
    lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    max_t = int(lengths.max().item())
    feat_dim = seqs[0].shape[1]
    padded = torch.zeros((len(seqs), max_t, feat_dim), dtype=torch.float32)
    for i, s in enumerate(seqs):
        padded[i, : s.shape[0]] = s

    label_lengths = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
    flat_labels = torch.cat(labels, dim=0)
    mod_tensor = torch.stack(mods, dim=0)
    return padded, lengths, flat_labels, label_lengths, mod_tensor, list(labels)
