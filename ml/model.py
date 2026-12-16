"""
Dual-Head MS-TCN + Bi-GRU Model for Continuous ISL Recognition:
  - Head 1: Frame-level CTC Gloss Logits (B, T, num_glosses)
  - Head 2: Sequence-level Facial Modality / NMM Logits (B, 4) -> [STATEMENT, YES_NO_Q, WH_Q, NEGATION]
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.dropout(self.conv2(h))
        return x + h


class DualHeadISLEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 204,
        hidden_dim: int = 192,
        num_glosses: int = 105,
        num_modalities: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Multi-Scale Temporal Convolutional Network (dilations 1, 2, 4)
        self.tcn = nn.Sequential(
            DilatedResidualBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout),
            DilatedResidualBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout),
            DilatedResidualBlock(hidden_dim, kernel_size=3, dilation=4, dropout=dropout),
        )

        # Temporal Sequence Encoder (Bi-GRU)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

        # Head 1: CTC Gloss classification per timestep
        self.gloss_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_glosses),
        )

        # Head 2: Attention-pooled NMM / Modality classifier
        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.modality_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_modalities),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, 204)
        Returns:
            gloss_logits: (B, T, num_glosses)
            modality_logits: (B, num_modalities)
        """
        h = self.input_proj(x)          # (B, T, C)
        h_tcn = self.tcn(h.transpose(1, 2)).transpose(1, 2)  # (B, T, C)
        h_seq, _ = self.gru(h_tcn)      # (B, T, C)
        h_seq = h_seq + h_tcn

        gloss_logits = self.gloss_head(h_seq)  # (B, T, num_glosses)

        attn_weights = torch.softmax(self.attn_pool(h_seq), dim=1)  # (B, T, 1)
        pooled = torch.sum(h_seq * attn_weights, dim=1)             # (B, C)
        modality_logits = self.modality_head(pooled)                # (B, 4)
        return gloss_logits, modality_logits


def ctc_greedy_decode(logits: torch.Tensor, blank_id: int = 0) -> list[list[int]]:
    """Collapse repeats and remove blanks for (B, T, V) CTC logits."""
    preds = logits.argmax(dim=-1).detach().cpu().tolist()
    decoded: list[list[int]] = []
    for seq in preds:
        out: list[int] = []
        prev = None
        for tok in seq:
            if tok != blank_id and tok != prev:
                out.append(tok)
            prev = tok
        decoded.append(out)
    return decoded
