"""
Hierarchical Progressive Cross-Modal Fusion (HPCF) Module.

Extends PCF with temporal abstraction between stages. Each stage
operates at a coarser temporal granularity, creating a hierarchy:

    Stage 1: Frame-level fusion      [B, T,   d]   (fine-grained)
    Stage 2: Clip-level fusion       [B, T/p, d]   (mid-level)
    Stage 3: Action-level fusion     [B, T/p², d]  (abstract)

After all stages, the final representation is upsampled back to
the original temporal resolution T for the causal encoder.

Motivation:
    Short clips (UCF101, ~7s) may not benefit much from hierarchical
    pooling since there's limited temporal structure to abstract.
    Longer videos (ActivityNet, ~30-180s) with multiple sub-events
    should benefit: the hierarchy lets the model reason at different
    temporal scales, capturing both fine-grained motion details and
    broader action-level patterns.

    Including both PCF and HPCF in experiments answers the reviewer
    question "why not hierarchical?" with data.

Architecture:
    For each stage k (k = 0, 1, ..., num_stages-1):
        1. If k > 0: temporal average pooling by factor p
                     (reduces temporal dimension)
                     Also pool the appearance and motion streams
        2. Cross-attend current to appearance and motion (same as PCF stage)
        3. Feed-forward refinement

    After all stages:
        Upsample back to original temporal resolution T via interpolation

Interface:
    Same as ACF and PCF: forward(F_a, F_m, mask) -> F_s [B, T, d]
    Drop-in replacement, selected via config: fusion_type: "hpcf"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalFusionStage(nn.Module):
    """
    A single stage of hierarchical progressive fusion.

    Identical to ProgressiveFusionStage in computation,
    but operates on potentially pooled temporal resolutions.
    """

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float,
                 bidirectional: bool = True):
        super().__init__()
        self.bidirectional = bidirectional

        self.cross_attn_app = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm_app = nn.LayerNorm(d_model)

        self.cross_attn_mot = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm_mot = nn.LayerNorm(d_model)

        self.combine = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.norm_combine = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, current, F_a, F_m, key_padding_mask=None):
        """
        Args:
            current: [B, T_k, d]  current representation at this temporal scale
            F_a:     [B, T_k, d]  appearance features (pooled to same scale)
            F_m:     [B, T_k, d]  motion features (pooled to same scale)
            key_padding_mask: [B, T_k] bool, True = IGNORE
        Returns:
            refined: [B, T_k, d]
        """
        # Attend to appearance (only when bidirectional)
        if self.bidirectional:
            q_a = self.norm_app(current)
            attn_a, _ = self.cross_attn_app(
                query=q_a, key=F_a, value=F_a,
                key_padding_mask=key_padding_mask,
            )
        else:
            # unidirectional: appearance-query path disabled
            attn_a = torch.zeros_like(current)

        # Attend to motion
        q_m = self.norm_mot(current)
        attn_m, _ = self.cross_attn_mot(
            query=q_m, key=F_m, value=F_m,
            key_padding_mask=key_padding_mask,
        )

        # Combine
        combined = torch.cat([attn_a, attn_m], dim=-1)
        combined = self.combine(combined)
        combined = self.norm_combine(current + self.dropout(combined))

        # Feed-forward
        ff_out = self.ff(combined)
        refined = self.norm_ff(combined + ff_out)

        return refined


def temporal_pool(x, factor, mode="avg"):
    """
    Reduce temporal dimension by a factor via average pooling.
    
    Args:
        x: [B, T, d]
        factor: pooling factor (e.g., 2 means T -> T/2)
        mode: "avg" for average pooling
    
    Returns:
        pooled: [B, T//factor, d] (minimum length 1)
    """
    B, T, d = x.shape
    new_T = max(1, T // factor)

    # Use 1D avg pool: need [B, d, T] format
    x_perm = x.permute(0, 2, 1)  # [B, d, T]
    pooled = F.adaptive_avg_pool1d(x_perm, new_T)  # [B, d, new_T]
    return pooled.permute(0, 2, 1)  # [B, new_T, d]


def pool_mask(mask, factor):
    """
    Pool a boolean mask to match the pooled temporal dimension.
    A pooled position is valid if ANY of its constituent positions were valid.
    
    Args:
        mask: [B, T] bool, True = valid
        factor: pooling factor
    
    Returns:
        pooled_mask: [B, T//factor] bool
    """
    if mask is None:
        return None
    B, T = mask.shape
    new_T = max(1, T // factor)
    # Convert to float, pool, convert back
    mask_float = mask.float().unsqueeze(1)  # [B, 1, T]
    pooled = F.adaptive_avg_pool1d(mask_float, new_T)  # [B, 1, new_T]
    return (pooled.squeeze(1) > 0)  # [B, new_T] True if any constituent was valid


class HierarchicalProgressiveCrossModalFusion(nn.Module):
    """
    Multi-stage progressive fusion with temporal abstraction.

    Stage 0: operates at original resolution T
    Stage 1: operates at T // pool_factor
    Stage 2: operates at T // pool_factor^2
    ...

    After all stages, upsamples back to T.

    Input:  F_a [B, T, d], F_m [B, T, d], mask [B, T]
    Output: F_s [B, T, d]
    """

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        num_stages: int = 3,
        pool_factor: int = 2,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.num_stages = num_stages
        self.pool_factor = pool_factor
        self.bidirectional = bidirectional

        self.stages = nn.ModuleList([
            HierarchicalFusionStage(d_model, num_heads, d_ff, dropout,
                                    bidirectional=bidirectional)
            for _ in range(num_stages)
        ])

        # Final projection after upsampling (smooths interpolation artifacts)
        self.final_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, F_a, F_m, mask=None):
        """
        Args:
            F_a: [B, T, d]  appearance features
            F_m: [B, T, d]  motion features
            mask: [B, T] bool, True = valid
        
        Returns:
            F_s: [B, T, d]  at original temporal resolution
        """
        original_T = F_a.shape[1]

        # Initialize
        current = 0.5 * F_a + 0.5 * F_m
        current_a = F_a
        current_m = F_m
        current_mask = mask

        for stage_idx, stage in enumerate(self.stages):
            # Pool temporal dimension (except at stage 0)
            if stage_idx > 0:
                current = temporal_pool(current, self.pool_factor)
                current_a = temporal_pool(current_a, self.pool_factor)
                current_m = temporal_pool(current_m, self.pool_factor)
                current_mask = pool_mask(current_mask, self.pool_factor)

            # Compute key_padding_mask (True = IGNORE)
            kpm = (~current_mask) if current_mask is not None else None

            # Apply fusion stage
            current = stage(current, current_a, current_m, kpm)

        # Upsample back to original temporal resolution
        if current.shape[1] != original_T:
            # Interpolate: [B, T_k, d] -> [B, d, T_k] -> interpolate -> [B, d, T] -> [B, T, d]
            current = current.permute(0, 2, 1)
            current = F.interpolate(current, size=original_T, mode="linear", align_corners=False)
            current = current.permute(0, 2, 1)

        # Final projection to smooth interpolation artifacts
        F_s = self.final_proj(current)

        return F_s
