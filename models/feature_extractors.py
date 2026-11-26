"""
Dual-Stream Feature Extraction and Temporal Alignment.

Module 1 of DAP-PCF.

This module is used in TWO contexts:
1. OFFLINE feature extraction (scripts/extract_features.py):
   - Loads CLIP and VidSwin, processes raw video frames, saves .pt files
   - Only runs once per server/dataset
   
2. ONLINE temporal alignment (during training):
   - Projects precomputed features to shared dimension d_model
   - Aligns temporal resolutions via interpolation
   - These projection layers ARE trainable

The CLIP and VidSwin models themselves are NEVER loaded during training.
Only the lightweight alignment projections are used.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAlignment(nn.Module):
    """
    Projects both feature streams to a shared dimension and aligns
    their temporal resolutions.
    
    This is the only trainable part of Module 1. The frozen backbones
    (CLIP, VidSwin) are only used during offline extraction.
    
    Input:
        appearance_features: [B, T_a, d_clip]   (e.g., 512-dim from CLIP)
        motion_features:     [B, T_m, d_swin]   (e.g., 768-dim from VidSwin)
    
    Output:
        F_a': [B, T, d_model]   appearance projected + aligned
        F_m': [B, T, d_model]   motion projected + aligned
        
    where T = T_a (appearance temporal resolution is the reference).
    """

    def __init__(
        self,
        d_clip: int = 512,
        d_swin: int = 768,
        d_model: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Linear projections to shared dimension
        # For CLIP: 512 -> 512 (identity-like but learnable, adds flexibility)
        self.proj_appearance = nn.Sequential(
            nn.Linear(d_clip, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # For VidSwin: 768 -> 512
        self.proj_motion = nn.Sequential(
            nn.Linear(d_swin, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        appearance_features: torch.Tensor,
        motion_features: torch.Tensor,
        appearance_mask: torch.Tensor = None,
        motion_mask: torch.Tensor = None,
    ):
        """
        Args:
            appearance_features: [B, T_a, d_clip]
            motion_features: [B, T_m, d_swin]
            appearance_mask: [B, T_a] bool, True=valid (optional)
            motion_mask: [B, T_m] bool, True=valid (optional)
        
        Returns:
            F_a_proj: [B, T_a, d_model]
            F_m_proj: [B, T_a, d_model]  (temporally aligned to T_a)
            aligned_mask: [B, T_a] (same as appearance_mask)
        """
        # Project to shared dimension
        F_a = self.proj_appearance(appearance_features)  # [B, T_a, d_model]
        F_m = self.proj_motion(motion_features)          # [B, T_m, d_model]

        # Temporally align motion features to appearance resolution
        T_a = F_a.shape[1]
        T_m = F_m.shape[1]

        if T_m != T_a:
            # Interpolate along temporal dimension
            # F_m: [B, T_m, d_model] -> permute -> [B, d_model, T_m] -> interpolate -> [B, d_model, T_a] -> permute
            F_m = F_m.permute(0, 2, 1)  # [B, d_model, T_m]
            F_m = F.interpolate(F_m, size=T_a, mode="linear", align_corners=False)
            F_m = F_m.permute(0, 2, 1)  # [B, T_a, d_model]

        return F_a, F_m, appearance_mask
