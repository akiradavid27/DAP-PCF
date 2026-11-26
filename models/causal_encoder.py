"""
Causal Temporal Transformer Encoder.

Module 3 of DAP-PCF.

Processes the action-grounded features F_s from the ACF module using
future-masked (causal) self-attention. Each temporal position can only
attend to itself and earlier positions, enforcing strict forward-only
reasoning.

This is architecturally consistent with the RC1 proof-of-concept
prototype's causal temporal transformer, but now operates on
action-grounded features instead of raw CLIP features.

The causal mask is critical for the DAP task:
- At observation ratio r=0.50, the model sees half the clip
- It must extrapolate from observed patterns, not reconstruct
- Causal masking forces this by preventing "peeking ahead"
- Even at r=1.00 (full observation), causality ensures the model
  builds a progressive understanding of action unfolding
"""

import torch
import torch.nn as nn

from models.positional_encoding import SinusoidalPositionalEncoding


class CausalTemporalEncoder(nn.Module):
    """
    Causal (future-masked) Transformer Encoder.
    
    Input:
        F_s: [B, T, d_model]  action-grounded features from ACF
        mask: [B, T] bool     valid position mask (optional)
    
    Output:
        H: [B, T, d_model]    predictive temporal representation
    """

    def __init__(
        self,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()
        self.d_model = d_model

        # Positional encoding
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_len, dropout=dropout
        )

        # Transformer encoder layers with causal masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,  # Pre-norm (consistent with ACF)
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.norm_out = nn.LayerNorm(d_model)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate a causal (lower-triangular) attention mask.
        
        Returns:
            mask: [seq_len, seq_len] float tensor
                  0.0 for positions that CAN attend
                  -inf for positions that CANNOT attend
        
        PyTorch convention: the mask is ADDED to attention scores,
        so -inf blocks attention and 0.0 allows it.
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"),
            diagonal=1,
        )
        return mask

    def forward(
        self,
        F_s: torch.Tensor,
        padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            F_s: [B, T, d_model] - action-grounded features
            padding_mask: [B, T] bool - True for VALID positions
        
        Returns:
            H: [B, T, d_model] - predictive temporal representation
        """
        T = F_s.shape[1]

        # Add positional encoding
        x = self.pos_encoding(F_s)  # [B, T, d_model]

        # Generate causal mask
        causal_mask = self._generate_causal_mask(T, F_s.device)  # [T, T]

        # Convert padding mask: PyTorch expects True=IGNORE
        src_key_padding_mask = None
        if padding_mask is not None:
            src_key_padding_mask = ~padding_mask  # [B, T]

        # Apply transformer encoder with causal masking
        H = self.transformer_encoder(
            x,
            mask=causal_mask,
            src_key_padding_mask=src_key_padding_mask,
        )

        H = self.norm_out(H)

        return H  # [B, T, d_model]
