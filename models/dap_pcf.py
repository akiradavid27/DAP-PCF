"""
DAP-PCF: Descriptive Action Prediction via Progressive Cross-Modal Fusion.

The model combines:
    1. temporal alignment of frozen offline CLIP and VidSwin features;
    2. progressive appearance-motion fusion;
    3. a causal temporal Transformer encoder; and
    4. an autoregressive Transformer decoder.

Fusion modes:
    pcf   - constant-resolution progressive fusion (pool_factor=1);
    hpcf  - hierarchical progressive fusion with temporal pooling;
    concat - direct appearance-motion concatenation ablation.

The "pcf" mode intentionally uses the same released progressive-fusion
implementation as "hpcf" with pool_factor=1, preserving the computation used
for the reported constant-resolution experiments.
"""

import torch
import torch.nn as nn

from models.feature_extractors import TemporalAlignment
from models.causal_encoder import CausalTemporalEncoder
from models.decoder import CaptionDecoder


class DAPPCF(nn.Module):
    """
    Complete DAP-PCF model.
    
    This class is deliberately thin — it instantiates the four modules
    and defines the forward pass. All complexity lives in the modules.
    """

    def __init__(
        self,
        vocab_size: int,
        d_clip: int = 512,
        d_swin: int = 768,
        d_model: int = 512,
        # PCF config
        fusion_num_heads: int = 8,
        fusion_d_ff: int = 2048,
        fusion_dropout: float = 0.1,
        # Encoder config
        enc_num_layers: int = 4,
        enc_num_heads: int = 8,
        enc_d_ff: int = 2048,
        enc_dropout: float = 0.1,
        # Decoder config
        dec_num_layers: int = 4,
        dec_num_heads: int = 8,
        dec_d_ff: int = 2048,
        dec_dropout: float = 0.1,
        dec_max_len: int = 50,
        pad_idx: int = 0,
        # Alignment config
        align_dropout: float = 0.1,
        # Ablation flags
        use_motion: bool = True,
        use_bidirectional: bool = True,
        # Fusion type selection
        fusion_type: str = "pcf",      # "pcf", "hpcf", or "concat"
        # HPCF config (only used when fusion_type="hpcf")
        fusion_num_stages: int = 3,
        fusion_pool_factor: int = 1,
    ):
        super().__init__()
        self.use_motion = use_motion
        self.fusion_type = fusion_type

        # Module 1: Temporal Alignment (projection layers only)
        self.alignment = TemporalAlignment(
            d_clip=d_clip,
            d_swin=d_swin,
            d_model=d_model,
            dropout=align_dropout,
        )

        # Module 2: Fusion
        if not use_motion:
            self.fusion = None
        elif fusion_type in {"pcf", "hpcf"}:
            from models.hpcf_module import HierarchicalProgressiveCrossModalFusion

            pool_factor = 1 if fusion_type == "pcf" else fusion_pool_factor
            if fusion_type == "hpcf" and pool_factor <= 1:
                raise ValueError("HPCF requires fusion.pool_factor > 1.")

            self.fusion = HierarchicalProgressiveCrossModalFusion(
                d_model=d_model,
                num_heads=fusion_num_heads,
                d_ff=fusion_d_ff,
                dropout=fusion_dropout,
                num_stages=fusion_num_stages,
                pool_factor=pool_factor,
                bidirectional=use_bidirectional,
            )
        elif fusion_type == "concat":
            self.fusion = None
            self.concat_proj = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.LayerNorm(d_model),
                nn.Dropout(fusion_dropout),
            )
        else:
            raise ValueError(
                f"Unknown fusion_type '{fusion_type}'. "
                "Expected one of: pcf, hpcf, concat."
            )

        # Module 3: Causal Temporal Encoder
        self.encoder = CausalTemporalEncoder(
            d_model=d_model,
            num_layers=enc_num_layers,
            num_heads=enc_num_heads,
            d_ff=enc_d_ff,
            dropout=enc_dropout,
        )

        # Module 4: Autoregressive Decoder
        self.decoder = CaptionDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            num_layers=dec_num_layers,
            num_heads=dec_num_heads,
            d_ff=dec_d_ff,
            dropout=dec_dropout,
            max_len=dec_max_len,
            pad_idx=pad_idx,
        )

    def forward(
        self,
        appearance_features: torch.Tensor,
        motion_features: torch.Tensor,
        caption_tokens: torch.Tensor,
        appearance_mask: torch.Tensor = None,
        motion_mask: torch.Tensor = None,
        scheduled_sampling_prob: float = 0.0,
    ) -> torch.Tensor:
        """
        Training forward pass.
        
        Args:
            appearance_features: [B, T_a, d_clip] - precomputed CLIP features
            motion_features:     [B, T_m, d_swin] - precomputed VidSwin features
            caption_tokens:      [B, L]            - target caption tokens
            appearance_mask:     [B, T_a] bool     - valid positions (optional)
            motion_mask:         [B, T_m] bool     - valid positions (optional)
            scheduled_sampling_prob: float          - probability of using model's
                                                      own prediction at each step.
                                                      0.0 = pure teacher forcing.
        
        Returns:
            logits: [B, L, vocab_size] - prediction scores at each token position
        """
        # Module 1: Project and align
        F_a, F_m, aligned_mask = self.alignment(
            appearance_features, motion_features,
            appearance_mask, motion_mask,
        )

        # Module 2: Fusion (depends on ablation flags)
        F_s = self._fuse(F_a, F_m, aligned_mask)

        # Module 3: Causal temporal encoding
        H = self.encoder(F_s, padding_mask=aligned_mask)

        # Module 4: Decode to caption
        if scheduled_sampling_prob > 0.0:
            logits = self.decoder.forward_scheduled(
                H, caption_tokens, encoder_mask=aligned_mask,
                sampling_prob=scheduled_sampling_prob,
            )
        else:
            logits = self.decoder(H, caption_tokens, encoder_mask=aligned_mask)

        return logits

    def _fuse(self, F_a, F_m, mask):
        """
        Apply the appropriate fusion strategy based on ablation flags.
        
        Routes to progressive fusion, concatenation, or appearance-only depending on config.
        All fusion modules share the same interface: (F_a, F_m, mask) -> F_s
        """
        if not self.use_motion:
            return F_a
        elif self.fusion is not None:
            return self.fusion(F_a, F_m, mask=mask)
        else:
            combined = torch.cat([F_a, F_m], dim=-1)
            return self.concat_proj(combined)

    @torch.no_grad()
    def generate(
        self,
        appearance_features: torch.Tensor,
        motion_features: torch.Tensor,
        appearance_mask: torch.Tensor = None,
        motion_mask: torch.Tensor = None,
        max_len: int = 30,
        sos_idx: int = 1,
        eos_idx: int = 2,
        beam_size: int = 1,
        length_penalty: float = 0.7,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        """
        Inference: generate captions autoregressively.
        
        Args:
            appearance_features: [B, T_a, d_clip]
            motion_features:     [B, T_m, d_swin]
            appearance_mask:     [B, T_a] bool
            motion_mask:         [B, T_m] bool
            max_len: Maximum tokens to generate
            sos_idx: Start-of-sentence token index
            eos_idx: End-of-sentence token index
            beam_size: 1 = greedy, >1 = beam search
            length_penalty: Penalizes short sequences (beam search only)
            repetition_penalty: Penalizes repeated tokens
        
        Returns:
            generated: [B, max_len] - generated token indices
        """
        # Modules 1-3 (same as training, but no caption input)
        F_a, F_m, aligned_mask = self.alignment(
            appearance_features, motion_features,
            appearance_mask, motion_mask,
        )
        F_s = self._fuse(F_a, F_m, aligned_mask)
        H = self.encoder(F_s, padding_mask=aligned_mask)

        # Module 4: Autoregressive generation
        return self.decoder.generate(
            H, encoder_mask=aligned_mask,
            max_len=max_len, sos_idx=sos_idx, eos_idx=eos_idx,
            beam_size=beam_size, length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
        )

    def count_parameters(self) -> dict:
        """Count trainable and total parameters per module."""
        modules = {
            "alignment": self.alignment,
            "encoder": self.encoder,
            "decoder": self.decoder,
        }
        if self.fusion is not None:
            modules[f"fusion ({self.fusion_type})"] = self.fusion
        if hasattr(self, 'concat_proj'):
            modules["concat_proj"] = self.concat_proj
        stats = {}
        total_trainable = 0
        total_all = 0
        for name, module in modules.items():
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            all_params = sum(p.numel() for p in module.parameters())
            stats[name] = {"trainable": trainable, "total": all_params}
            total_trainable += trainable
            total_all += all_params
        stats["TOTAL"] = {"trainable": total_trainable, "total": total_all}
        return stats


def build_model_from_config(cfg, vocab_size: int) -> DAPPCF:
    """Build a DAP-PCF model from a released configuration."""

    fusion_type = getattr(cfg.model, "fusion_type", "pcf")
    fusion_cfg = cfg.model.fusion

    model = DAPPCF(
        vocab_size=vocab_size,
        d_clip=cfg.features.clip_dim,
        d_swin=cfg.features.vidswin_dim,
        d_model=cfg.model.d_model,
        fusion_num_heads=fusion_cfg.num_heads,
        fusion_d_ff=fusion_cfg.d_ff,
        fusion_dropout=fusion_cfg.dropout,
        enc_num_layers=cfg.model.encoder.num_layers,
        enc_num_heads=cfg.model.encoder.num_heads,
        enc_d_ff=cfg.model.encoder.d_ff,
        enc_dropout=cfg.model.encoder.dropout,
        dec_num_layers=cfg.model.decoder.num_layers,
        dec_num_heads=cfg.model.decoder.num_heads,
        dec_d_ff=cfg.model.decoder.d_ff,
        dec_dropout=cfg.model.decoder.dropout,
        dec_max_len=cfg.dataset.max_caption_length,
        pad_idx=0,
        align_dropout=cfg.model.alignment.dropout,
        use_motion=cfg.model.ablation.use_motion,
        use_bidirectional=getattr(cfg.model.ablation, "use_bidirectional", True),
        fusion_type=fusion_type,
        fusion_num_stages=fusion_cfg.num_stages,
        fusion_pool_factor=getattr(fusion_cfg, "pool_factor", 1),
    )

    flags = []
    if not cfg.model.ablation.use_motion:
        flags.append("APPEARANCE_ONLY")
    if fusion_type == "concat":
        flags.append("CONCAT")
    if not getattr(cfg.model.ablation, "use_bidirectional", True):
        flags.append("MOTION_ONLY_ATTENTION")

    if flags:
        print(f"[Model] Ablation mode: {', '.join(flags)}")
    else:
        print(f"[Model] Fusion: {fusion_type.upper()}")

    return model
