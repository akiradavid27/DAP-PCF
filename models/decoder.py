"""
Autoregressive Transformer Decoder.

Module 4 of DAP-PCF.

Generates descriptive captions token by token, conditioned on the
predictive temporal representation H from the Causal Temporal Encoder.

Architecture per layer:
    1. Masked self-attention over previously generated tokens
    2. Cross-attention: token queries attend to encoder output H
    3. Feed-forward network

During training: teacher forcing (ground-truth prefix as input).
During inference: autoregressive generation (greedy or beam search).
"""

import torch
import torch.nn as nn

from models.positional_encoding import SinusoidalPositionalEncoding


class CaptionDecoder(nn.Module):
    """
    Autoregressive transformer decoder for caption generation.
    
    Input:
        H: [B, T, d_model]              encoder output (predictive features)
        caption_tokens: [B, L]           target token indices (training)
        encoder_mask: [B, T] bool        valid encoder positions
    
    Output:
        logits: [B, L, vocab_size]       unnormalized scores over vocabulary
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        max_len: int = 50,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_idx = pad_idx

        # Token embedding
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=pad_idx,
        )

        # Positional encoding for token positions
        self.pos_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_len, dropout=dropout
        )

        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_layers
        )

        self.norm_out = nn.LayerNorm(d_model)

        # Output projection to vocabulary
        self.output_proj = nn.Linear(d_model, vocab_size)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Causal mask for autoregressive decoding."""
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float("-inf"),
            diagonal=1,
        )
        return mask

    def forward(
        self,
        encoder_output: torch.Tensor,
        caption_tokens: torch.Tensor,
        encoder_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass for training with teacher forcing.
        
        Args:
            encoder_output: [B, T, d_model] - from causal temporal encoder
            caption_tokens: [B, L] - target token indices (including <SOS>)
            encoder_mask: [B, T] bool - True for valid encoder positions
        
        Returns:
            logits: [B, L, vocab_size] - scores over vocabulary at each position
        """
        B, L = caption_tokens.shape
        device = caption_tokens.device

        # Embed tokens and add positional encoding
        token_embeds = self.token_embedding(caption_tokens)  # [B, L, d_model]
        token_embeds = self.pos_encoding(token_embeds)       # [B, L, d_model]

        # Causal mask for self-attention (autoregressive)
        tgt_mask = self._generate_causal_mask(L, device)  # [L, L]

        # Padding mask for target tokens
        tgt_key_padding_mask = (caption_tokens == self.pad_idx)  # [B, L], True=ignore

        # Memory key padding mask (encoder positions)
        memory_key_padding_mask = None
        if encoder_mask is not None:
            memory_key_padding_mask = ~encoder_mask  # [B, T], True=ignore

        # Decode
        decoded = self.transformer_decoder(
            tgt=token_embeds,
            memory=encoder_output,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        decoded = self.norm_out(decoded)

        # Project to vocabulary
        logits = self.output_proj(decoded)  # [B, L, vocab_size]

        return logits

    def forward_scheduled(
        self,
        encoder_output: torch.Tensor,
        caption_tokens: torch.Tensor,
        encoder_mask: torch.Tensor = None,
        sampling_prob: float = 0.0,
    ) -> torch.Tensor:
        """
        Forward pass with scheduled sampling.
        
        With probability sampling_prob, each token position uses the model's
        own previous prediction instead of the ground-truth token. This
        bridges the train-inference gap by exposing the decoder to its own
        errors during training.
        
        When sampling_prob=0.0, this is identical to pure teacher forcing.
        When sampling_prob=1.0, this is fully autoregressive (like inference).
        Typical training: linearly increase from 0.0 to 0.25-0.30 over epochs.
        
        Args:
            encoder_output: [B, T, d_model]
            caption_tokens: [B, L] - ground-truth token indices
            encoder_mask: [B, T] bool
            sampling_prob: probability of using model's own prediction at each step
        
        Returns:
            logits: [B, L, vocab_size]
        """
        import random

        if sampling_prob <= 0.0:
            # Pure teacher forcing — use the fast parallel forward
            return self.forward(encoder_output, caption_tokens, encoder_mask)

        B, L = caption_tokens.shape
        device = caption_tokens.device

        memory_key_padding_mask = None
        if encoder_mask is not None:
            memory_key_padding_mask = ~encoder_mask

        # Build the input sequence token by token, mixing ground-truth
        # and model predictions according to sampling_prob
        # Start with the first token (always <SOS>, always ground-truth)
        input_tokens = caption_tokens[:, :1]  # [B, 1] — <SOS>

        all_logits = []

        for t in range(L - 1):
            # Embed current input sequence
            token_embeds = self.token_embedding(input_tokens)
            token_embeds = self.pos_encoding(token_embeds)

            # Causal mask for current length
            tgt_mask = self._generate_causal_mask(input_tokens.size(1), device)
            tgt_key_padding_mask = (input_tokens == self.pad_idx)

            # Decode
            decoded = self.transformer_decoder(
                tgt=token_embeds,
                memory=encoder_output,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
            decoded = self.norm_out(decoded)
            step_logits = self.output_proj(decoded[:, -1:, :])  # [B, 1, vocab_size]
            all_logits.append(step_logits)

            # Decide next input token: ground-truth or model prediction
            if t + 1 < L - 1:  # Not the last step
                if random.random() < sampling_prob:
                    # Use model's own prediction
                    next_token = step_logits.argmax(dim=-1)  # [B, 1]
                else:
                    # Use ground-truth
                    next_token = caption_tokens[:, t + 1:t + 2]  # [B, 1]
                input_tokens = torch.cat([input_tokens, next_token], dim=1)

        logits = torch.cat(all_logits, dim=1)  # [B, L-1, vocab_size]

        # Pad to match expected output length if needed
        if logits.size(1) < L:
            pad_logits = torch.zeros(B, L - logits.size(1), logits.size(2), device=device)
            logits = torch.cat([logits, pad_logits], dim=1)

        return logits[:, :L, :]

    @torch.no_grad()
    def generate(
        self,
        encoder_output: torch.Tensor,
        encoder_mask: torch.Tensor = None,
        max_len: int = 30,
        sos_idx: int = 1,
        eos_idx: int = 2,
        beam_size: int = 1,
        length_penalty: float = 0.7,
        repetition_penalty: float = 1.2,
    ) -> torch.Tensor:
        """
        Generate captions via greedy decoding or beam search.
        
        Args:
            encoder_output: [B, T, d_model]
            encoder_mask: [B, T] bool
            max_len: Maximum tokens to generate
            sos_idx: Start-of-sentence token index
            eos_idx: End-of-sentence token index
            beam_size: 1 = greedy, >1 = beam search
            length_penalty: Penalizes short sequences (applied as length^penalty divisor)
            repetition_penalty: Penalizes repeated tokens (multiplies logits of seen tokens)
        
        Returns:
            generated: [B, max_len] - generated token indices
        """
        if beam_size <= 1:
            return self._generate_greedy(
                encoder_output, encoder_mask, max_len,
                sos_idx, eos_idx, repetition_penalty,
            )
        else:
            return self._generate_beam(
                encoder_output, encoder_mask, max_len,
                sos_idx, eos_idx, beam_size, length_penalty, repetition_penalty,
            )

    def _generate_greedy(self, encoder_output, encoder_mask, max_len,
                         sos_idx, eos_idx, repetition_penalty):
        """Greedy decoding (original behavior)."""
        B = encoder_output.shape[0]
        device = encoder_output.device

        generated = torch.full((B, 1), sos_idx, dtype=torch.long, device=device)

        for _ in range(max_len - 1):
            logits = self.forward(encoder_output, generated, encoder_mask)
            next_token_logits = logits[:, -1, :]  # [B, vocab_size]

            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for b in range(B):
                    for prev_token in generated[b]:
                        if prev_token.item() not in (self.pad_idx, sos_idx):
                            next_token_logits[b, prev_token] /= repetition_penalty

            next_token = next_token_logits.argmax(-1)  # [B]
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            if (next_token == eos_idx).all():
                break

        if generated.shape[1] < max_len:
            padding = torch.full(
                (B, max_len - generated.shape[1]),
                self.pad_idx, dtype=torch.long, device=device,
            )
            generated = torch.cat([generated, padding], dim=1)

        return generated[:, :max_len]

    def _generate_beam(self, encoder_output, encoder_mask, max_len,
                       sos_idx, eos_idx, beam_size, length_penalty, repetition_penalty):
        """
        Beam search decoding.
        
        Processes each sample in the batch independently with beam search,
        then collects the best sequence from each.
        """
        B = encoder_output.shape[0]
        device = encoder_output.device
        results = []

        for b in range(B):
            # Single sample: [1, T, d_model]
            enc_out = encoder_output[b:b+1]
            enc_mask = encoder_mask[b:b+1] if encoder_mask is not None else None

            # Each beam: (sequence_tensor, cumulative_log_prob, is_done)
            beams = [(
                torch.full((1, 1), sos_idx, dtype=torch.long, device=device),
                0.0,
                False,
            )]

            completed = []

            for step in range(max_len - 1):
                all_candidates = []

                for seq, score, done in beams:
                    if done:
                        completed.append((seq, score))
                        continue

                    # Forward through decoder
                    logits = self.forward(enc_out, seq, enc_mask)
                    next_logits = logits[0, -1, :]  # [vocab_size]

                    # Apply repetition penalty
                    if repetition_penalty != 1.0:
                        for prev_token in seq[0]:
                            if prev_token.item() not in (self.pad_idx, sos_idx):
                                next_logits[prev_token] /= repetition_penalty

                    log_probs = torch.log_softmax(next_logits, dim=-1)

                    # Get top-k candidates
                    topk_log_probs, topk_indices = log_probs.topk(beam_size)

                    for k in range(beam_size):
                        token = topk_indices[k].item()
                        token_log_prob = topk_log_probs[k].item()
                        new_score = score + token_log_prob

                        new_seq = torch.cat([
                            seq,
                            torch.full((1, 1), token, dtype=torch.long, device=device),
                        ], dim=1)

                        if token == eos_idx:
                            # Apply length penalty: score / length^penalty
                            seq_len = new_seq.shape[1]
                            penalized_score = new_score / (seq_len ** length_penalty)
                            completed.append((new_seq, penalized_score))
                        else:
                            all_candidates.append((new_seq, new_score, False))

                if not all_candidates:
                    break

                # Keep top beam_size candidates
                all_candidates.sort(key=lambda x: x[1], reverse=True)
                beams = all_candidates[:beam_size]

            # Add any remaining incomplete beams
            for seq, score, done in beams:
                seq_len = seq.shape[1]
                penalized_score = score / (seq_len ** length_penalty)
                completed.append((seq, penalized_score))

            # Select best completed sequence
            if completed:
                completed.sort(key=lambda x: x[1], reverse=True)
                best_seq = completed[0][0].squeeze(0)  # [seq_len]
            else:
                best_seq = torch.full((1,), sos_idx, dtype=torch.long, device=device)

            # Pad to max_len
            if best_seq.shape[0] < max_len:
                padding = torch.full(
                    (max_len - best_seq.shape[0],),
                    self.pad_idx, dtype=torch.long, device=device,
                )
                best_seq = torch.cat([best_seq, padding])

            results.append(best_seq[:max_len])

        return torch.stack(results)  # [B, max_len]
