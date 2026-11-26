"""
SBERT Evaluation Bridge for AP-line Metrics.

Implements the cross-paradigm evaluation from Estevam et al. (2024):
    Generated caption -> SBERT encoding -> nearest-neighbor search
    over action label encodings -> Top-1/Top-5 accuracy

This is EXTERNAL evaluation only. It is NOT part of the model
architecture or training loop. It operates post-hoc on generated captions.

Usage:
    from evaluation.sbert_bridge import SBERTBridge
    
    bridge = SBERTBridge(class_labels=["archery", "basketball", ...])
    results = bridge.evaluate(
        predictions={"clip_001": "a man shoots an arrow"},
        ground_truth_labels={"clip_001": "archery"},
    )
    # {'top1_accuracy': 0.65, 'top5_accuracy': 0.89}
"""

import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm


class SBERTBridge:
    """
    SBERT-based evaluation bridge for cross-paradigm comparison
    between descriptive captions and discrete action labels.
    """

    def __init__(
        self,
        class_labels: List[str],
        sbert_model_name: str = "paraphrase-distilroberta-base-v2",
        device: str = "cpu",
    ):
        """
        Args:
            class_labels: List of action class label strings (e.g., UCF101's 101 labels).
            sbert_model_name: Sentence-BERT model name from sentence-transformers.
            device: Device for SBERT inference.
        """
        self.class_labels = class_labels
        self.device = device

        print(f"[SBERTBridge] Loading model: {sbert_model_name}")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Run: pip install sentence-transformers"
            )

        self.model = SentenceTransformer(sbert_model_name, device=device)

        # Pre-encode all class labels (done once)
        print(f"[SBERTBridge] Encoding {len(class_labels)} class labels...")
        # Format labels nicely: "ApplyEyeMakeup" -> "apply eye makeup"
        formatted_labels = [self._format_label(label) for label in class_labels]
        self.label_embeddings = self.model.encode(
            formatted_labels, convert_to_numpy=True, show_progress_bar=False
        )
        # Normalize for cosine similarity
        norms = np.linalg.norm(self.label_embeddings, axis=1, keepdims=True)
        self.label_embeddings = self.label_embeddings / (norms + 1e-8)

        print(f"[SBERTBridge] Ready. Label embedding shape: {self.label_embeddings.shape}")

    @staticmethod
    def _format_label(label: str) -> str:
        """
        Convert CamelCase or underscore label to readable text.
        "ApplyEyeMakeup" -> "apply eye makeup"
        "balance_beam" -> "balance beam"
        """
        import re
        # Handle CamelCase
        label = re.sub(r"([a-z])([A-Z])", r"\1 \2", label)
        # Handle underscores
        label = label.replace("_", " ")
        return label.lower().strip()

    def predict_label(self, caption: str, top_k: int = 5) -> List[tuple]:
        """
        Predict action class from a generated caption via cosine similarity.
        
        Args:
            caption: Generated caption string.
            top_k: Number of top predictions to return.
        
        Returns:
            List of (label, similarity_score) tuples, sorted by score descending.
        """
        # Encode caption
        caption_embedding = self.model.encode(
            [caption], convert_to_numpy=True, show_progress_bar=False
        )
        caption_embedding = caption_embedding / (
            np.linalg.norm(caption_embedding, axis=1, keepdims=True) + 1e-8
        )

        # Cosine similarity against all labels
        similarities = (caption_embedding @ self.label_embeddings.T).squeeze(0)

        # Top-k indices
        top_k_indices = np.argsort(similarities)[-top_k:][::-1]

        results = [
            (self.class_labels[idx], float(similarities[idx]))
            for idx in top_k_indices
        ]
        return results

    def evaluate(
        self,
        predictions: Dict[str, str],
        ground_truth_labels: Dict[str, str],
        show_progress: bool = True,
    ) -> Dict[str, float]:
        """
        Evaluate Top-1 and Top-5 accuracy.
        
        Args:
            predictions: Dict mapping clip_id -> generated caption.
            ground_truth_labels: Dict mapping clip_id -> ground-truth class label.
            show_progress: Show tqdm progress bar.
        
        Returns:
            Dict with 'top1_accuracy' and 'top5_accuracy'.
        """
        correct_top1 = 0
        correct_top5 = 0
        total = 0

        clip_ids = [cid for cid in predictions if cid in ground_truth_labels]
        iterator = tqdm(clip_ids, desc="SBERT evaluation", disable=not show_progress)

        for clip_id in iterator:
            caption = predictions[clip_id]
            gt_label = ground_truth_labels[clip_id]

            top_preds = self.predict_label(caption, top_k=5)
            predicted_labels = [label for label, _ in top_preds]

            if predicted_labels[0] == gt_label:
                correct_top1 += 1
            if gt_label in predicted_labels:
                correct_top5 += 1
            total += 1

        results = {
            "top1_accuracy": correct_top1 / total if total > 0 else 0.0,
            "top5_accuracy": correct_top5 / total if total > 0 else 0.0,
            "total_evaluated": total,
        }

        print(f"[SBERTBridge] Top-1: {results['top1_accuracy']:.4f} | "
              f"Top-5: {results['top5_accuracy']:.4f} | "
              f"N={total}")

        return results
