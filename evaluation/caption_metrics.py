"""
Video Captioning Evaluation Metrics (VC-line).

Wraps pycocoevalcap to compute BLEU@{1,2,3,4}, METEOR, ROUGE-L, and CIDEr.
CIDEr is the primary metric.

Usage:
    from evaluation.caption_metrics import compute_caption_metrics
    
    predictions = {"clip_001": "a man shoots an arrow", ...}
    references  = {"clip_001": ["a man shoots an arrow with a bow"], ...}
    
    metrics = compute_caption_metrics(predictions, references)
"""

from typing import Dict, List


def compute_caption_metrics(
    predictions: Dict[str, str],
    references: Dict[str, List[str]],
) -> Dict[str, float]:
    """
    Compute captioning metrics.
    
    Args:
        predictions: Dict mapping clip_id -> generated caption string.
        references: Dict mapping clip_id -> list of reference caption strings.
    
    Returns:
        Dict with metric names as keys and float scores as values.
    """
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError:
        print("[Warning] pycocoevalcap not available. Attempting nltk-based fallback.")
        return _compute_nltk_fallback(predictions, references)

    gts = {}
    res = {}
    for clip_id in predictions:
        if clip_id in references:
            gts[clip_id] = references[clip_id]
            res[clip_id] = [predictions[clip_id]]

    if len(gts) == 0:
        print("[Warning] No matching clip_ids between predictions and references")
        return {}

    scorers = [
        (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
        (Meteor(), "METEOR"),
        (Rouge(), "ROUGE_L"),
        (Cider(), "CIDEr"),
    ]

    metrics = {}
    
    # METEOR can hang on large datasets due to Java subprocess
    if len(gts) > 5000:
        print(f"[Warning] Skipping in-line METEOR for {len(gts)} samples. Use compute_meteor.py offline.")
        scorers = [
            (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr"),
        ]
        metrics["METEOR"] = -1.0
    else:
        scorers = [
            (Bleu(4), ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4"]),
            (Meteor(), "METEOR"),
            (Rouge(), "ROUGE_L"),
            (Cider(), "CIDEr"),
        ]
    
    for scorer, name in scorers:
        try:
            score, _ = scorer.compute_score(gts, res)
            if isinstance(name, list):
                for n, s in zip(name, score):
                    metrics[n] = float(s)
            else:
                metrics[name] = float(score)
        except Exception as e:
            print(f"[Warning] Error computing {name}: {e}")
            if isinstance(name, list):
                for n in name:
                    metrics[n] = 0.0
            else:
                metrics[name] = 0.0

    return metrics


def _compute_nltk_fallback(
    predictions: Dict[str, str],
    references: Dict[str, List[str]],
) -> Dict[str, float]:
    """Fallback metric computation using nltk when pycocoevalcap is unavailable."""
    try:
        from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
    except ImportError:
        print("[Error] Neither pycocoevalcap nor nltk available. Cannot compute metrics.")
        return {}

    refs_list = []
    hyps_list = []
    for clip_id in predictions:
        if clip_id in references:
            refs_list.append([ref.split() for ref in references[clip_id]])
            hyps_list.append(predictions[clip_id].split())

    smooth = SmoothingFunction().method1
    metrics = {}
    for n in range(1, 5):
        weights = tuple([1.0 / n] * n + [0.0] * (4 - n))
        score = corpus_bleu(refs_list, hyps_list, weights=weights,
                           smoothing_function=smooth)
        metrics[f"BLEU_{n}"] = float(score)

    return metrics


def format_metrics(metrics: Dict[str, float]) -> str:
    """Format metrics dict into a readable string."""
    parts = []
    order = ["BLEU_1", "BLEU_2", "BLEU_3", "BLEU_4", "METEOR", "ROUGE_L", "CIDEr"]
    for key in order:
        if key in metrics:
            parts.append(f"{key}: {metrics[key]:.4f}")
    for key, val in metrics.items():
        if key not in order:
            parts.append(f"{key}: {val:.4f}")
    return " | ".join(parts)
