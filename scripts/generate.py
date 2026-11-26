"""
Inference script for DAP-PCF.

Generates captions from a trained model and evaluates them.

Usage:
    # Generate + evaluate on test set
    python scripts/generate.py --config configs/ucf101_pcf.yaml --checkpoint checkpoints/best.pt

    # Generate with different observation ratio
    python scripts/generate.py --config configs/ucf101_pcf.yaml --checkpoint checkpoints/best.pt --obs-ratio 0.25

    # Include SBERT AP-line evaluation
    python scripts/generate.py --config configs/ucf101_pcf.yaml --checkpoint checkpoints/best.pt --ap-line
"""

import sys
import json
import argparse
from pathlib import Path

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.checkpoint import load_checkpoint
from data.vocabulary import Vocabulary, SOS_IDX, EOS_IDX
from data.base_dataset import collate_fn
from data.ucf101_dap import UCF101DAPDataset
from models.dap_pcf import build_model_from_config
from evaluation.caption_metrics import compute_caption_metrics, format_metrics


def main():
    parser = argparse.ArgumentParser(description="Generate captions with DAP-PCF")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--obs-ratio", type=float, default=None,
                        help="Override observation ratio from config")
    parser.add_argument("--ap-line", action="store_true",
                        help="Run SBERT AP-line evaluation")
    parser.add_argument("--output", type=str, default=None,
                        help="Save predictions to JSON file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # Override observation ratio if specified
    obs_ratio = args.obs_ratio if args.obs_ratio is not None else cfg.dataset.observation_ratio
    cfg.dataset.observation_ratio = obs_ratio

    print(f"\n{'='*60}")
    print(f"  DAP-PCF Inference")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  Split: {args.split} | Obs. ratio: {obs_ratio}")
    print(f"{'='*60}\n")

    # Load vocabulary
    vocab_path = Path(cfg.paths.vocab_dir) / f"{cfg.dataset.name}_vocab.json"
    vocab = Vocabulary.load(str(vocab_path))

    # Build model
    model = build_model_from_config(cfg, vocab.size)
    model = model.to(device)
    load_checkpoint(args.checkpoint, model, device=device)
    model.eval()

    # Build test dataset
