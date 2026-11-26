"""
Training script for DAP-PCF.

Usage:
    python scripts/train.py --config configs/ucf101_pcf.yaml
    python scripts/train.py --config configs/activitynet_pcf.yaml
    python scripts/train.py --config configs/ucf101_pcf.yaml --resume checkpoints/last.pt

Features:
    - tqdm progress bars for epochs, batches, and validation
    - Early stopping on validation CIDEr
    - Mixed precision training (FP16)
    - TensorBoard logging
    - Checkpoint saving (best + periodic)
    - Config saved alongside checkpoint for reproducibility
"""

import os
import sys
import time
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config, save_config
from utils.checkpoint import save_checkpoint, load_checkpoint
from data.vocabulary import Vocabulary, PAD_IDX, SOS_IDX, EOS_IDX
from data.base_dataset import collate_fn
from data.ucf101_dap import UCF101DAPDataset
from models.dap_pcf import build_model_from_config
from evaluation.caption_metrics import compute_caption_metrics, format_metrics


def build_dataset(cfg, vocab, split):
    """Build dataset based on config."""
    name = cfg.dataset.name

    # Get mixed_ratios from config (None if not set or null)
    mixed_ratios = getattr(cfg.dataset, 'mixed_ratios', None)
    # YAML null becomes Python None; ensure list or None
