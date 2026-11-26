"""
Build vocabulary from dataset captions.

Usage:
    python scripts/build_vocab.py --config configs/ucf101_pcf.yaml
    python scripts/build_vocab.py --config configs/ucf101_pcf.yaml --min-freq 3

Reads the annotation JSON and builds a vocabulary from all captions.
Saves to the vocab_dir specified in the config.
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_config
from data.vocabulary import Vocabulary


def main():
    parser = argparse.ArgumentParser(description="Build vocabulary from dataset captions")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--min-freq", type=int, default=2,
                        help="Minimum word frequency to include (default: 2)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Load captions based on dataset type
    dataset_name = cfg.dataset.name
    annotations_root = Path(cfg.paths.annotations_root)

