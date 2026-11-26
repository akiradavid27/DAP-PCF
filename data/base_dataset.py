"""
Base dataset utilities for DAP-PCF.

This module provides shared loading, temporal alignment, and caption-processing
utilities for the released UCF101-DAP and ActivityNet-Captions pipelines.

UCF101-DAP partial-observation experiments use ratio-specific feature files
extracted from raw-frame prefixes before backbone inference. The dataset loader
therefore receives already bounded appearance and motion features and does not
truncate full-video features at load time.
"""

import torch
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, List, Optional

from data.vocabulary import Vocabulary


class BaseDataset(Dataset, ABC):
    """
    Shared dataset base class for the released DAP-PCF pipeline.

    UCF101-DAP samples reference ratio-specific appearance and motion feature
    files produced from raw-frame prefixes before backbone inference.
    ActivityNet-Captions samples reference timestamp-bounded segment features.

    The base class loads the feature paths supplied by each dataset loader,
    aligns appearance and motion temporally, and processes target captions.
    """

    # Observation protocol constants
    FRAME_BOUNDED_PROTOCOL = "frame_bounded_observation"

    def __init__(
        self,
        features_root: str,
        vocab: Vocabulary,
        split: str = "train",
        observation_ratio: float = 1.0,
        max_caption_length: int = 30,
        data_fraction: float = 1.0,
        mixed_ratios: list = None,
    ):
        """
        Args:
            features_root: Directory containing precomputed .pt feature files.
                        appearance/ and motion/ subdirs.
            vocab: Vocabulary instance for caption tokenization.
            split: Dataset split ("train", "val", "test").
            observation_ratio: Fraction of temporal features to use (0.25, 0.5, 1.0).
                               Used as fixed ratio for val/test, or when
                               mixed_ratios is None.
            max_caption_length: Maximum caption length in tokens.
            data_fraction: Fraction of dataset to use (for debugging).
            mixed_ratios: List of ratios to randomly sample from during training.
                          e.g., [0.25, 0.50, 1.0]. If None, uses fixed
                          observation_ratio. Only active when split="train".
                                  compatibility.
        """
        super().__init__()
        self.features_root = Path(features_root)
        self.vocab = vocab
        self.split = split
        self.observation_ratio = observation_ratio
        self.max_caption_length = max_caption_length
        self.data_fraction = data_fraction
        self.observation_protocol = observation_protocol

        # Mixed ratio training: randomly sample ratio per sample during training.
        # For val/test, always use the fixed observation_ratio.
        self.mixed_ratios = mixed_ratios if (mixed_ratios and split == "train") else None

        # Subclass fills this via _load_annotations()
        self.samples: List[Dict[str, Any]] = []
        self._load_annotations()

        # Apply data fraction for debugging
        if data_fraction < 1.0:
            n = max(1, int(len(self.samples) * data_fraction))
            self.samples = self.samples[:n]
            print(f"[{self.__class__.__name__}] Using {n}/{len(self.samples)} "
                  f"samples ({data_fraction*100:.0f}%)")

        ratio_info = (f"mixed_ratios={self.mixed_ratios}" if self.mixed_ratios
                     else f"observation_ratio={observation_ratio}")
        print(f"[{self.__class__.__name__}] {split}: {len(self.samples)} samples, "
              f"{ratio_info}, protocol={observation_protocol}")

    @abstractmethod
    def _load_annotations(self):
        """
        Load dataset-specific annotations and populate self.samples.

        contain at minimum:
            - "clip_id":               unique string identifier
            - "caption":               raw caption string
            - "class_label":           action class label (or "" if N/A)
            - "appearance_feat_path":  Path to CLIP feature .pt file
            - "motion_feat_path":      Path to VidSwin feature .pt file

        entries with per-ratio dicts:
            - "clip_id":                unique string identifier
            - "caption":                raw caption string
            - "class_label":            action class label (or "" if N/A)
            - "appearance_feat_paths":  {0.25: Path, 0.50: Path, 1.00: Path}
            - "motion_feat_paths":      {0.25: Path, 0.50: Path, 1.00: Path}
        """
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]

        # Determine observation ratio for this sample
        if self.mixed_ratios is not None:
            # Training with mixed ratios: randomly pick one per sample
            import random
            current_ratio = random.choice(self.mixed_ratios)
        else:
            current_ratio = self.observation_ratio

        # ----------------------------------------------------------------
        # No slicing is applied; the features physically represent only the
        # observed prefix of the video.
        # ----------------------------------------------------------------
        if self.observation_protocol == self.FRAME_BOUNDED_PROTOCOL:
            app_feats = torch.load(
                sample["appearance_feat_paths"][current_ratio],
                map_location="cpu",
                weights_only=True,
            )  # [t, d_clip]  — already bounded to the observed prefix

            mot_feats = torch.load(
                sample["motion_feat_paths"][current_ratio],
                map_location="cpu",
                weights_only=True,
            )  # [t', d_swin]  — already bounded to the observed prefix

        # ----------------------------------------------------------------
        # then truncate to the first int(T * r) entries.
        # ----------------------------------------------------------------
        else:
            app_feats = torch.load(
                sample["appearance_feat_path"], map_location="cpu", weights_only=True
            )  # [t, d_clip]
            mot_feats = torch.load(
                sample["motion_feat_path"], map_location="cpu", weights_only=True
            )  # [t', d_swin]

        # Tokenize caption
        caption_tokens = self.vocab.encode(
            sample["caption"],
            max_length=self.max_caption_length,
            add_sos=True,
            add_eos=True,
        )
        caption_tokens = torch.tensor(caption_tokens, dtype=torch.long)

        # Compute actual caption length (before padding, including SOS and EOS)
        caption_length = (caption_tokens != 0).sum().item()

        return {
            "appearance_features": app_feats,
            "motion_features": mot_feats,
            "caption_tokens": caption_tokens,
            "caption_length": caption_length,
            "clip_id": sample["clip_id"],
            "class_label": sample.get("class_label", ""),
            "observation_ratio": current_ratio,
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function that handles variable-length features.

    Pads appearance and motion features to the maximum length in the batch.
    Stacks everything else normally.
    """
    # Find max temporal lengths in this batch
    max_app_len = max(item["appearance_features"].shape[0] for item in batch)
    max_mot_len = max(item["motion_features"].shape[0] for item in batch)

    app_dim = batch[0]["appearance_features"].shape[1]
    mot_dim = batch[0]["motion_features"].shape[1]

    batch_size = len(batch)

    # Prepare padded tensors
    app_padded = torch.zeros(batch_size, max_app_len, app_dim)
    mot_padded = torch.zeros(batch_size, max_mot_len, mot_dim)
    app_masks = torch.zeros(batch_size, max_app_len, dtype=torch.bool)
    mot_masks = torch.zeros(batch_size, max_mot_len, dtype=torch.bool)

    captions = []
    caption_lengths = []
    clip_ids = []
    class_labels = []
    obs_ratios = []

    for i, item in enumerate(batch):
        t_a = item["appearance_features"].shape[0]
        t_m = item["motion_features"].shape[0]

        app_padded[i, :t_a] = item["appearance_features"]
        mot_padded[i, :t_m] = item["motion_features"]
        app_masks[i, :t_a] = True  # True = valid position
        mot_masks[i, :t_m] = True

        captions.append(item["caption_tokens"])
        caption_lengths.append(item["caption_length"])
        clip_ids.append(item["clip_id"])
        class_labels.append(item["class_label"])
        obs_ratios.append(item["observation_ratio"])

    return {
        "appearance_features": app_padded,       # [B, T_a, d_clip]
        "motion_features": mot_padded,            # [B, T_m, d_swin]
        "appearance_mask": app_masks,             # [B, T_a] True=valid
        "motion_mask": mot_masks,                 # [B, T_m] True=valid
        "caption_tokens": torch.stack(captions),  # [B, max_caption_len]
        "caption_lengths": torch.tensor(caption_lengths, dtype=torch.long),
        "clip_ids": clip_ids,
        "class_labels": class_labels,
        "observation_ratios": torch.tensor(obs_ratios, dtype=torch.float),
    }
