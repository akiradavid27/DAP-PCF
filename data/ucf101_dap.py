"""
UCF101-DAP dataset loader for DAP-PCF.

The released pipeline uses frame-bounded partial observation. For each clip,
appearance and motion features are stored separately for observation ratios
0.25, 0.50, and 1.00 under ratio-specific directories:

    features_root/
    ├── r025/
    │   ├── appearance/
    │   └── motion/
    ├── r050/
    │   ├── appearance/
    │   └── motion/
    └── r100/
        ├── appearance/
        └── motion/

The observation boundary is enforced before feature extraction. This loader
selects the appropriate ratio-specific feature files and never truncates
full-video features after loading.
"""

import json
from pathlib import Path
from typing import Dict, Any, List

from data.base_dataset import BaseDataset

RATIO_DIR_NAMES = {0.25: "r025", 0.50: "r050", 1.00: "r100"}
OBSERVATION_RATIOS = list(RATIO_DIR_NAMES.keys())


def _ratio_dir_name(ratio: float) -> str:
    """Map a supported observation ratio to its feature-directory name."""
    mapping = {0.25: "r025", 0.50: "r050", 1.00: "r100"}
    for key, name in mapping.items():
        if abs(float(ratio) - key) < 1e-8:
            return name
    raise ValueError(
        f"Unsupported observation ratio {ratio}. "
        "Expected one of: 0.25, 0.50, 1.00."
    )


class UCF101DAPDataset(BaseDataset):
    """
    UCF101-DAP dataset for Descriptive Action Prediction.

    Loads pseudo-labeled captions and precomputed features.
    ratio-specific directories) observation protocols.
    """

    def __init__(
        self,
        cfg,
        vocab,
        split: str = "train",
    ):
        """
        Args:
            cfg: Full config object (OmegaConf or similar).
                 Key fields: cfg.paths, cfg.dataset, cfg.frames.
            vocab: Vocabulary instance.
            split: "train", "val", or "test".
        """
        obs_protocol = getattr(cfg.dataset, "observation_protocol", "frame_bounded_observation")

        self._cfg = cfg  # store for use in _load_annotations
        self._split = split

        super().__init__(
            features_root=cfg.paths.features_root,
            vocab=vocab,
            split=split,
            observation_ratio=cfg.dataset.observation_ratio,
            max_caption_length=getattr(cfg.dataset, "max_caption_length", 30),
            data_fraction=getattr(cfg.dataset, "data_fraction", 1.0),
            mixed_ratios=getattr(cfg.dataset, "mixed_ratios", None),
            observation_protocol=obs_protocol,
        )

    def _load_annotations(self):
        """
        Parse final_pseudolabels_v1.json and populate self.samples.

        Annotation format (one entry per clip):
            {
                "clip_id":    "v_ApplyEyeMakeup_g01_c01",
                "file_path":  "ApplyEyeMakeup/v_ApplyEyeMakeup_g01_c01.avi",
                "split":      "train",          # "train" | "val" | "test"
                "label":      "apply eye makeup",
                "caption":    "A person applies eye makeup carefully ...",
            }

            {
                "clip_id":              str,
                "caption":              str,
                "class_label":          str,
                "appearance_feat_path": Path,
                "motion_feat_path":     Path,
            }

            {
                "clip_id":               str,
                "caption":               str,
                "class_label":           str,
                "appearance_feat_paths": {0.25: Path, 0.50: Path, 1.00: Path},
                "motion_feat_paths":     {0.25: Path, 0.50: Path, 1.00: Path},
            }

        Missing feature files are skipped with a warning printed once at
        the end of loading (not per-file, to avoid flooding the console).
        """
        cfg = self._cfg
        split = self._split
        annotations_root = Path(cfg.paths.annotations_root)
        features_root = Path(cfg.paths.features_root)

        anno_path = annotations_root / "final_pseudolabels_v1.json"
        if not anno_path.exists():
            raise FileNotFoundError(
                f"UCF101-DAP annotations not found: {anno_path}\n"
                f"Expected: final_pseudolabels_v1.json in {annotations_root}"
            )

        with open(anno_path, "r", encoding="utf-8") as f:
            annotations = json.load(f)

        # Filter to the requested split
        split_entries = [e for e in annotations if e.get("split", "") == split]
        if not split_entries:
            # Fallback: derive split from UCF101 group IDs
            # Groups 01-20 -> train, 21-23 -> val, 24-25 -> test
            def _group_number(gid):
                try:
                    return int(str(gid).lstrip("gG"))
                except (ValueError, AttributeError):
                    return 0

            if split == "train":
                split_entries = [e for e in annotations
                                 if _group_number(e.get("group_id", "")) <= 20]
            elif split == "val":
                split_entries = [e for e in annotations
                                 if _group_number(e.get("group_id", "")) in (21, 22, 23)]
            else:  # test
                split_entries = [e for e in annotations
                                 if _group_number(e.get("group_id", "")) in (24, 25)]

            print(f"[UCF101DAPDataset] No 'split' field; group-based fallback: "
                  f"{split} = {len(split_entries)} entries")

        missing = []
        self.samples = []

        # ----------------------------------------------------------------
        # ----------------------------------------------------------------
        for entry in split_entries:
            clip_id = entry.get("clip_id", "")
            caption = entry.get("caption", "")
            class_label = entry.get("class_label", "")

            if not clip_id or not caption:
                continue

            # Check all ratio paths exist
            app_paths: Dict[float, Path] = {}
            mot_paths: Dict[float, Path] = {}
            all_ok = True

            for ratio in OBSERVATION_RATIOS:
                ratio_dir = RATIO_DIR_NAMES[ratio]
                app_p = features_root / ratio_dir / "appearance" / f"{clip_id}.pt"
                mot_p = features_root / ratio_dir / "motion" / f"{clip_id}.pt"

                if not app_p.exists() or not mot_p.exists():
                    missing.append(clip_id)
                    all_ok = False
                    break

                app_paths[ratio] = app_p
                mot_paths[ratio] = mot_p

            if not all_ok:
                continue

            self.samples.append({
                "clip_id":               clip_id,
                "caption":               caption,
                "class_label":           class_label,
                "appearance_feat_paths": app_paths,
                "motion_feat_paths":     mot_paths,
            })

        # ----------------------------------------------------------------
        # ----------------------------------------------------------------
