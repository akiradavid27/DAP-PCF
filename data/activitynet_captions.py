"""
ActivityNet-Captions dataset loader for DAP-PCF.

Loads consecutive event pairs (E_t, E_{t+1}) following the protocol of
Hosseinzadeh & Wang (2021) and Lai et al. (2025):
    - Input: frames from current event E_t (full observation)
    - Target: caption for next event E_{t+1}

Evaluation protocol:
    - Train on train.json
    - Evaluate on val_1.json event pairs
    - Use val_2.json as additional references for multi-reference metrics
    - This matches the standard ActivityNet-Captions evaluation

Expected structure:
    annotations_root/
        train.json          # Training annotations
        val_1.json          # Validation annotations (primary)
        val_2.json          # Validation annotations (secondary references)
    
    features_root/
        appearance/         # CLIP features per event segment
            video_id__event_0.pt
            ...
        motion/             # VidSwin features per event segment
            video_id__event_0.pt
            ...
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from data.base_dataset import BaseDataset
from data.vocabulary import Vocabulary


class ActivityNetCaptionsDataset(BaseDataset):
    """
    ActivityNet-Captions: ~20K YouTube videos, ~3.65 events per video.
    Event pairs for future event captioning.
    """

    def __init__(
        self,
        features_root: str,
        annotations_root: str,
        vocab: Vocabulary,
        split: str = "train",
        max_caption_length: int = 30,
        data_fraction: float = 1.0,
    ):
        self.annotations_root = Path(annotations_root)
        self._split_requested = split

        # Multi-reference storage: populated for val/test splits
        # Maps event_pair_id -> list of raw reference caption strings
        self.multi_references: Dict[str, List[str]] = {}

        # For ActivityNet, observation ratio is always 1.0 on current event
        super().__init__(
            features_root=features_root,
            vocab=vocab,
            split=split,
            observation_ratio=1.0,
            max_caption_length=max_caption_length,
            data_fraction=data_fraction,
        )

    def _load_annotations(self):
        """Load ActivityNet-Captions and create consecutive event pairs."""

        # Determine annotation file
        if self._split_requested == "train":
            anno_file = self.annotations_root / "train.json"
        else:
            anno_file = self.annotations_root / "val_1.json"

        with open(anno_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Load val_2.json for additional references (val/test only)
        val2_data = None
        if self._split_requested in ("val", "test"):
            val2_path = self.annotations_root / "val_2.json"
            if val2_path.exists():
                with open(val2_path, "r", encoding="utf-8") as f:
                    val2_data = json.load(f)
                print(f"[ActivityNet] Loaded val_2.json for multi-reference evaluation "
                      f"({len(val2_data)} videos)")
            else:
                print(f"[ActivityNet] val_2.json not found at {val2_path}. "
                      f"Using single-reference evaluation.")

        self.samples = []
        features_root = Path(self.features_root)

        for video_id, info in data.items():
            sentences = info.get("sentences", [])
            timestamps = info.get("timestamps", [])

            if len(sentences) < 2:
                continue  # Need at least 2 events to form a pair

            # Sort events by start time
            #old approach
            #events = list(zip(timestamps, sentences))
            #events.sort(key=lambda x: x[0][0])
            
            #new approach
            events = list(zip(timestamps, sentences))
            events.sort(key=lambda x: x[0][0])
            #events = events[:6] #truncation of events based on MKER

            # Get val_2 sentences for this video (if available)
            val2_events = None
            if val2_data and video_id in val2_data:
                val2_info = val2_data[video_id]
                val2_sentences = val2_info.get("sentences", [])
                val2_timestamps = val2_info.get("timestamps", [])
                if val2_sentences and val2_timestamps:
                    val2_events = list(zip(val2_timestamps, val2_sentences))
                    val2_events.sort(key=lambda x: x[0][0])

            # Create consecutive pairs
            for i in range(len(events) - 1):
                current_ts, current_caption = events[i]
                next_ts, next_caption = events[i + 1]

                # Check temporal adjacency
                if next_ts[0] < current_ts[1] - 1.0:
                    continue  # Overlapping events, skip

                event_id_current = f"{video_id}__event_{i}"

                app_path = features_root / "appearance" / f"{event_id_current}.pt"
                mot_path = features_root / "motion" / f"{event_id_current}.pt"
                
                # Skip samples where features are missing
                if not app_path.exists() or not mot_path.exists():
                    continue

                self.samples.append({
                    "clip_id": event_id_current,
                    "caption": next_caption,  # Target: NEXT event caption from val_1
                    "class_label": "",
                    "appearance_feat_path": str(app_path),
                    "motion_feat_path": str(mot_path),
                    "current_caption": current_caption,
                    "video_id": video_id,
                    "next_event_index": i + 1,
                })

                # Build multi-reference list for this event pair
                # Start with the primary reference (from val_1)
                ref_list = [next_caption]

                # Add matching reference from val_2 if available
                if val2_events and (i + 1) < len(val2_events):
                    val2_next_ts, val2_next_caption = val2_events[i + 1]
                    # Verify timestamps roughly match (same event)
                    if (abs(val2_next_ts[0] - next_ts[0]) < 2.0 and
                            abs(val2_next_ts[1] - next_ts[1]) < 2.0):
                        if val2_next_caption != next_caption:
                            ref_list.append(val2_next_caption)

                self.multi_references[event_id_current] = ref_list

    def get_raw_references(self) -> Dict[str, List[str]]:
        """
        Return raw (untokenized) multi-reference captions for evaluation.
        
        Unlike the tokenized references from __getitem__ (which pass through
        vocab encode/decode and lose OOV words), these are the original
        annotation strings — ideal for computing VC-line metrics.
        
        Returns:
            Dict mapping clip_id -> list of raw reference caption strings.
            For val/test with val_2.json: typically 2 references per sample.
            For train or without val_2.json: 1 reference per sample.
        """
        return self.multi_references
