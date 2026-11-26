"""
Offline feature extraction for DAP-PCF.

Supported datasets
------------------
UCF101-DAP
    Uses the frame-bounded observation protocol reported in the paper.
    Each video is decoded once and three raw-frame prefixes are derived for
    observation ratios r in {0.25, 0.50, 1.00}. CLIP and VidSwin features are
    extracted independently from each prefix, ensuring that withheld frames are
    never provided to either visual backbone.

ActivityNet-Captions
    Uses timestamp-bounded event segments. Features are extracted from the
    annotated temporal segment associated with each event.

Usage
-----
UCF101-DAP:
    python scripts/extract_features.py --config configs/ucf101_pcf.yaml

ActivityNet-Captions:
    python scripts/extract_features.py --config configs/activitynet.yaml

Optional backbone skipping:
    python scripts/extract_features.py --config configs/ucf101_pcf.yaml --skip-clip
    python scripts/extract_features.py --config configs/ucf101_pcf.yaml --skip-vidswin

UCF101-DAP output layout
------------------------
features_root/
├── r025/
│   ├── appearance/   <clip_id>.pt
│   └── motion/       <clip_id>.pt
├── r050/
│   ├── appearance/
│   └── motion/
└── r100/
    ├── appearance/
    └── motion/

A manifest JSON is written to:
    features_root/manifest.json
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_config


# ============================================================
# Observation-ratio constants
# ============================================================

OBSERVATION_RATIOS = [0.25, 0.50, 1.00]
RATIO_DIR_NAMES = {0.25: "r025", 0.50: "r050", 1.00: "r100"}


# ============================================================
# Model loaders
# ============================================================

def load_clip_model(model_name: str, device: torch.device, local_weights: str = ""):
    """Load CLIP visual encoder, optionally from local weights."""
    try:
        import clip
    except ImportError:
        raise ImportError("CLIP not installed. Run: pip install -e /path/to/CLIP")
    if local_weights and os.path.exists(local_weights):
        print(f"[CLIP] Loading from local weights: {local_weights}")
        model, preprocess = clip.load(model_name, device=device,
                                      download_root=os.path.dirname(local_weights))
    else:
        model, preprocess = clip.load(model_name, device=device)
    model.eval()
    return model, preprocess


def load_vidswin_model(variant: str, pretrained: str, device: torch.device,
                       local_weights: str = ""):
    """Load Video Swin Transformer using torchvision official Kinetics-400 weights.

    The Microsoft checkpoint (swin_tiny_patch244_window877_kinetics400_1k.pth)
    uses different key names than torchvision's swin3d_t and silently fails to
    load under strict=False, leaving the backbone randomly initialized.
    torchvision's official weights load correctly and match the features used
    to produce the published results.
    """
    from torchvision.models.video import swin3d_t, Swin3D_T_Weights
    if variant != "tiny":
        raise ValueError(f"VidSwin variant '{variant}' not supported.")
    model = swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1)
    model.head = torch.nn.Identity()
    model = model.to(device)
    model.eval()
    print("[VidSwin] Loaded torchvision KINETICS400_V1 weights")
    return model


# ============================================================
# Timestamp-bounded frame extraction for ActivityNet-Captions
# ============================================================

def extract_frames_from_video(video_path: str, num_frames: int = 16,
                               resolution: int = 224,
                               start_sec: float = None, end_sec: float = None):
    """
    Extract uniformly sampled frames from a video file.
    If start_sec/end_sec provided, extracts only from that time range.
    """
    try:
        import av
    except ImportError:
        raise ImportError("PyAV not installed. Run: pip install av")

    container = av.open(video_path)
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 30.0
    time_base = float(stream.time_base) if stream.time_base else 1.0 / fps

    if start_sec is not None and end_sec is not None:
        # Timestamp-bounded segment extraction (ActivityNet-Captions)
        seek_ts = int(start_sec / time_base) if time_base > 0 else int(start_sec * 1000000)
        try:
            container.seek(seek_ts, stream=stream)
        except Exception:
            container.seek(0)

        segment_frames = []
        for frame in container.decode(video=0):
            frame_time = float(frame.pts * time_base) if frame.pts is not None else 0.0
            if frame_time < start_sec - 0.5:
                continue
            if frame_time > end_sec + 0.5:
                break
            segment_frames.append(frame.to_ndarray(format="rgb24"))
        container.close()

        if len(segment_frames) == 0:
            # Fallback: decode all and slice by frame index
            container = av.open(video_path)
            all_f = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
            container.close()
            start_frame = int(start_sec * fps)
            end_frame = int(end_sec * fps)
            segment_frames = all_f[start_frame:end_frame]
    else:
        # Full-video extraction; retained as a generic utility.
        total_frames = stream.frames
        if total_frames <= 0:
            total_frames = sum(1 for _ in container.decode(video=0))
            container.seek(0)
        segment_frames = []
        for frame in container.decode(video=0):
            segment_frames.append(frame.to_ndarray(format="rgb24"))
        container.close()

    if len(segment_frames) == 0:
        raise ValueError(f"No frames extracted from {video_path}")

    total = len(segment_frames)
    if total <= num_frames:
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()
    sampled = [segment_frames[i] for i in indices if i < total]

    from PIL import Image
    resized = []
    for img in sampled:
        pil_img = Image.fromarray(img).resize((resolution, resolution), Image.BILINEAR)
        resized.append(np.array(pil_img))

    return np.stack(resized), total


def extract_all_frames_from_video(video_path: str, resolution: int = 224,
                                   start_sec: float = None, end_sec: float = None):
    """Extract ALL frames (for VidSwin sliding window), optionally from a segment."""
    try:
        import av
    except ImportError:
        raise ImportError("PyAV not installed.")

    container = av.open(video_path)
    stream = container.streams.video[0]
    fps = float(stream.average_rate) if stream.average_rate else 30.0
    time_base = float(stream.time_base) if stream.time_base else 1.0 / fps
    raw_frames = []

    if start_sec is not None and end_sec is not None:
        seek_ts = int(start_sec / time_base) if time_base > 0 else int(start_sec * 1000000)
        try:
            container.seek(seek_ts, stream=stream)
        except Exception:
            container.seek(0)
        for frame in container.decode(video=0):
            frame_time = float(frame.pts * time_base) if frame.pts is not None else 0.0
            if frame_time < start_sec - 0.5:
                continue
            if frame_time > end_sec + 0.5:
                break
            raw_frames.append(frame.to_ndarray(format="rgb24"))
        if len(raw_frames) == 0:
            container.close()
            container = av.open(video_path)
            all_f = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
            start_frame = int(start_sec * fps)
            end_frame = int(end_sec * fps)
            raw_frames = all_f[start_frame:end_frame]
    else:
        for frame in container.decode(video=0):
            raw_frames.append(frame.to_ndarray(format="rgb24"))
    container.close()

    if len(raw_frames) == 0:
        return np.zeros((0, resolution, resolution, 3), dtype=np.float32)

    from PIL import Image
    resized = []
    for img in raw_frames:
        pil = Image.fromarray(img).resize((resolution, resolution), Image.BILINEAR)
        resized.append(np.array(pil, dtype=np.float32) / 255.0)
    frames_np = np.stack(resized)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (frames_np - mean) / std


# ============================================================
# Feature extraction for timestamp-bounded ActivityNet-Captions segments
# ============================================================

def extract_clip_features(model, preprocess, video_path: str, num_frames: int,
                          device: torch.device,
                          start_sec: float = None, end_sec: float = None) -> torch.Tensor:
    frames_np, _ = extract_frames_from_video(
        video_path, num_frames=num_frames,
        start_sec=start_sec, end_sec=end_sec,
    )
    from PIL import Image
    images = [preprocess(Image.fromarray(f)) for f in frames_np]
    image_batch = torch.stack(images).to(device)
    with torch.no_grad():
        features = model.encode_image(image_batch).float()
    return features.cpu()


def extract_vidswin_features(model, video_path: str, clip_length: int,
                              temporal_stride: int, resolution: int,
                              device: torch.device,
                              start_sec: float = None, end_sec: float = None) -> torch.Tensor:
    all_frames_np = extract_all_frames_from_video(
        video_path, resolution=resolution,
        start_sec=start_sec, end_sec=end_sec,
    )
    total = len(all_frames_np)
    if total == 0:
        return torch.zeros(1, 768)

    clip_features = []
    start = 0
    while start + clip_length <= total:
        clip_frames = all_frames_np[start:start + clip_length]
        clip_tensor = torch.from_numpy(clip_frames).permute(3, 0, 1, 2).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(clip_tensor)
        clip_features.append(feat.cpu())
        start += temporal_stride

    if len(clip_features) == 0:
        padded = np.zeros((clip_length, resolution, resolution, 3), dtype=np.float32)
        padded[:total] = all_frames_np[:total]
        clip_tensor = torch.from_numpy(padded).permute(3, 0, 1, 2).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model(clip_tensor)
        clip_features.append(feat.cpu())

    return torch.cat(clip_features, dim=0)


# ============================================================
# Frame-bounded functions for UCF101-DAP
# ============================================================

def decode_all_frames_ucf101(video_path: str):
    """
    Decode ALL frames from a UCF101 video file.

    Returns a list of H×W×3 uint8 numpy arrays (RGB).
    Decodes once; the caller derives ratio-specific prefixes in memory
    without re-reading the file.

    Args:
        video_path: Absolute path to the .avi (or other) video file.

    Returns:
        List[np.ndarray]: One array per frame, dtype=uint8, shape (H, W, 3).
    """
    try:
        import av
    except ImportError:
        raise ImportError("PyAV not installed. Run: pip install av")

    container = av.open(video_path)
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
    container.close()
    return frames


def clip_features_from_frames(raw_frames, num_frames: int, resolution: int,
                               model, preprocess, device: torch.device) -> torch.Tensor:
    """
    Extract CLIP appearance features from an already-decoded frame list.

    The frame list is the observation prefix — it was truncated by the caller
    before passing here, so no frame beyond the observation boundary is used.

    Sampling: uniform across the prefix only (np.linspace over prefix length).

    Args:
        raw_frames: List of uint8 numpy arrays (H×W×3), already prefix-truncated.
        num_frames: Target number of frames to sample (cfg.frames.num_sampled = 16).
        resolution: Resize target in pixels.
        model: CLIP model.
        preprocess: CLIP preprocessing transform.
        device: torch.device.

    Returns:
        Tensor of shape [min(len(raw_frames), num_frames), 512].
    """
    from PIL import Image

    total = len(raw_frames)
    if total == 0:
        return torch.zeros(1, 512)

    if total <= num_frames:
        indices = list(range(total))
    else:
        indices = np.linspace(0, total - 1, num_frames, dtype=int).tolist()

    images = []
    for i in indices:
        pil_img = Image.fromarray(raw_frames[i]).resize(
            (resolution, resolution), Image.BILINEAR
        )
        images.append(preprocess(pil_img))

    image_batch = torch.stack(images).to(device)
    with torch.no_grad():
        features = model.encode_image(image_batch).float()

    return features.cpu()  # [num_sampled, 512]


def vidswin_features_from_frames(raw_frames, clip_length: int,
                                  temporal_stride: int, resolution: int,
                                  model, device: torch.device) -> torch.Tensor:
    """
    Extract VidSwin motion features from an already-decoded frame list.

    The frame list is the observation prefix — every window operates only
    within the prefix. When the prefix is shorter than clip_length (32 frames),
    the single window is zero-padded on the RIGHT with zero tensors.
    Zero padding is NOT extracted from withheld frames; it is simply absent
    signal, semantically equivalent to a static black frame.

    Args:
        raw_frames: List of uint8 numpy arrays (H×W×3), already prefix-truncated.
        clip_length: VidSwin window size in frames (cfg.frames.vidswin_clip_length = 32).
        temporal_stride: Window stride (cfg.frames.vidswin_temporal_stride = 16).
        resolution: Resize target in pixels.
        model: VidSwin model with identity head.
        device: torch.device.

    Returns:
        Tensor of shape [T_m, 768] where T_m = number of windows processed.
    """
    from PIL import Image

    total = len(raw_frames)
    if total == 0:
        return torch.zeros(1, 768)

    # Normalize all prefix frames
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    norm_frames = []
    for f in raw_frames:
        pil = Image.fromarray(f).resize((resolution, resolution), Image.BILINEAR)
        arr = np.array(pil, dtype=np.float32) / 255.0
        norm_frames.append((arr - mean) / std)
    frames_np = np.stack(norm_frames)  # [N, H, W, 3]

    clip_features = []
    start = 0
    while start + clip_length <= total:
        # Full window — all frames are within the prefix
        window = frames_np[start:start + clip_length]
        clip_tensor = (
            torch.from_numpy(window)
            .permute(3, 0, 1, 2)    # [3, T, H, W]
            .unsqueeze(0)            # [1, 3, T, H, W]
            .to(device)
        )
        with torch.no_grad():
            feat = model(clip_tensor)
        clip_features.append(feat.cpu())
        start += temporal_stride

    if len(clip_features) == 0:
        # Prefix shorter than clip_length: zero-pad on the right.
        # The zero region represents absent signal, not withheld frames.
        padded = np.zeros((clip_length, resolution, resolution, 3), dtype=np.float32)
        padded[:total] = frames_np[:total]
        clip_tensor = (
            torch.from_numpy(padded)
            .permute(3, 0, 1, 2)
            .unsqueeze(0)
            .to(device)
        )
        with torch.no_grad():
            feat = model(clip_tensor)
        clip_features.append(feat.cpu())

    return torch.cat(clip_features, dim=0)  # [T_m, 768]


# ============================================================
# Frame-bounded UCF101-DAP extraction loop
# ============================================================

def extract_ucf101_frame_bounded(cfg, clip_model, clip_preprocess, vidswin_model,
                       videos, skip_clip: bool, skip_vidswin: bool,
                       features_root: Path, manifest_records: list):
    """
    Frame-bounded feature extraction for UCF101-DAP.

    For each clip:
      1. Decode all frames once.
      2. For each r ∈ {0.25, 0.50, 1.00}:
         a. prefix = raw_frames[:max(1, int(N * r))]
         b. Extract CLIP from prefix → save to r{dir}/appearance/<clip_id>.pt
         c. Extract VidSwin from prefix → save to r{dir}/motion/<clip_id>.pt
      3. Append one manifest entry per (clip_id, ratio).

    Args:
        cfg: Loaded config object.
        clip_model, clip_preprocess: CLIP backbone (None if skip_clip).
        vidswin_model: VidSwin backbone (None if skip_vidswin).
        videos: List of (clip_id, video_path, None, None) tuples.
        skip_clip: Skip CLIP extraction.
        skip_vidswin: Skip VidSwin extraction.
        features_root: Base output directory (features/ucf101_dap).
        manifest_records: List to append manifest dicts to (mutated in-place).
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    num_frames = cfg.frames.num_sampled            # 16
    clip_length = cfg.frames.vidswin_clip_length   # 32
    temporal_stride = cfg.frames.vidswin_temporal_stride  # 16
    resolution = cfg.frames.resolution             # 224

    # Pre-create all output directories
    for ratio in OBSERVATION_RATIOS:
        ratio_dir = RATIO_DIR_NAMES[ratio]
        (features_root / ratio_dir / "appearance").mkdir(parents=True, exist_ok=True)
        (features_root / ratio_dir / "motion").mkdir(parents=True, exist_ok=True)

    errors = 0
    skipped_any = 0

    for clip_id, video_path, _, _ in tqdm(videos, desc="UCF101-DAP", unit="clip"):
        # Check if all outputs already exist for this clip
        all_done = True
        for ratio in OBSERVATION_RATIOS:
            ratio_dir = RATIO_DIR_NAMES[ratio]
            if not skip_clip:
                p = features_root / ratio_dir / "appearance" / f"{clip_id}.pt"
                if not p.exists():
                    all_done = False
                    break
            if not skip_vidswin:
                p = features_root / ratio_dir / "motion" / f"{clip_id}.pt"
                if not p.exists():
                    all_done = False
                    break
        if all_done:
            skipped_any += 1
            # Still need manifest entries; load from disk to get shapes
            for ratio in OBSERVATION_RATIOS:
                ratio_dir = RATIO_DIR_NAMES[ratio]
                manifest_records.append({
                    "clip_id": clip_id,
                    "ratio": ratio,
                    "ratio_dir": ratio_dir,
                    "status": "skipped_already_exists",
                })
            continue

        try:
            raw_frames = decode_all_frames_ucf101(video_path)
        except Exception as e:
            errors += 1
            if errors <= 20:
                print(f"\n[Error] decode {clip_id}: {e}")
            for ratio in OBSERVATION_RATIOS:
                manifest_records.append({
                    "clip_id": clip_id,
                    "ratio": ratio,
                    "ratio_dir": RATIO_DIR_NAMES[ratio],
                    "status": "decode_error",
                    "error": str(e),
                })
            continue

        N = len(raw_frames)

        for ratio in OBSERVATION_RATIOS:
            ratio_dir = RATIO_DIR_NAMES[ratio]
            n_obs = max(1, int(N * ratio))
            prefix = raw_frames[:n_obs]

            record = {
                "clip_id": clip_id,
                "ratio": ratio,
                "ratio_dir": ratio_dir,
                "total_frames": N,
                "observed_frames": n_obs,
            }

            # --- CLIP from prefix ---
            app_out = features_root / ratio_dir / "appearance" / f"{clip_id}.pt"
            if not skip_clip:
                if not app_out.exists():
                    try:
                        app_feats = clip_features_from_frames(
                            prefix, num_frames, resolution,
                            clip_model, clip_preprocess, device,
                        )
                        torch.save(app_feats, app_out)
                        # Record which frame indices were sampled
                        total_p = len(prefix)
                        if total_p <= num_frames:
                            sampled_idx = list(range(total_p))
                        else:
                            sampled_idx = np.linspace(
                                0, total_p - 1, num_frames, dtype=int
                            ).tolist()
                        record["clip_sampled_frame_indices"] = sampled_idx
                        record["clip_output_shape"] = list(app_feats.shape)
                    except Exception as e:
                        errors += 1
                        if errors <= 20:
                            print(f"\n[Error] CLIP {clip_id} r={ratio}: {e}")
                        record["clip_error"] = str(e)

            # --- VidSwin from prefix ---
            mot_out = features_root / ratio_dir / "motion" / f"{clip_id}.pt"
            if not skip_vidswin:
                if not mot_out.exists():
                    try:
                        mot_feats = vidswin_features_from_frames(
                            prefix, clip_length, temporal_stride, resolution,
                            vidswin_model, device,
                        )
                        torch.save(mot_feats, mot_out)
                        # Record window boundaries
                        windows = []
                        s = 0
                        while s + clip_length <= n_obs:
                            windows.append([s, s + clip_length])
                            s += temporal_stride
                        if not windows:
                            windows.append([0, min(clip_length, n_obs)])  # zero-padded
                        record["vidswin_windows"] = windows
                        record["vidswin_output_shape"] = list(mot_feats.shape)
                    except Exception as e:
                        errors += 1
                        if errors <= 20:
                            print(f"\n[Error] VidSwin {clip_id} r={ratio}: {e}")
                        record["vidswin_error"] = str(e)

            manifest_records.append(record)

    print(f"[UCF101-DAP] Done. Already-complete clips skipped: {skipped_any}, "
          f"Errors: {errors}")


# ============================================================
# Video list builders
# ============================================================

def get_video_list_ucf101(cfg):
    """UCF101-DAP: one clip per file. Returns (clip_id, path, None, None)."""
    annotations_root = Path(cfg.paths.annotations_root)
    anno_path = annotations_root / "final_pseudolabels_v1.json"
    if anno_path.exists():
        with open(anno_path, "r") as f:
            annotations = json.load(f)
        videos = []
        for entry in annotations:
            clip_id = entry.get("clip_id", "")
            file_path = entry.get("file_path", "")
            if clip_id and file_path:
                full_path = Path(cfg.paths.videos_root) / file_path
                videos.append((clip_id, str(full_path), None, None))
        return videos
    else:
        print(f"[Warning] Annotation not found: {anno_path}. Scanning for .avi files.")
        return [(f.stem, str(f), None, None)
                for f in sorted(Path(cfg.paths.videos_root).rglob("*.avi"))]


def get_video_list_activitynet(cfg):
    """ActivityNet-Captions: per-event segment extraction."""
    annotations_root = Path(cfg.paths.annotations_root)
    videos_root = Path(cfg.paths.videos_root)
    segments = []

    for anno_filename in ["train.json", "val_1.json", "val_2.json"]:
        anno_path = annotations_root / anno_filename
        if not anno_path.exists():
            continue
        print(f"[ActivityNet] Loading: {anno_path}")
        with open(anno_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for video_id, info in data.items():
            timestamps = info.get("timestamps", [])
            sentences  = info.get("sentences", [])
            if not timestamps:
                continue

            video_path = None
            for ext in [".mp4", ".mkv", ".webm", ".avi"]:
                for candidate in [videos_root / f"{video_id}{ext}",
                                   videos_root / f"v_{video_id}{ext}"]:
                    if candidate.exists():
                        video_path = str(candidate)
                        break
                if video_path:
                    break
            if video_path is None:
                continue

            events = sorted(zip(timestamps, sentences), key=lambda x: x[0][0])
            for i, (ts, _) in enumerate(events):
                start_sec, end_sec = float(ts[0]), float(ts[1])
                if end_sec <= start_sec:
                    continue
                segments.append((f"{video_id}__event_{i}", video_path, start_sec, end_sec))

    return segments



def get_video_list(cfg):
    """Return the extraction units for a supported released dataset."""
    name = cfg.dataset.name
    if name == "ucf101_dap":
        return get_video_list_ucf101(cfg)
    if name == "activitynet_captions":
        return get_video_list_activitynet(cfg)
    raise ValueError(
        f"Unknown dataset '{name}'. "
        "Supported datasets: ucf101_dap, activitynet_captions"
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Extract CLIP + VidSwin features for DAP-PCF experiments"
    )
    parser.add_argument("--config",        type=str, required=True)
    parser.add_argument("--skip-clip",     action="store_true")
    parser.add_argument("--skip-vidswin",  action="store_true")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    dataset_name  = cfg.dataset.name
    obs_protocol = getattr(cfg.dataset, "observation_protocol", None)

    print(f"[Extract] Dataset:             {dataset_name}")
    if dataset_name == "ucf101_dap":
        print(f"[Extract] Observation protocol: {obs_protocol}")
    print(f"[Extract] Device:              {device}")

    # UCF101-DAP: frame-bounded observation protocol
    if dataset_name == "ucf101_dap":
        if obs_protocol != "frame_bounded_observation":
            raise ValueError(
                "UCF101-DAP requires dataset.observation_protocol="
                "'frame_bounded_observation' in the released pipeline."
            )
        print("\n[UCF101-DAP] Frame-bounded feature extraction")
        print(f"[UCF101-DAP] Ratios: {OBSERVATION_RATIOS} -> "
              f"{[RATIO_DIR_NAMES[r] for r in OBSERVATION_RATIOS]}")

        features_root = Path(cfg.paths.features_root)
        print(f"[UCF101-DAP] Output root: {features_root}")

        videos = get_video_list_ucf101(cfg)
        print(f"[UCF101-DAP] {len(videos)} clips to process")
        if not videos:
            print("[Error] No videos found. Check paths and annotation files.")
            sys.exit(1)

        print("[UCF101-DAP] First 3 clips:")
        for clip_id, vid_path, _, _ in videos[:3]:
            print(f"  {clip_id} -> {vid_path}")

        # Load models (only the ones needed)
        clip_model = clip_preprocess = None
        vidswin_model = None

        if not args.skip_clip:
            print(f"\n[UCF101-DAP] Loading CLIP ({cfg.features.clip_model}) ...")
            clip_model, clip_preprocess = load_clip_model(
                cfg.features.clip_model, device,
                local_weights=getattr(cfg.pretrained_weights, "clip_weights", ""),
            )

        if not args.skip_vidswin:
            print(f"[UCF101-DAP] Loading VidSwin ({cfg.features.vidswin_model}) ...")
            vidswin_model = load_vidswin_model(
                cfg.features.vidswin_model, cfg.features.vidswin_pretrained, device,
                local_weights=getattr(cfg.pretrained_weights, "vidswin_weights", ""),
            )

        manifest_records = []

        extract_ucf101_frame_bounded(
            cfg=cfg,
            clip_model=clip_model,
            clip_preprocess=clip_preprocess,
            vidswin_model=vidswin_model,
            videos=videos,
            skip_clip=args.skip_clip,
            skip_vidswin=args.skip_vidswin,
            features_root=features_root,
            manifest_records=manifest_records,
        )

        # Write manifest
        manifest_path = features_root / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest_records, f, indent=2)
        print(f"\n[UCF101-DAP] Manifest written: {manifest_path}")
        print(f"[UCF101-DAP] Manifest entries: {len(manifest_records)}")

        # Summary counts
        for ratio in OBSERVATION_RATIOS:
            ratio_dir = RATIO_DIR_NAMES[ratio]
            n_app = len(list((features_root / ratio_dir / "appearance").glob("*.pt")))
            n_mot = len(list((features_root / ratio_dir / "motion").glob("*.pt")))
            print(f"  {ratio_dir}/  appearance={n_app}  motion={n_mot}")

    # ActivityNet-Captions: timestamp-bounded segment extraction
    elif dataset_name == "activitynet_captions":
        print("\n[ActivityNet-Captions] Timestamp-bounded feature extraction")

        features_root = Path(cfg.paths.features_root)
        app_dir = features_root / "appearance"
        mot_dir = features_root / "motion"
        app_dir.mkdir(parents=True, exist_ok=True)
        mot_dir.mkdir(parents=True, exist_ok=True)

        segments = get_video_list(cfg)
        print(f"[Extract] {len(segments)} segments to process")
        if not segments:
            print("[Error] No segments found. Check paths and annotation files.")
            sys.exit(1)

        print(f"[Extract] First 3 examples:")
        for seg_id, vid_path, t0, t1 in segments[:3]:
            time_info = f" [{t0:.1f}s-{t1:.1f}s]" if t0 is not None else " [full]"
            print(f"  {seg_id}{time_info} -> {vid_path}")

        # --- CLIP ---
        if not args.skip_clip:
            print(f"\n{'='*60}")
            print(f"  CLIP Feature Extraction ({cfg.features.clip_model})")
            print(f"  {cfg.frames.num_sampled} frames per segment")
            print(f"{'='*60}")

            clip_model, clip_preprocess = load_clip_model(
                cfg.features.clip_model, device,
                local_weights=getattr(cfg.pretrained_weights, "clip_weights", ""),
            )
            skipped = errors = 0

            for seg_id, video_path, start_sec, end_sec in tqdm(
                segments, desc="CLIP", unit="seg"
            ):
                out_path = app_dir / f"{seg_id}.pt"
                if out_path.exists():
                    skipped += 1
                    continue
                try:
                    feats = extract_clip_features(
                        clip_model, clip_preprocess, video_path,
                        num_frames=cfg.frames.num_sampled, device=device,
                        start_sec=start_sec, end_sec=end_sec,
                    )
                    torch.save(feats, out_path)
                except Exception as e:
                    errors += 1
                    if errors <= 10:
                        print(f"\n[Error] {seg_id}: {e}")

            print(f"[CLIP] Done. Skipped={skipped}, Errors={errors}")
            del clip_model, clip_preprocess
            torch.cuda.empty_cache()

        # --- VidSwin ---
        if not args.skip_vidswin:
            print(f"\n{'='*60}")
            print(f"  VidSwin Feature Extraction ({cfg.features.vidswin_model})")
            print(f"  clip_length={cfg.frames.vidswin_clip_length}, "
                  f"stride={cfg.frames.vidswin_temporal_stride}")
            print(f"{'='*60}")

            vidswin_model = load_vidswin_model(
                cfg.features.vidswin_model, cfg.features.vidswin_pretrained, device,
                local_weights=getattr(cfg.pretrained_weights, "vidswin_weights", ""),
            )
            skipped = errors = 0

            for seg_id, video_path, start_sec, end_sec in tqdm(
                segments, desc="VidSwin", unit="seg"
            ):
                out_path = mot_dir / f"{seg_id}.pt"
                if out_path.exists():
                    skipped += 1
                    continue
                try:
                    feats = extract_vidswin_features(
                        vidswin_model, video_path,
                        clip_length=cfg.frames.vidswin_clip_length,
                        temporal_stride=cfg.frames.vidswin_temporal_stride,
                        resolution=cfg.frames.resolution,
                        device=device,
                        start_sec=start_sec, end_sec=end_sec,
                    )
                    torch.save(feats, out_path)
                except Exception as e:
                    errors += 1
                    if errors <= 10:
                        print(f"\n[Error] {seg_id}: {e}")

            print(f"[VidSwin] Done. Skipped={skipped}, Errors={errors}")
            del vidswin_model
            torch.cuda.empty_cache()

        print(f"\n[Extract] Complete.")
        print(f"  Appearance: {len(list(app_dir.glob('*.pt')))} files")
        print(f"  Motion:     {len(list(mot_dir.glob('*.pt')))} files")

    else:
        raise ValueError(
            f"Unsupported dataset '{dataset_name}'. "
            "Supported datasets: ucf101_dap, activitynet_captions"
        )


if __name__ == "__main__":
    main()
