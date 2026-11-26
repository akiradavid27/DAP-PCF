"""
Compatibility utilities for running DAP-PCF across different servers.

Handles version differences between:
    Lab server:    Python 3.9, CUDA 12.6, Ubuntu 20.04, older PyTorch
    Rented server: Likely newer Python/CUDA/PyTorch

Add any version-specific workarounds here rather than scattering
them throughout the codebase.
"""

import sys
import torch


def check_environment():
    """Print environment info for debugging."""
    print(f"Python:       {sys.version.split()[0]}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"CUDA avail:   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU:          {torch.cuda.get_device_name(0)}")
        print(f"GPU memory:   {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print()


def get_autocast_dtype():
    """
    Get the appropriate autocast dtype.
    Older PyTorch uses torch.cuda.amp.autocast without dtype arg.
    Newer PyTorch prefers torch.amp.autocast with device_type and dtype.
    """
    major, minor = torch.__version__.split(".")[:2]
    if int(major) >= 2:
        return torch.float16
    return torch.float16


def safe_load(path, device="cpu"):
    """
    Load a checkpoint with compatibility for different PyTorch versions.
    Older versions don't support weights_only parameter.
    """
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # Older PyTorch doesn't have weights_only
        return torch.load(path, map_location=device)
