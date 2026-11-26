"""
Compute VC-line metrics from saved prediction JSON.
Useful when evaluation hung during METEOR computation.

Usage:
    python scripts/compute_metrics_from_preds.py --input results/hpcf_i3d_eval100.json
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from evaluation.caption_metrics import compute_caption_metrics, format_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    args = parser.parse_args()
    
    path = Path(args.input)
    with open(path) as f:
        data = json.load(f)
    
    predictions = {}
    references = {}
    
    for clip_id, info in data["predictions"].items():
        if isinstance(info, dict):
            predictions[clip_id] = info.get("generated", "")
            ref = info.get("reference", "")
            references[clip_id] = [ref] if isinstance(ref, str) else ref
    
    print(f"Computing metrics for {len(predictions)} samples...")
    metrics = compute_caption_metrics(predictions, references)
    print(f"\n  {format_metrics(metrics)}")
    
    # Save back to JSON
    data["vc_metrics"] = metrics
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"\nUpdated: {path}")


if __name__ == "__main__":
    main()
