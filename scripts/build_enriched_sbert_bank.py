"""
Build enriched SBERT reference bank from GPT-generated action descriptions.

Usage:
    python scripts/build_enriched_sbert_bank.py \
        --descriptions path/to/ucf101_gpt_descriptions.txt \
        --output data/ucf101_enriched_sbert_bank.json
"""

import sys
import json
import argparse
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def parse_descriptions(filepath: str) -> dict:
    """Parse the GPT-generated descriptions file into {class_name: [descriptions]}."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Split by CLASS: headers
    blocks = re.split(r'\n(?=CLASS:)', text.strip())
    
    classes = {}
    for block in blocks:
        lines = block.strip().split('\n')
        # First line: "CLASS: ApplyEyeMakeup"
        header = lines[0].strip()
        class_name = header.replace('CLASS:', '').strip()
        
        # Subsequent lines: "1. description", "2. description", ...
        descriptions = []
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            # Remove numbering: "1. ", "8. ", etc.
            match = re.match(r'^\d+\.\s*(.*)', line)
            if match:
                descriptions.append(match.group(1))
        
        if class_name and descriptions:
            classes[class_name] = descriptions
    
    return classes


def build_bank(descriptions: dict, sbert_model_name: str, device: str, output_path: str):
    """Encode all descriptions and save the enriched bank."""
    from sentence_transformers import SentenceTransformer
    import numpy as np
    
    print(f"Loading SBERT model: {sbert_model_name}")
    model = SentenceTransformer(sbert_model_name, device=device)
    
    class_names = sorted(descriptions.keys())
    print(f"Classes: {len(class_names)}")
    
    # Encode each description individually, then average per class
    enriched_bank = {}
    
    for class_name in class_names:
        descs = descriptions[class_name]
        print(f"  {class_name}: {len(descs)} descriptions")
        
        embeddings = model.encode(descs, convert_to_numpy=True, show_progress_bar=False)
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)
        
        enriched_bank[class_name] = {
            "descriptions": descs,
            "embeddings": embeddings.tolist(),
            "centroid": embeddings.mean(axis=0).tolist(),
        }
    
    # Save
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(enriched_bank, f, indent=2, ensure_ascii=False)
    
    print(f"\nSaved enriched bank to: {output_path}")
    print(f"Classes: {len(enriched_bank)}")
    print(f"Embedding dim: {len(list(enriched_bank.values())[0]['centroid'])}")


def main():
    parser = argparse.ArgumentParser(description="Build enriched SBERT reference bank")
    parser.add_argument("--descriptions", type=str, required=True, help="GPT-generated descriptions file")
    parser.add_argument("--output", type=str, default="data/ucf101_enriched_sbert_bank.json")
    parser.add_argument("--sbert-model", type=str, 
                        default="/data/c425/Akira/DAP_model/downloads/sbert_model")
    parser.add_argument("--device", type=str, default="cuda:1")
    args = parser.parse_args()
    
    descriptions = parse_descriptions(args.descriptions)
    print(f"Parsed {len(descriptions)} classes from {args.descriptions}")
    
    # Verify against expected UCF101 classes
    expected = 101
    if len(descriptions) != expected:
        print(f"[WARNING] Expected {expected} classes, got {len(descriptions)}")
        print(f"Missing: {set(range(expected)) - set(range(len(descriptions)))}")
    
    build_bank(descriptions, args.sbert_model, args.device, args.output)


if __name__ == "__main__":
    main()
