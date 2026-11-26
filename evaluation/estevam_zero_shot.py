"""
Estevam Protocol Estevam-compatible zero-shot Zero-Shot Evaluation on DAP-HPCF captions.
"""

import sys
import json
import re
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from tqdm import tqdm
from sklearn.neighbors import NearestNeighbors
from sentence_transformers import SentenceTransformer
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import load_config
from utils.checkpoint import load_checkpoint
from data.vocabulary import Vocabulary, SOS_IDX, EOS_IDX
from data.base_dataset import collate_fn
from data.ucf101_dap import UCF101DAPDataset
from models.dap_pcf import build_model_from_config


DATA_DIR = Path("/data-estevam_zero_shot/ucf101_texts")
SPLIT_FILE = Path("data-estevam_zero_shot/ucf101/texts/truezsl_splits.json")
SBERT_MODEL = "/sbert_model"
CHECKPOINT = "/best.pt"
VOCAB_ANET = "vocab/activitynet_captions_vocab.json"
VOCAB_UCF = "vocab/ucf101_dap_vocab.json"
OUTPUT = ""

MIN_WORDS_PER_SENTENCE = 15
MAX_SENTENCES_PER_CLASS = 10
TOP_K = [1, 5, 10]
K_NEIGHBORS = 1
METRIC = "cosine"


def normalize(name):
    return name.lower().replace(" ", "").replace("_", "")


def load_split(split_path):
    with open(split_path) as f:
        data = json.load(f)
    return data["training"], data["testing"]


def find_class_file(data_dir, class_name):
    base = class_name.lower()
    candidates = [
        data_dir / f"{base.replace(' ', '_')}.txt",
        data_dir / f"{base.replace(' ', '')}.txt",
        data_dir / f"{base}.txt",
        data_dir / f"{base.replace(' ', '-')}.txt",
    ]
    for c in candidates:
        if c.exists():
            return c
    norm = normalize(class_name)
    for f in data_dir.glob("*.txt"):
        if normalize(f.stem) == norm:
            return f
    return None


def load_class_sentences(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    cleaned = []
    for s in sentences:
        s = s.strip()
        if not s or s.startswith("=") or len(s.split()) < MIN_WORDS_PER_SENTENCE:
            continue
        cleaned.append(s)
    return cleaned[:MAX_SENTENCES_PER_CLASS]


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  Estevam Protocol Estevam-compatible zero-shot Zero-Shot Evaluation")
    print("=" * 60)

    train_classes, test_classes = load_split(SPLIT_FILE)
    print(f"  Train classes: {len(train_classes)}")
    print(f"  Test classes:  {len(test_classes)}")

    test_norm = {normalize(c): c for c in test_classes}
    print()

    print("  Loading class descriptions...")
    prototypes = []
    prototype_labels = []

    sbert = SentenceTransformer(SBERT_MODEL, device=str(device))

    missing = []
    for test_class in test_classes:
        filepath = find_class_file(DATA_DIR, test_class)
        if filepath is None:
            missing.append(test_class)
            continue
        sentences = load_class_sentences(filepath)
        if not sentences:
            missing.append(test_class)
            continue
        embs = sbert.encode(sentences, convert_to_numpy=True, show_progress_bar=False)
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        for e in embs:
            prototypes.append(e)
            prototype_labels.append(test_class)

    if missing:
        print(f"  [WARN] Missing: {missing}")

    X_prot = np.stack(prototypes)
    print(f"  Prototypes: {X_prot.shape[0]} vectors across {len(set(prototype_labels))} classes")
    print()

    vocab_anet = Vocabulary.load(VOCAB_ANET)
    vocab_ucf = Vocabulary.load(VOCAB_UCF)

    model = build_model_from_config(cfg, vocab_anet.size).to(device)
    load_checkpoint(CHECKPOINT, model, device=device)
    model.eval()

    dataset = UCF101DAPDataset(
        cfg=cfg,
        vocab=vocab_ucf,
        split="test",
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_fn)

    print("  Generating captions...")
    all_predictions = {}
    all_labels = {}
    for batch in tqdm(loader, desc="  Generating"):
        app = batch["appearance_features"].to(device)
        mot = batch["motion_features"].to(device)
        am = batch["appearance_mask"].to(device)
        mm = batch["motion_mask"].to(device)

        with torch.no_grad():
            gen = model.generate(app, mot, am, mm,
                                max_len=30, sos_idx=SOS_IDX, eos_idx=EOS_IDX, beam_size=1)

        for i, cid in enumerate(batch["clip_ids"]):
            all_predictions[cid] = vocab_anet.decode(gen[i].cpu().tolist())
            all_labels[cid] = batch["class_labels"][i]

    print(f"  Generated {len(all_predictions)} captions")

    filtered = {}
    for cid in all_predictions:
        norm = normalize(all_labels[cid])
        if norm in test_norm:
            filtered[cid] = {
                "caption": all_predictions[cid],
                "class": test_norm[norm],
            }

    print(f"  Filtered to Estevam-compatible zero-shot test classes: {len(filtered)} clips")
    print()

    print("  Encoding test captions...")
    X_test = []
    y_test = []
    clip_ids = []

    for cid, info in tqdm(filtered.items(), desc="  Encoding"):
        emb = sbert.encode([info["caption"]], convert_to_numpy=True, show_progress_bar=False)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        X_test.append(emb[0])
        y_test.append(info["class"])
        clip_ids.append(cid)

    X_test = np.stack(X_test)

    knn = NearestNeighbors(n_neighbors=max(TOP_K), metric=METRIC)
    knn.fit(X_prot)

    distances, indices = knn.kneighbors(X_test)

    correct = {k: 0 for k in TOP_K}
    per_clip = {}

    for i in range(len(X_test)):
        neighbors = indices[i]
        gt = y_test[i]
        neighbor_classes = [prototype_labels[n] for n in neighbors]

        for k in TOP_K:
            if gt in neighbor_classes[:k]:
                correct[k] += 1

        per_clip[clip_ids[i]] = {
            "caption": filtered[clip_ids[i]]["caption"],
            "ground_truth": gt,
            "top5_classes": neighbor_classes[:5],
            "top5_distances": distances[i][:5].tolist(),
        }

    total = len(X_test)
    print()
    print("=" * 60)
    print("  Results (Estevam Protocol)")
    print("=" * 60)
    for k in TOP_K:
        acc = 100.0 * correct[k] / total
        print(f"  Top-{k}: {acc:.2f}%  ({correct[k]}/{total})")
    print(f"\n  Estevam et al. (2024): Top-1 = 49.1% (5-model ensemble)")
    print()

    output = {
        "experiment": "UCF101 Estevam-compatible zero-shot Zero-Shot Estevam Protocol",
        "protocol": {
            "trained_on": "ActivityNet-Captions",
            "evaluated_on": "UCF101-DAP test",
            "estevam_zero_shot_split": "Estevam 0/34",
            "embedder": "paraphrase-distilroberta-base-v2",
            "min_words_per_sentence": MIN_WORDS_PER_SENTENCE,
            "max_sentences_per_class": MAX_SENTENCES_PER_CLASS,
            "knn_k": K_NEIGHBORS,
            "metric": METRIC,
            "decoding": "greedy",
        },
        "results": {
            f"top{k}": 100.0 * correct[k] / total for k in TOP_K
        },
        "samples": total,
        "prototypes": len(prototype_labels),
        "comparison": {"estevam_et_al_2024_top1": 49.1},
        "per_clip": per_clip,
    }

    out_path = Path(OUTPUT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    main()
