# DAP-PCF: Descriptive Action Prediction via Progressive Cross-Modal Fusion

Official research code for **DAP-PCF**, the empirical implementation of **Descriptive Action Prediction (DAP)** used in the accompanying manuscript.

DAP-PCF predicts an action-centered natural-language description from observed video evidence using frozen appearance and motion representations, progressive cross-modal fusion, causal temporal encoding, and autoregressive decoding.

## Released resources

- **UCF101-DAP dataset:** https://huggingface.co/datasets/akiradavid27/UCF101-DAP
- This repository: model, training, generation, evaluation, and feature-extraction code.

The original UCF101 and ActivityNet-Captions videos are not redistributed here.

## Architecture

The canonical constant-resolution configuration uses three progressive fusion stages. At each stage, the evolving fused representation queries the fixed appearance and motion streams through parallel cross-attention branches. The attended streams are concatenated, projected back to the model dimension, and refined through residual/normalization and feed-forward blocks.

The repository also retains the hierarchical progressive fusion (HPCF) implementation used in the architectural comparison. Setting `pool_factor: 1` preserves temporal resolution; `pool_factor: 2` performs hierarchical temporal pooling between stages.

Main visual backbones:

- Appearance: CLIP ViT-B/32, frozen, per-frame features (`512` dimensions)
- Motion: Video Swin Tiny pretrained on Kinetics-400, frozen, spatiotemporal features (`768` dimensions)
- Model dimension: `512`
- Causal temporal encoder: 4 layers, 8 heads
- Autoregressive decoder: 4 layers, 8 heads

## Repository structure

```text
configs/          Reproducible experiment configurations
data/             Dataset loaders and vocabulary utilities
evaluation/       Caption metrics and SBERT action-semantic retrieval
models/           Fusion modules, causal encoder, decoder, and DAP model
scripts/          Feature extraction, training, generation, and evaluation
utils/            Configuration and checkpoint utilities
vocab/            Vocabulary files used by the released experiments
```

## Installation

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

CLIP is installed from the official OpenAI repository by `requirements.txt`.

> The exact CUDA-enabled PyTorch build should be selected for the local CUDA environment when necessary. See https://pytorch.org/get-started/locally/.

## Data setup

### UCF101-DAP

Download the annotation release from:

https://huggingface.co/datasets/akiradavid27/UCF101-DAP

Place the finalized annotation JSON where `paths.annotations_root` points. The loader expects `final_pseudolabels_v1.json` for the provenance-rich release format.

The deterministic dataset partition used in the manuscript is group-disjoint:

- train: groups 1–20 — 10,699 clips
- validation: groups 21–23 — 1,560 clips
- test: groups 24–25 — 1,061 clips

### Observation protocol

The reported UCF101-DAP partial-observation experiments use the **frame-bounded observation** protocol. Feature extraction is performed independently for the first 25%, 50%, and 100% of each raw video; the dataset loader then selects the corresponding ratio-specific feature directory. No post-hoc temporal slicing of full-video features is used.

Expected feature layout:

```text
features/ucf101_dap/
├── r025/
│   ├── appearance/
│   └── motion/
├── r050/
│   ├── appearance/
│   └── motion/
└── r100/
    ├── appearance/
    └── motion/
```

Generate UCF101-DAP frame-bounded features with:

```bash
python scripts/extract_features.py --config configs/ucf101_pcf.yaml
```

## Vocabulary

A vocabulary can be rebuilt from the annotations with:

```bash
python scripts/build_vocab.py --config configs/ucf101_pcf.yaml --min-freq 2
```

The vocabulary used in the experiments is also included under `vocab/`.

## Training

Canonical constant-resolution experiment:

```bash
python scripts/train.py \
  --config configs/ucf101_pcf.yaml \
  --exp-name ucf101_pcf_seed42
```

Hierarchical comparison:

```bash
python scripts/train.py \
  --config configs/ucf101_hpcf.yaml \
  --exp-name ucf101_hpcf_seed42
```

The five repeated seeds reported in the manuscript are `42`, `7`, `1337`, `2024`, and `31415`. See `configs/SEEDS.md`.

## Partial-observation experiments

Fixed-ratio configurations are provided for 25%, 50%, and 100% observation:

```text
configs/ucf101_r025.yaml
configs/ucf101_r050.yaml
configs/ucf101_r100.yaml
```

The mixed-ratio configuration is:

```text
configs/ucf101_mixed.yaml
```

## Architectural ablations

Representative configurations are included for:

- appearance-motion concatenation
- one-stage progressive fusion
- two-stage progressive fusion
- unidirectional/branch ablation
- constant-resolution progressive fusion
- hierarchical progressive fusion

See the corresponding files under `configs/`.

## Generation and evaluation

Generate descriptions from a trained checkpoint:

```bash
python scripts/generate.py \
  --config configs/ucf101_pcf.yaml \
  --checkpoint checkpoints/<experiment>/best.pt \
  --split test
```

The evaluation package includes conventional caption metrics and SBERT-based action-semantic retrieval used as a post-generation semantic evaluation.

## ActivityNet-Captions

The ActivityNet configuration used for the reported cross-dataset experiment is provided as:

```text
configs/activitynet_pcf.yaml
```

The released configuration preserves three progressive fusion stages at constant temporal resolution (`pool_factor: 1`) together with the dataset-specific optimization settings used in the final experiment.

ActivityNet videos and captions must be obtained separately and the paths in the configuration updated accordingly.

## Pretrained visual encoders

Feature extraction uses frozen pretrained visual encoders. The feature-extraction script loads torchvision's official `Swin3D_T_Weights.KINETICS400_V1` weights for the motion backbone. CLIP ViT-B/32 weights can be loaded through the OpenAI CLIP package or from a local checkpoint specified in the configuration.

## Reproducibility notes

- Frozen visual features are extracted offline.
- UCF101-DAP observation ratios are enforced at the raw-frame boundary before feature extraction.
- Scheduled sampling is implemented but disabled in the final configurations.
- Greedy decoding (`beam_size: 1`) is used for the reported final experiments.
- The detailed architectural ablation is a single-seed study unless otherwise stated in the manuscript.

## Citation

Citation details will be updated after publication of the associated paper.

## License

Code is released under the MIT License. Dataset annotations are licensed separately under CC BY 4.0 in the UCF101-DAP Hugging Face repository.
