# Semantic Code Clone Detection System

<p align="center">
  <img src="assets/dataset_statistics.png" width="900"/>
</p>
<p align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Transformers](https://img.shields.io/badge/HuggingFace-CodeBERT-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

A deep learning system for detecting **semantic Java code clones** with **CodeBERT** and a **Siamese network**. AST-linearized input is available as an option.

The repo covers preprocessing, training, evaluation and inference. It includes sampled Java pairs from Project CodeNet and a small synthetic set for smoke tests. A BigCloneBench loader is included, but the results here are not from BigCloneBench.


---
## ✨ Features

- Comment removal, with optional identifier/literal normalization
- Optional AST input (Tree-Sitter, javalang fallback)
- CodeBERT / GraphCodeBERT backbone
- Siamese network with contrastive, cosine, triplet and NT-Xent losses
- Threshold chosen on the validation set
- Pair, batch and directory-scan inference
- Web UI (Flask) with a clone-type label
- Ablation and hyperparameter scripts


## 🏗️ System Architecture

```
Java Source Code
       │
       ▼
┌─────────────────────────────────────┐
│  1. Preprocessing Pipeline          │
│   • Comment removal (state machine) │
│   • Identifier normalization (opt.) │
│   • Literal normalization (opt.)    │
│   • Whitespace normalization        │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  2. AST Generation (optional)       │
│   • Tree-Sitter (primary)           │
│   • javalang (fallback)             │
│   • Linearization: preorder         │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  3. Transformer Encoding            │
│   • CodeBERT / GraphCodeBERT        │
│   • Mean/CLS/Max pooling            │
│   • Projection head (256-dim)       │
│   • L2 normalization                │
└──────────────┬──────────────────────┘
               │
        ┌──────┴──────┐
        │  Siamese    │  (shared weights)
        │  Network    │
        └──────┬──────┘
               │
               ▼
┌─────────────────────────────────────┐
│  4. Loss & Training                 │
│   • Contrastive Loss                │
│   • Cosine Similarity Loss          │
│   • Triplet Loss (in-batch negative)│
│   • NT-Xent Loss                    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  5. Inference & Evaluation          │
│   • Cosine similarity scoring       │
│   • Threshold optimization          │
│   • BigCloneEval hook (untested)    │
│   • Per clone-type breakdown        │
└─────────────────────────────────────┘
```

---

## 📂 Project Structure

```
semantic_clone_detection/
├── configs/
│   └── config.yaml              # Master configuration
├── src/
│   ├── dataset/
│   │   └── __init__.py          # BigCloneBench loader & dataset classes
│   ├── ast_processing/
│   │   └── __init__.py          # Tree-Sitter & javalang parsers, linearizer
│   ├── preprocessing/
│   │   └── __init__.py          # Comment removal, normalization, tokenization
│   ├── embeddings/
│   │   └── __init__.py          # CodeEmbeddingModel, EmbeddingGenerator
│   ├── models/
│   │   ├── __init__.py          # SiameseCloneDetector, loss functions
│   │   └── trainer.py           # Full training loop
│   ├── evaluation/
│   │   └── __init__.py          # Metrics, BigCloneEval integration
│   └── utils/
│       └── __init__.py          # Config, logging, reproducibility
├── scripts/
│   ├── train.py                 # Training entry point
│   ├── inference.py             # Clone detection inference
│   ├── evaluate.py              # Full evaluation pipeline
│   └── preprocess.py            # Dataset preprocessing
├── experiments/
│   └── run_experiments.py       # Ablation studies & hyperparameter search
├── tests/
│   └── test_all.py              # Comprehensive unit tests
├── data/
│   ├── raw/                     # BigCloneBench database + IJaDataset
│   ├── processed/               # Preprocessed pairs (JSON cache)
│   └── embeddings/              # Cached embeddings (numpy)
├── checkpoints/                 # Saved model checkpoints
├── results/                     # Evaluation results & plots
├── requirements.txt
└── setup.py
```

---

## ⚙️ Installation

### 1. Install Dependencies

```bash
git clone <this-repo>
cd semantic_clone_detection
pip install -r requirements.txt
```

### 2. Download BigCloneBench

```bash
# Download BCB database (~2GB)
mkdir -p data/raw/bigclonebench
wget https://github.com/clonebench/BigCloneBench/releases/download/v2.0/bigclonebench.db \
     -O data/raw/bigclonebench/bigclonebench.db

# Download IJaDataset (source files, ~25GB)
# See: https://github.com/clonebench/BigCloneBench
# Extract to: data/raw/bigclonebench/IJaDataset/
```

### 3. (Optional) Download BigCloneEval

```bash
git clone https://github.com/jeffsvajlenko/BigCloneEval \
          data/raw/BigCloneEval
```

---

## 🚀 Quick Start

### Development (Synthetic Data)

Test the full pipeline without downloading BigCloneBench:

```bash
# Preprocess synthetic data
python scripts/preprocess.py --config configs/config.yaml --synthetic

# Train on synthetic data (fast)
python scripts/train.py --config configs/config.yaml \
    --synthetic --epochs 3 --max-pairs 1000

# Evaluate
python scripts/evaluate.py --config configs/config.yaml \
    --model checkpoints/best_model.pt --synthetic
```

### Training on the included CodeNet pairs

```bash
P=hf_qiankunmu__Project_CodeNet_Python800_and_Java250
python scripts/train.py --config configs/config.yaml --pairs-prefix $P
python scripts/evaluate.py --config configs/config.yaml \
    --model checkpoints/best_model.pt --pairs-prefix $P --plots
```

A GPU is strongly recommended. Add `--use-ast` to train on AST input; evaluation and inference then follow the checkpoint's setting.

### Training on BigCloneBench (not yet tested)

```bash
# Step 1: Preprocess (run once)
python scripts/preprocess.py --config configs/config.yaml

# Step 2: Train
python scripts/train.py \
    --config configs/config.yaml \
    --backbone microsoft/codebert-base

# Step 3: Evaluate with BigCloneEval
python scripts/evaluate.py \
    --config configs/config.yaml \
    --model checkpoints/best_model.pt \
    --optimize-threshold \
    --bce \
    --plots
```

### Inference

```bash
# Compare two Java files
python scripts/inference.py \
    --mode pair \
    --file1 Method1.java \
    --file2 Method2.java

# Scan a Java project for clones
python scripts/inference.py \
    --mode scan \
    --source-dir /path/to/project/src

# Batch evaluation from CSV
python scripts/inference.py \
    --mode batch \
    --input pairs.csv \
    --output results.csv
```

---

## 🖥️ Web App

```bash
python app.py        # then open http://localhost:5050
```

The app loads `checkpoints/best_model.pt` (not included in the repo; train it first). Without it, the app falls back to a simple token-overlap heuristic.

### How the clone type is labelled

The model only decides **clone or not**. The type shown in the web app comes from rules:

| Label | Rule |
|---|---|
| T1: exact | Same tokens, ignoring comments and whitespace |
| T2: renamed | Same tokens after consistent renaming and replacing literal values |
| Likely T3 | Model says clone, and at least 50% of statements match |
| Likely T4 | Model says clone, and less than 50% of statements match |
| Not a clone | Model says no, and it is not T1 or T2 |

T3 and T4 labels are estimates based on a chosen cut-off. They are not learned by the model and have not been evaluated.

---

## 🔧 Configuration

All settings in `configs/config.yaml`. Key options:

```yaml
model:
  backbone: "microsoft/codebert-base"     # or "microsoft/graphcodebert-base"
  projection_dim: 256                      # embedding output dimension
  siamese:
    loss: "contrastive"                    # contrastive | cosine | triplet | ntxent
    margin: 1.0

training:
  epochs: 10
  batch_size: 8
  learning_rate: 2.0e-5
  fp16: true                               # mixed precision

preprocessing:
  remove_comments: true
  normalize_identifiers: false
  normalize_literals: false

ast:
  parser: "tree-sitter"                   # tree-sitter | javalang
  traversal: "preorder"                   # preorder | postorder | bfs
```

---

## 🧪 Experiments

### Ablation Studies

```bash
# Run all ablation experiments
python experiments/run_experiments.py --suite ablation --synthetic

# Run specific experiments
python experiments/run_experiments.py \
    --suite ablation \
    --experiments loss_contrastive loss_cosine loss_triplet \
    --synthetic

# Dry run (preview without executing)
python experiments/run_experiments.py --suite ablation --dry-run
```

### Hyperparameter Search

```bash
python experiments/run_experiments.py --suite hyperparam --synthetic
```

---

## Unit Tests

```bash
# Run all tests
python -m pytest tests/test_all.py -v

# Run specific test classes
python -m pytest tests/test_all.py::TestCommentRemover -v
python -m pytest tests/test_all.py::TestEvaluationMetrics -v
python -m pytest tests/test_all.py::TestPipelineIntegration -v

# With coverage
python -m pytest tests/test_all.py --cov=src --cov-report=html
```

---

## 📊 Evaluation Metrics

| Metric | Description |
|---|---|
| **Accuracy** | Overall correct classifications |
| **Precision** | Fraction of detected clones that are true clones |
| **Recall** | Fraction of true clones detected (detection rate) |
| **F1 Score** | Harmonic mean of precision and recall |
| **ROC-AUC** | Area under ROC curve; threshold-independent |
| **PR-AUC** | Area under precision-recall curve |

### Per Clone-Type Breakdown

The system evaluates recall separately for each clone type:

| Type | Description | Challenge |
|---|---|---|
| T1 | Exact copies | Trivial |
| T2 | Renamed identifiers | Easy |
| **T3** | Modified clones (statements added/changed) | **Hard** |
| **T4** | Semantic clones (same behavior, different implementation) | **Very Hard** |

---

## Model Details

### Encoder: CodeBERT

- Pre-trained on 6 programming languages + natural language
- 125M parameters, 12 transformer layers
- Context window: 512 tokens
- Output: 768-dimensional hidden states

### Siamese Network

- Shared encoder weights for both inputs
- Mean pooling over token embeddings
- Projection MLP: 768 → 256 dimensions
- L2 normalization for cosine similarity

### Loss Functions

**Contrastive Loss** (default):
```
L = y·D² + (1-y)·max(0, margin - D)²
```
Where D = Euclidean distance, y = 1 for clones.

**Cosine Similarity Loss**:
```
L = y·(1 - cos_sim) + (1-y)·max(0, cos_sim - margin)
```

**Triplet Loss** with in-batch hard negatives:
```
L = max(0, d(a,p) - d(a,n) + margin)
```

---

## 📈 Results

CodeNet Java test split (600 pairs, balanced; clones are different solutions to the same problem):

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.63 | 0.58 | 0.91 | 0.71 | 0.72 |

These come from an **earlier version of the pipeline** (normalized identifiers, and a threshold tuned on the test set, so they are optimistic). For reference, predicting "clone" for every pair gives F1 0.67. They will be replaced after retraining.

`results/test_results.json` (all 1.0) comes from synthetic data with the same pairs in train and test. It is not a performance result.

---

## Reproducibility

All experiments use fixed seeds. Key settings:
- `configs/config.yaml`: `project.seed: 42`
- `scripts/train.py`: `set_seed(args.seed)`
- Dataset splits are stratified and deterministic

---


## Citations

```bibtex
@inproceedings{feng2020codebert,
  title={CodeBERT: A Pre-Trained Model for Programming and Natural Languages},
  author={Feng, Zhangyin and others},
  booktitle={EMNLP Findings},
  year={2020}
}

@inproceedings{bigclonebench,
  title={BigCloneBench: A Benchmark for Big Data Code Clone Detection},
  author={Svajlenko, Jeffrey and Islam, Judith and Keivanloo, Iman and Roy, Chanchal and Mia, Mohammad},
  booktitle={ICSME},
  year={2014}
}
```
