# PreDT: Sequence-Based Protein Thermal Stability Prediction via Implicit Structure Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-red.svg)](https://pytorch.org/)

**An end-to-end deep learning framework that accurately predicts mutation-induced protein stability changes (ΔTm) using only sequence data, bypassing the need for explicit 3D structures.**

---

## 📖 Introduction

Predicting how amino acid substitutions affect protein thermal stability is a fundamental challenge in protein engineering and structural biology. Traditional structure-based methods often rely on computationally expensive tools such as AlphaFold2, while purely sequence-based methods struggle to capture critical spatial dependencies.

**PreDT** bridges this gap. By utilizing a pre-trained Implicit Structure Model (ISM) to infer residue contact maps directly from wild-type and mutant sequences, PreDT extracts structural contexts without requiring experimentally resolved 3D coordinates. Powered by Graph Convolutional Networks (GCNs) and a Dual-Cross Attention mechanism, it fuses multi-scale features to predict stability changes.

> 💡 **Visual Overview**
>
> ![architecture](assets/architecture.png)

### ✨ Key Highlights

* 🚀 **Sequence-In, Structure-Aware:** Eliminates the bottleneck of explicit 3D structure prediction by deriving implicit geometric contexts directly from sequences.
* 🧠 **Synergistic Feature Fusion:** Employs Dual-Cross Attention to model local sequence-structure interactions and Feature-wise Linear Modulation to condition local mutations on the global structural environment.
* ⚖️ **Thermodynamically Consistent:** Models forward and reverse mutation directions through paired wild-type and mutant representations.
* 🏆 **Independent Evaluation:** Evaluated on the S571 independent benchmark.

## 🛠️ Requirements & Installation

### Environment Specifications

Our model was implemented and tested under the following hardware and software configurations:

* **OS**: Linux / Windows
* **GPU**: NVIDIA GeForce RTX 3090 (24 GB)
* **Python**: 3.13.2
* **PyTorch**: 2.6.0
* **PyTorch Geometric**: 2.6.1

### Installation Guide

We highly recommend using [Conda](https://docs.conda.io/en/latest/) to manage your environment and avoid dependency conflicts.

**1. Clone the repository**

```bash
git clone https://github.com/xialab-ahu/PreDT.git
cd PreDT
```

**2. Create and activate a virtual environment**

```bash
conda create -n PreDT python=3.13.2
conda activate PreDT
```

**3. Install Core Deep Learning Libraries**

⚠️ **Important:** Install `torch` and `torch_geometric` to match your local CUDA toolkit before installing the remaining dependencies. The following is an example for **CUDA 12.6**:

```bash
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install torch_geometric==2.6.1
```

**4. Install remaining dependencies**

```bash
pip install -r requirements.txt
```

---

## 📁 Repository Structure

```text
PreDT/
├── Data/                    # Training and evaluation datasets
│   ├── S4346.xlsx           # Training/development dataset
│   └── S571.xlsx            # Independent evaluation dataset
├── checkpoints/             # Place downloaded model weights here
│   ├── ism_pretrained.pth   # Upstream ISM checkpoint
│   └── result.pt            # Trained PreDT checkpoint
├── DataLoader.py            # Dataset loading and batch collation
├── Eval.py                  # Evaluation loop
├── extract.py               # ISM feature extraction for S571
├── evaluate.py              # PreDT evaluation and prediction
├── metrics.py               # Regression and classification metrics
├── model.py                 # PreDT architecture definition
├── requirements.txt         # Remaining Python dependencies
├── utils.py                 # Graph construction and utility functions
└── README.md
```

> **Note:** `Data` uses an uppercase **D**. Keep this capitalization unchanged when running on Linux.

### Step 1: Download Model Weights

Before running the pipeline, download the two required model weights and place them in `checkpoints/`.

* Download the upstream ISM checkpoint (`ism_t33_650M_uc30pdb`) from Hugging Face:
  👉 **[jozhang97/ism_t33_650M_uc30pdb](https://huggingface.co/jozhang97/ism_t33_650M_uc30pdb)**
* Rename the downloaded ISM weight file to `ism_pretrained.pth`.
* Download the trained PreDT checkpoint:
  👉 **[WWNNNNN11/PreDT](https://huggingface.co/WWNNNNN11/PreDT)**
* Save the PreDT checkpoint as `result.pt`.

```text
checkpoints/
├── ism_pretrained.pth
└── result.pt
```

### Step 2: Prepare Input Data Format

The released evaluation workflow uses `Data/S571.xlsx`. The input spreadsheet must contain the following columns and data types:

| name | wt_seq | mut_seq | pH | dTm | pdb_id_filled | mut_info | pos | fr1 | to1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P19873 | SSCPGKSS... | SSCPGKSS... | 2.5 | 1.2 | P19873 | R50A | 50 | R | A |

`pos` is one-based: `wt_seq[pos - 1]` should equal `fr1`, and `mut_seq[pos - 1]` should equal `to1`.

### Step 3: Extract and Save Features

Run the feature extraction script after placing the ISM weight in `checkpoints/`:

```bash
python extract.py
```

> **Output details:** The script reads `Data/S571.xlsx` and generates PyTorch tensor files (`.pt`) in `Data/S571/pt_files/`. It creates separate wild-type (`{pdb_id}_wt.pt`) and mutant (`{pdb_id}_{mut_info}.pt`) files. Each file contains:
>
> * `sequence`: The amino-acid sequence.
> * `residue_features`: Extracted residue-level embeddings `[L, d]`.
> * `contacts`: The inferred residue-residue contact map `[L, L]`.

### Step 4: Run Inference and Output Results

After placing `result.pt` in `checkpoints/`, run:

```bash
python evaluate.py
```

The script evaluates PreDT on `Data/S571.xlsx` using the generated features and writes the prediction table to:

```text
S571output.csv
```
