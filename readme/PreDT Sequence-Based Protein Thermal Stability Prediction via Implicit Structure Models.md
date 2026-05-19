# PreDT: Sequence-Based Protein Thermal Stability Prediction via Implicit Structure Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch 2.6](https://img.shields.io/badge/PyTorch-2.6-red.svg)](https://pytorch.org/)

**An end-to-end deep learning framework that accurately predicts mutation-induced protein stability changes (ΔTm) using only sequence data, bypassing the need for explicit 3D structures.**

---

## 📖 Introduction

Predicting how amino acid substitutions affect protein thermal stability  is a fundamental challenge in protein engineering and structural biology. Traditional structure-based methods often rely on computationally expensive tools like AlphaFold2, while purely sequence-based methods struggle to capture critical spatial dependencies. 

**PreDT** bridges this gap. By utilizing a pre-trained Implicit Structure Model (ISM) to infer residue contact maps directly from wild-type and mutant sequences, PreDT elegantly extracts structural contexts without requiring experimentally resolved 3D coordinates. Powered by Graph Convolutional Networks (GCNs) and a novel Dual-Cross Attention mechanism, it seamlessly fuses multi-scale features to achieve highly accurate stability predictions.

> 💡 **Visual Overview**
>
> ![architecture](C:\Users\Administrator\Desktop\readme\assets\architecture.png)
### ✨ Key Highlights

* 🚀 **Sequence-In, Structure-Aware:** Eliminates the heavy computational bottleneck of 3D structure prediction by deriving implicit geometric contexts directly from 1D sequences.
* 🧠 **Synergistic Feature Fusion:** Employs a Dual-Cross Attention module to model local sequence-structure interactions, and a Feature-wise Linear Modulation  layer to adaptively condition local mutations on the global structural environment.
* ⚖️ **Thermodynamically Consistent:** Naturally captures the anti-symmetric physical nature of reverse mutations without relying on explicit symmetry constraints or data augmentation.
* 🏆 **State-of-the-Art Performance:** Consistently outperforms existing sequence- and structure-based baselines on the S571 independent benchmark.

## 🛠️ Requirements & Installation

### Environment Specifications
Our model was implemented and tested under the following hardware and software configurations:
* **OS**: Linux / Windows
* **GPU**: NVIDIA GeForce RTX 3090 (24 GB)
* **Python**: 3.13.2
* **PyTorch**: 2.6.0
* **PyTorch Geometric**: 2.6.1

### Installation Guide
We highly recommend using [Conda](https://docs.conda.io/en/latest/) to manage your environment to avoid dependency conflicts.

**1. Clone the repository**

```bash
git clone [https://github.com/YourUsername/PreDT.git](https://github.com/YourUsername/PreDT.git)
cd PreDT
```
**2. Create and activate a virtual environment**

```bash
conda create -n PreDT python=3.13.2
conda activate PreDT
```
**3. Install Core Deep Learning Libraries**

⚠️ **Important:** Please install `torch` and `torch_geometric` manually to match your local CUDA toolkit version before installing other dependencies. The following command is an example for **CUDA 12.6**:

```bash
pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install torch_geometric==2.6.1
```

**4.Install remaining dependencies**

Once the core libraries are successfully installed, install the rest of the required packages using our provided `requirements.txt`:

```bash
pip install -r requirements.txt
```
---

## 📁 Repository Structure

```text
PreDT/
├── data/                   # Directory for training and testing datasets
│   ├── S4346.xlxs
│   └── S571.xlxs
├── checkpoints/            # Directory for pre-trained model weights
│   └── predt_best.pth
├── models/                 # Model architecture definitions (GCN, FiLM, Attention)
├── utils/                  # Helper functions for data loading and feature extraction
├── evaluate.py             # Script for model evaluation/inference
├── requirements.txt        # Core dependencies
└── README.md
```
### Step 1: Download Official ISM Weights
Before running the pipeline, you must obtain the pre-trained weights for the upstream Implicit Structure Model (ISM).
* Download the official ISM checkpoint (`ism_t33_650M_uc30pdb`) from HuggingFace:
  👉 **[jozhang97/ism_t33_650M_uc30pdb](https://huggingface.co/jozhang97/ism_t33_650M_uc30pdb)**
* Please rename the downloaded weight file to `ism_pretrained.pth` and place it into the `checkpoints/` directory as shown below:
  ```text
  checkpoints/
  ├── ism_pretrained.pth
  └── result.pt```
### Step 2: Prepare Input Data Format
Your input dataset (e.g., `S571.xlxs`) must strictly follow our reference schema. Ensure your `.xlxs` file contains the specific column headers and data types. **The provided data should look exactly like this:**

| name | wt_seq | mut_seq | pH | pdb_id | mut_info | pos | fr1 | to1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P19873 | SSCPGKSS... | SSCPGKSS... | 2.5 | P19873 | R50A | 50 | R | A |
### Step 3: Extract and Save Features
Run the feature extraction script. This script utilizes the pre-trained ISM to process the sequences and extract critical structural contexts.

```bash
python extract_features.py --input data/S571_test.csv --ism_weight checkpoints/ism_pretrained.pth --output_dir data/pt_files/
```

> **Output details:** The script will generate PyTorch tensor files (`.pt`) and save them in the newly created `data/pt_files/` directory. You will get separate files for wild-type (`{pdb_id}_wt.pt`) and mutant (`{pdb_id}_{mut_info}.pt`) sequences. Each file contains a dictionary with:
> 
> * `sequence`: The amino acid sequence.
> * `residue_features`: The extracted residue-level embeddings [L, d].
> * `contacts`: The inferred residue-residue contact map [L, L].

### Step 4: Run Inference and Output Results
Feed the saved features into the downstream PreDT model. The script will execute the inference pipeline and output the final prediction metrics directly to your console.

```bash
python evaluate.py
```