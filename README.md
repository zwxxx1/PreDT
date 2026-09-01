# PreDT: Sequence-Based Protein Thermal Stability Prediction via Implicit Structure Models

PreDT predicts mutation-induced protein melting-temperature changes (ΔTm) from wild-type and mutant protein sequences. It uses an Implicit Structure Model (ISM) to obtain residue embeddings and contact maps, then combines graph convolution, Dual-Cross Attention, FiLM modulation, and pH information for prediction.

## Environment

The released workflow was developed with:

* Python 3.13.2
* PyTorch 2.6.0
* PyTorch Geometric 2.6.1
* CUDA-capable GPU for ISM feature extraction

Install the required Python packages:

```bash
pip install torch==2.6.0 torchvision torchaudio
pip install torch_geometric==2.6.1
pip install -r requirements.txt
```

## Repository structure

```text
PreDT/
├── Data/
│   ├── S4346.xlsx            # Training/development dataset
│   └── S571.xlsx             # Independent evaluation dataset
├── checkpoints/
│   ├── ism_pretrained.pth    # Download separately; see below
│   └── result.pt             # Download separately; see below
├── DataLoader.py             # Dataset loading and batch collation
├── Eval.py                   # Evaluation loop and metric reporting
├── extract.py                # ISM feature extraction for S571
├── metrics.py                # Regression and three-class evaluation metrics
├── model.py                  # PreDT model definition
├── requirements.txt          # Remaining Python dependencies
├── evaluate.py               # Evaluation and prediction
├── utils.py                  # Graph and device utilities
└── README.md
```

`Data` uses an uppercase **D**. Keep this capitalization unchanged when running on Linux.

## Model weights

Two weights are required and are intentionally hosted outside the code repository.

1. Download the upstream ISM weight `ism_t33_650M_uc30pdb` from [Hugging Face](https://huggingface.co/jozhang97/ism_t33_650M_uc30pdb), rename it to `ism_pretrained.pth`, and save it as:

   ```text
   checkpoints/ism_pretrained.pth
   ```

2. Download the trained PreDT checkpoint [`result.pt`](https://huggingface.co/WWNNNNN11/PreDT/resolve/main/result.pt) from the [PreDT model repository](https://huggingface.co/WWNNNNN11/PreDT), and save it as:

   ```text
   checkpoints/result.pt
   ```

## Input data

The released evaluation workflow uses `Data/S571.xlsx`. It requires these columns:

| Column | Description |
| --- | --- |
| `wt_seq` | Wild-type amino-acid sequence |
| `mut_seq` | Mutant amino-acid sequence |
| `pH` | Experimental pH |
| `dTm` | Experimental melting-temperature change |
| `pdb_id_filled` | Protein identifier used to name feature files |
| `mut_info` | Mutation identifier, for example `R50A` |
| `pos` | One-based mutation position |

For each row, `wt_seq[pos - 1]` should match the wild-type residue and `mut_seq[pos - 1]` the mutant residue.

## Reproducing S571 evaluation

### 1. Generate ISM features

After placing `ism_pretrained.pth` in `checkpoints/`, run:

```bash
python extract.py
```

The script reads `Data/S571.xlsx` and writes wild-type and mutant feature files to:

```text
Data/S571/pt_files/
```

Each feature file contains the input sequence, residue-level embeddings, and an ISM-derived contact map.

### 2. Run PreDT prediction

After placing `result.pt` in `checkpoints/`, run:

```bash
python evaluate.py
```

The script reads `Data/S571.xlsx` and `Data/S571/pt_files/`, then writes predictions to:

```text
S571output.csv
```

The output preserves the valid input rows and adds the `Predicted_dTm` column.

## Notes

* The repository uses paths relative to its root directory and does not depend on machine-specific absolute paths.
* ISM feature extraction uses CUDA when available and falls back to CPU otherwise; a CUDA GPU is strongly recommended for practical runtime.
* PreDT is intended for single amino-acid substitutions with valid sequence-position annotations.

