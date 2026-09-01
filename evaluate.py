import pandas as pd
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from DataLoader import MutationDataset, collate_fn
from model import GraphEdgeNet
from Eval import evaluate
from utils import set_seed

# ==========================================================
# 1. Global Configurations
# ==========================================================
PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_ROOT / "Data" / "S571.xlsx"
FEATURE_DIR = PROJECT_ROOT / "Data" / "S571" / "pt_files"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "result.pt"
OUTPUT_CSV = PROJECT_ROOT / "S571output.csv"

BATCH_SIZE = 64
SEED = 2025


# ==========================================================
# 2. Initialization & Data Loading
# ==========================================================
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔹 Using device: {device}")

    print("🔹 Loading dataset...")

    test_dataset = MutationDataset(
        INPUT_FILE,
        FEATURE_DIR,
        target="dTm",
        pdb_col="pdb_id_filled",
        mut_info_col="mut_info",
        mode="forward"
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # ==========================================================
    # 3. Model Setup
    # ==========================================================
    print("🔹 Building model...")
    model = GraphEdgeNet(in_dim=1280).to(device)

    print(f"🔹 Loading weights from: {CHECKPOINT_PATH}")
    state_dict = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # ==========================================================
    # 4. Evaluation & Inference
    # ==========================================================
    print("\n🚀 Running inference...")
    test_metrics, preds, labels = evaluate(
        model,
        test_loader,
        device,
        desc="Loaded Model Test"
    )

    # ==========================================================
    # 5. Save Detailed Predictions
    # ==========================================================
    print(f"\n💾 Saving detailed prediction results to {OUTPUT_CSV}...")


    # MutationDataset filters rows whose pdb_id or mut_info is missing.
    # Save predictions against the exact rows that entered the model.
    results_df = test_dataset.df.copy().reset_index(drop=True)

    if len(results_df) != len(preds):
        raise ValueError(
            f"Prediction count mismatch: dataset={len(results_df)}, "
            f"predictions={len(preds)}"
        )

    results_df["Predicted_dTm"] = preds


    results_df.to_csv(OUTPUT_CSV, index=False)
    print("✅ All done!")


if __name__ == "__main__":
    main()
