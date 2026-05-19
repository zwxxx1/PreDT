import pandas as pd
import torch
from torch.utils.data import DataLoader
from DataLoader import MutationDataset, collate_fn
from model import GraphEdgeNet
from Evaluate import evaluate
from utils import set_seed

# ==========================================================
# 1. Global Configurations
# ==========================================================
INPUT_FILE = "/data1/zhengwenxuan/work2/data/S571.xlsx"
FEATURE_DIR = "/data1/zhengwenxuan/work2/Pt/ism_outputs_eval/pt_files/"
CHECKPOINT_PATH = "/data1/zhengwenxuan/work2/checkpoints/run70_epoch4_P0.549_S0.530.pt"
OUTPUT_CSV = "S571_predictions_output.csv"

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
        pdb_col="pdb_id",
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


    results_df = pd.read_excel(INPUT_FILE)


    results_df["Predicted_dTm"] = preds


    results_df.to_csv(OUTPUT_CSV, index=False)
    print("✅ All done!")


if __name__ == "__main__":
    main()