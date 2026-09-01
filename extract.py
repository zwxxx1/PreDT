import pandas as pd
from pathlib import Path
import torch
import esm


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
ISM_WEIGHT_PATH = CHECKPOINT_DIR / "ism_pretrained.pth"
INPUT_FILE = DATA_DIR / "S571.xlsx"
FEATURE_DIR = DATA_DIR / "S571" / "pt_files"
PDB_COLUMN = "pdb_id_filled"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================================
# 1. Load ESM2 model
# ==========================================================
print(f"🔹 Loading ISM model on {DEVICE} ...")

# 1️⃣ Load pretrained ESM model with the same architecture
model, alphabet = esm.pretrained.load_model_and_alphabet("esm2_t33_650M_UR50D")

# 2️⃣ Load your custom fine-tuned weights
if not ISM_WEIGHT_PATH.exists():
    raise FileNotFoundError(
        f"ISM checkpoint not found: {ISM_WEIGHT_PATH}. "
        "Download it and save it as checkpoints/ism_pretrained.pth."
    )

checkpoint = torch.load(ISM_WEIGHT_PATH, map_location=DEVICE)

# 3️⃣ Load weights into model
model.load_state_dict(checkpoint, strict=False)

# 4️⃣ Set model to evaluation mode and move to GPU
model.eval().to(DEVICE)

# 5️⃣ Get batch converter
batch_converter = alphabet.get_batch_converter()

print("✅ Model loaded successfully!")


# ==========================================================
# 2. Feature extraction
# ==========================================================
def extract_features(seq, pdb_id, tag, save_dir):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{pdb_id}_{tag}.pt"

    # Skip if file already exists
    if save_path.exists():
        return False

    batch_labels, batch_strs, batch_tokens = batch_converter([(pdb_id, seq)])
    batch_tokens = batch_tokens.to(DEVICE)

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=True)

        # residue-level embeddings [L, d]
        token_reps = results["representations"][33][0, 1:-1].cpu()

        # contact map [L, L]
        contacts = results["contacts"][0].cpu()

    torch.save(
        {
            "sequence": seq,
            "residue_features": token_reps,
            "contacts": contacts,
        },
        save_path,
    )

    print(f"[Saved] {save_path.name} (len={len(seq)})")
    return True


# ==========================================================
# 3. Dataset processing
# ==========================================================
def process_dataset(excel_path, save_dir, seen_wt):
    df = pd.read_excel(excel_path)

    if PDB_COLUMN not in df.columns:
        raise KeyError(f"Input file must contain the '{PDB_COLUMN}' column.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    wt_count, mut_count = 0, 0

    for _, row in df.iterrows():
        pdb_id = str(row[PDB_COLUMN]).strip()
        mut_info = str(row["mut_info"]).strip()
        wt_seq = str(row["wt_seq"]).strip()
        mut_seq = str(row["mut_seq"]).strip()

        # Generate WT features
        if pdb_id not in seen_wt:
            if extract_features(wt_seq, pdb_id, "wt", save_dir):
                wt_count += 1
            seen_wt.add(pdb_id)

        # Generate mutant features
        if extract_features(mut_seq, pdb_id, mut_info, save_dir):
            mut_count += 1

    return wt_count, mut_count


# ==========================================================
# 4. Utility: count generated files
# ==========================================================
def count_wt_mut(pt_dir):
    pt_dir = Path(pt_dir)
    all_files = list(pt_dir.glob("*.pt"))

    wt_files = [f for f in all_files if f.stem.endswith("_wt")]
    mut_files = [f for f in all_files if not f.stem.endswith("_wt")]

    return len(wt_files), len(mut_files)


# ==========================================================
# 5. Run pipeline
# ==========================================================
seen_wt = set()

print(f"\n🚀 Generating features for {INPUT_FILE.name} ...")
train_wt, train_mut = process_dataset(INPUT_FILE, FEATURE_DIR, seen_wt)

train_wt_all, train_mut_all = count_wt_mut(FEATURE_DIR)

print("\n" + "=" * 65)
print("✅ Feature generation results:")
print(f"  Newly generated WT: {train_wt}, Mut: {train_mut}")
print(f"  Current total WT: {train_wt_all}, Mut: {train_mut_all}")
print("=" * 65)
