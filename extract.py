import pandas as pd
from pathlib import Path
import torch
import esm

# ==========================================================
# 1. Load ESM2 model
# ==========================================================
print("🔹 Loading ISM model ...")

# 1️⃣ Load pretrained ESM model with the same architecture
model, alphabet = esm.pretrained.load_model_and_alphabet("esm2_t33_650M_UR50D")

# 2️⃣ Load your custom fine-tuned weights
checkpoint = torch.load(
    "../data/ism_t33_650M_uc30pdb/ism_t33_650M_uc30pdb.pth",
    map_location="cuda"
)

# 3️⃣ Load weights into model
model.load_state_dict(checkpoint, strict=False)

# 4️⃣ Set model to evaluation mode and move to GPU
model.eval().cuda()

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
    batch_tokens = batch_tokens.cuda()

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

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    wt_count, mut_count = 0, 0

    for _, row in df.iterrows():
        pdb_id = str(row["pdb_id"]).strip()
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
train_excel = "../data/案例.xlsx"
train_dir = "test2/pt_files"

seen_wt = set()

print("\n🚀 Generating training set features ...")
train_wt, train_mut = process_dataset(train_excel, train_dir, seen_wt)

train_wt_all, train_mut_all = count_wt_mut(train_dir)

print("\n" + "=" * 65)
print("✅ Training set generation results:")
print(f"  Newly generated WT: {train_wt}, Mut: {train_mut}")
print(f"  Current total WT: {train_wt_all}, Mut: {train_mut_all}")
print("=" * 65)
