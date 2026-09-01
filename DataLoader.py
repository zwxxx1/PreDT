import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path

class MutationDataset(Dataset):
    def __init__(self, metadata_file, pt_folder, target="dTm",
                 pdb_col="pdb_id_filled", mut_info_col="mut_info",
                 mode="forward"):
        """
        mode:
            - forward: 只正向
            - reverse: 只反向
            - both:    每条样本自动扩成正向+反向（不改变 collate_fn）
        """
        self.df = pd.read_excel(metadata_file)
        self.pt_folder = Path(pt_folder)
        self.target = target
        self.pdb_col = pdb_col
        self.mut_info_col = mut_info_col
        self.mode = mode

        required_columns = [self.pdb_col, self.mut_info_col, self.target,
                            "pH", "pos", "wt_seq", "mut_seq"]
        missing_columns = [col for col in required_columns if col not in self.df.columns]
        if missing_columns:
            raise KeyError(
                f"Missing required columns in {metadata_file}: {missing_columns}"
            )

        # 过滤缺失
        self.df = self.df[self.df[self.pdb_col].notna() & self.df[self.mut_info_col].notna()]
        self.df = self.df.reset_index(drop=True)

    # --------------------------
    # 样本数量
    # --------------------------
    def __len__(self):
        if self.mode == "both":
            return len(self.df) * 2   # 每条样本展开成正反两个
        return len(self.df)

    # --------------------------
    # 加载一条数据
    # --------------------------
    def load_pair(self, row, reverse=False):
        pdb_id = str(row[self.pdb_col]).strip()
        mut_info = str(row[self.mut_info_col])
        label = float(row[self.target]) if pd.notna(row[self.target]) else 0.0
        ph = float(row["pH"]) if pd.notna(row["pH"]) else 7.0
        pos = int(row["pos"]) - 1

        # 文件
        wt_file = self.pt_folder / f"{pdb_id}_wt.pt"
        mut_file = self.pt_folder / f"{pdb_id}_{mut_info}.pt"

        wt_feat = torch.load(wt_file)
        mut_feat = torch.load(mut_file)

        # reverse 时 WT/Mut 对调、序列对调、标签取负
        if reverse:
            wt_feat, mut_feat = mut_feat, wt_feat
            label = -label
            wt_seq = str(row["mut_seq"]).strip()
            mut_seq = str(row["wt_seq"]).strip()
        else:
            wt_seq = str(row["wt_seq"]).strip()
            mut_seq = str(row["mut_seq"]).strip()

        return {
            "wt": wt_feat,
            "mut": mut_feat,
            "label": torch.tensor(label, dtype=torch.float32),
            "ph": torch.tensor(ph, dtype=torch.float32),
            "pdb_id": pdb_id,
            "mut_info": mut_info,
            "wt_seq": wt_seq,
            "mut_seq": mut_seq,
            "pos": pos,
        }

    # --------------------------
    # 返回一条记录
    # --------------------------
    def __getitem__(self, idx):
        if self.mode == "forward":
            row = self.df.iloc[idx]
            return self.load_pair(row, reverse=False)

        elif self.mode == "reverse":
            row = self.df.iloc[idx]
            return self.load_pair(row, reverse=True)

        elif self.mode == "both":
            real_idx = idx // 2         # 每两条对应同一个样本
            reverse_flag = (idx % 2 == 1)
            row = self.df.iloc[real_idx]
            return self.load_pair(row, reverse=reverse_flag)

        else:
            raise ValueError(f"Unknown mode: {self.mode}")

def collate_fn(batch):

    ph = torch.stack([item["ph"] for item in batch])        # [B]
    labels = torch.stack([item["label"] for item in batch]) # [B]

    wt_feats = [item["wt"] for item in batch]  # list of dicts
    mut_feats = [item["mut"] for item in batch]

    #  WT/Mutant embedding/contact
    for i, (wt, mut, pdb_id, mut_info) in enumerate(
        zip(wt_feats, mut_feats, [item["pdb_id"] for item in batch], [item["mut_info"] for item in batch])
    ):
        wt_emb_shape = wt["residue_features"].shape
        mut_emb_shape = mut["residue_features"].shape
        wt_contacts_shape = wt["contacts"].shape
        mut_contacts_shape = mut["contacts"].shape

        if wt_emb_shape != mut_emb_shape or wt_contacts_shape != mut_contacts_shape:
            print(f"[ShapeMismatch] pdb_id={pdb_id}, mut_info={mut_info} "
                  f"wt_emb={wt_emb_shape}, mut_emb={mut_emb_shape}, "
                  f"wt_contacts={wt_contacts_shape}, mut_contacts={mut_contacts_shape}")

    return {
        "ph": ph,
        "label": labels,
        "wt": wt_feats,
        "mut": mut_feats,
        "names": [item["mut_info"] for item in batch],
        "pdb_ids": [item["pdb_id"] for item in batch],
        "wt_seq": [item["wt_seq"] for item in batch],
        "mut_seq": [item["mut_seq"] for item in batch],
        "pos":[item["pos"] for item in batch],
    }






