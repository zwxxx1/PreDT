from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool
from utils import *


class ProteinGCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.num_layers = num_layers
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.convs.append(GCNConv(hidden_dim, out_dim))
        self.norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers - 1)
        ])
        self.relu = nn.ReLU()

    def forward(self, data, return_nodes=False):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_weight = getattr(data, "edge_weight", None)

        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight=edge_weight)
            x = self.norms[i](x)
            x = self.relu(x)

        x = self.convs[-1](x, edge_index, edge_weight=edge_weight)

        if return_nodes:
            return x  # [num_nodes, out_dim]
        g = global_mean_pool(x, batch)
        return g  # [num_graphs, out_dim]
class LocalQKV(nn.Module):
    def __init__(self, dim, num_heads=8, mode="fuse_first"):
        super().__init__()
        self.cross1 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.cross2 = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mode = mode  # "fuse_first" 或 "diff_first"
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, wt_seq, wt_struct, mut_seq, mut_struct):
        if self.mode == "fuse_first":
            # 先融合，再取差值
            mut_fused = self._fuse(mut_seq, mut_struct)  # [B, D]
            wt_fused  = self._fuse(wt_seq, wt_struct)    # [B, D]
            return mut_fused - wt_fused                  # [B, D]

        elif self.mode == "diff_first":
            # 先取差值，再融合
            seq_diff = mut_seq - wt_seq          # [B, D]
            struct_diff = mut_struct - wt_struct # [B, D]
            return self._fuse(seq_diff, struct_diff)     # [B, D]

        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

    def _fuse(self, seq_vec, struct_vec):
        # [B, D] → [B, 1, D]
        seq = seq_vec.unsqueeze(1)
        stru = struct_vec.unsqueeze(1)

        # seq attends to struct
        seq_upd, _ = self.cross1(query=seq, key=stru, value=stru)
        seq = self.norm1(seq + self.dropout(seq_upd))

        # struct attends to seq
        stru_upd, _ = self.cross2(query=stru, key=seq, value=seq)
        stru = self.norm2(stru + self.dropout(stru_upd))


        fused = torch.cat([seq.squeeze(1), stru.squeeze(1)], dim=-1)  # [B, 2D]
        return fused

class GaussianRBFEncoder(nn.Module):
    """
    Physically-inspired pH encoder:
        pH  →  Gaussian RBF bank  →  MLP  →  ph_dim
    """
    def __init__(self, ph_dim=16, n_kernels=16, ph_min=0.0, ph_max=14.0):
        super().__init__()
        self.n_kernels = n_kernels

        # ---- learnable centers μ_i ----
        mu_init = torch.linspace(ph_min, ph_max, n_kernels)
        self.mu = nn.Parameter(mu_init)   # [n_kernels]

        # ---- learnable bandwidth σ_i ----
        self.log_sigma = nn.Parameter(torch.zeros(n_kernels))

        # ---- simple MLP mapping RBF → ph_dim ----
        self.mlp = nn.Sequential(
            nn.Linear(n_kernels, 128),
            nn.SiLU(),
            nn.Linear(128, ph_dim)
        )

    def forward(self, ph):
        """
        ph: [B] or [B,1]
        output: [B, ph_dim]
        """
        if ph.dim() == 1:
            ph = ph.unsqueeze(-1)  # [B,1]

        # ---- Gaussian RBF ----
        diff = ph - self.mu  # broadcasting: [B,1] - [n_kernels] → [B, n_kernels]
        sigma = torch.exp(self.log_sigma) + 1e-6

        rbf = torch.exp(- (diff ** 2) / (2 * sigma**2))  # [B, n_kernels]

        # ---- RBF → ph_dim ----
        out = self.mlp(rbf)

        return out

class GraphEdgeNet(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=256, node_out_dim=1280, num_layers=2, mode="fuse_first"):
        super().__init__()
        self.gnn =ProteinGCN(in_dim, hidden_dim, node_out_dim, num_layers)
        self.qkv = LocalQKV(dim=node_out_dim, num_heads=8, mode=mode)
        self.fc = nn.Sequential(
            nn.Linear(node_out_dim+16, 512), # 暂时不加
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

        self.global_proj = nn.Linear(2560, node_out_dim)

        # ✅ FiLM 调制参数层
        self.W_gamma = nn.Linear(node_out_dim, node_out_dim)
        self.W_beta = nn.Linear(node_out_dim, node_out_dim)

        self.ph_encoder = GaussianRBFEncoder()

        # # ✅加transformer层
        # encoder_layer = MLPEncoderLayer(
        #     d_model=node_out_dim,
        #     expand_ratio=4,  # 推荐：×4
        #     dropout=0.1
        # )
        #
        # self.seq_transformer = MLPEncoder(encoder_layer, num_layers=2)

    def film_modulation(self, local_feat, global_feat):
        """
        local_feat: [B, 2560]
        global_feat: [B, 1280]
        将局部投影到全局维度后进行 FiLM 调制
        """
        # 将局部 2560 投影到 1280，与全局维度一致
        local_proj = self.global_proj(local_feat)  # [B, 1280]

        # 计算 FiLM 参数
        gamma = torch.sigmoid(self.W_gamma(global_feat))  # [B, 1280]
        beta = self.W_beta(global_feat)  # [B, 1280]

        # 调制
        return gamma * local_proj + beta


    def forward(self, batch, threshold=0.1):#阈值
        # 1️⃣ 构建图
        wt_graphs = [build_graph(wt["residue_features"], wt["contacts"], threshold)
                     for wt in batch["wt"]]
        mut_graphs = [build_graph(mut["residue_features"], mut["contacts"], threshold)
                      for mut in batch["mut"]]
        wt_batch = Batch.from_data_list(wt_graphs)
        mut_batch = Batch.from_data_list(mut_graphs)

        # 返回图的突变节点表示
        wt_node_repr = self.gnn(wt_batch, return_nodes=True)
        mut_node_repr = self.gnn(mut_batch, return_nodes=True)

        wt_repr = self.gnn(wt_batch)
        mut_repr = self.gnn(mut_batch)
        global_d = mut_repr - wt_repr  # [batch_size, graph_dim]

        # 3️⃣ 突变位点节点表示
        wt_node_at_mut = torch.stack([
            wt_node_repr[(wt_batch.batch == i).nonzero(as_tuple=True)[0][pos]]
            for i, pos in enumerate(batch["pos"])
        ])  # [B, D]
        mut_node_at_mut = torch.stack([
            mut_node_repr[(mut_batch.batch == i).nonzero(as_tuple=True)[0][pos]]
            for i, pos in enumerate(batch["pos"])
        ])  # [B, D]

        # 4️⃣ ESM2 序列 embedding (突变前/后)
        wt_seq_at_mut = torch.stack([wt["residue_features"][pos] for wt, pos in zip(batch["wt"], batch["pos"])])
        mut_seq_at_mut = torch.stack([mut["residue_features"][pos] for mut, pos in zip(batch["mut"], batch["pos"])])

        # # 加transformer之后
        # wt_seq_at_mut = self.seq_transformer(wt_seq_at_mut.unsqueeze(1)).squeeze(1)  # [B, 1280]
        # mut_seq_at_mut = self.seq_transformer(mut_seq_at_mut.unsqueeze(1)).squeeze(1)  # [B, 1280]

        # 5️⃣ QKV交互 (根据 mode 自动选择流程)
        local_d = self.qkv(wt_seq_at_mut, wt_node_at_mut, mut_seq_at_mut, mut_node_at_mut)  # [B, D]


        d = self.film_modulation(local_d, global_d)

        if "ph" in batch:
            ph = batch["ph"]
            ph_emb = self.ph_encoder(ph)  # [B, ph_dim]
            d = torch.cat([d, ph_emb], dim=-1)  # [B, 1280 + ph_dim]
        # 6️⃣ 回归预测
        preds = self.fc(d).squeeze(-1)

        return preds
