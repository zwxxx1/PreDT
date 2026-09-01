import numpy as np
import torch
import random
import torch.nn as nn
from torch_geometric.data import Data
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")


def move_to_device(batch, device):
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=True)
    elif isinstance(batch, dict):
        return {k: move_to_device(v, device) for k, v in batch.items()}
    elif isinstance(batch, list):
        return [move_to_device(v, device) for v in batch]
    elif isinstance(batch, Data):
        return batch.to(device)
    else:
        return batch

def build_graph(residue_feature, contacts, threshold=0.1):

    edge_index = (contacts > threshold).nonzero(as_tuple=False).t()  # [2, num_edges]
    edge_weight = contacts[edge_index[0], edge_index[1]]

    graph = Data(
        x=residue_feature,
        edge_index=edge_index,
        edge_weight=edge_weight
    )
    return graph

