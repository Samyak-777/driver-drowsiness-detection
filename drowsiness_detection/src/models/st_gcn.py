# src/models/st_gcn.py
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool

def build_facial_graph_edges(n_landmarks: int = 468) -> torch.Tensor:
    """
    Build adjacency edges for the facial landmark graph.
    Spatial edges: connect anatomically adjacent landmarks (based on MediaPipe topology).
    Temporal edges: connect each node to the same node in adjacent frames.
    """
    # Simplified: use MediaPipe's face mesh connectivity
    # In practice: load from mediapipe.solutions.face_mesh.FACEMESH_CONTOURS
    # For now, returning a dummy edge index for initialization
    edges = [[0, 1], [1, 2], [2, 0]] 
    return torch.tensor(edges, dtype=torch.long).T  # Shape: (2, num_edges)

class FacialLandmarkGNN(nn.Module):
    """
    ST-GCN on facial landmark graph.
    Node features: (x, y, z) coordinates of each landmark per frame.
    Graph structure: spatial (mesh topology) + temporal (same-node across frames).

    Novel contribution: models face as a dynamic geometric graph rather than an image.
    Captures structural deformations (eyelid drooping, jaw relaxation) as graph signals.
    """

    def __init__(self, in_channels: int = 3, hidden: int = 64, num_classes: int = 3, T: int = 15):
        super().__init__()
        self.gcn1 = GCNConv(in_channels, hidden)
        self.gcn2 = GCNConv(hidden, hidden * 2)
        self.gcn3 = GCNConv(hidden * 2, hidden * 4)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden * 2)
        self.bn3   = nn.BatchNorm1d(hidden * 4)
        self.gru   = nn.GRU(hidden * 4, 128, batch_first=True)
        self.head  = nn.Linear(128, num_classes)
        self.T     = T

    def encode_single_graph(self, x: torch.Tensor, edge_index: torch.Tensor,
                             batch: torch.Tensor) -> torch.Tensor:
        """Encode a single time step's facial landmark graph."""
        h = self.bn1(self.gcn1(x, edge_index).relu())
        h = self.bn2(self.gcn2(h, edge_index).relu())
        h = self.bn3(self.gcn3(h, edge_index).relu())
        return global_mean_pool(h, batch)  # (num_graphs, hidden*4)

    def forward(self, data_list) -> torch.Tensor:
        """
        data_list: list of T PyTorch Geometric Data objects per batch.
        Each Data: x=(468,3), edge_index=mesh_edges, batch=batch_vector
        """
        temporal_features = []
        for t in range(self.T):
            graph_t = data_list[t]
            feat_t  = self.encode_single_graph(graph_t.x, graph_t.edge_index, graph_t.batch)
            temporal_features.append(feat_t)

        # Stack: (batch, T, hidden*4)
        sequence = torch.stack(temporal_features, dim=1)
        gru_out, _ = self.gru(sequence)
        return self.head(gru_out[:, -1, :])
