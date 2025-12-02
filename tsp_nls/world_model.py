import torch
import torch.nn as nn
import torch.nn.functional as F
from net import EmbNetDyna


class WorldModel(nn.Module):
    def __init__(self, embedding_dim=32, hidden_dim=32, start_node=None):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Use EmbNetDyna to get node embeddings
        # TSP uses feats=2 if start_node is None, else 1
        self.emb_net = EmbNetDyna(depth=12, feats=2 if start_node is None else 1, units=embedding_dim)
        
        # LSTM to process the sequence of node embeddings
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # MLP to predict the reward (cost) from the LSTM output
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, pyg, sols):
        """
        pyg: PyTorch Geometric data object
        sols: Tensor of shape (Batch, Length) containing node indices of tours
        """
        # Get node embeddings from the graph
        # EmbNetDyna returns (x, w). We only need x (node embeddings).
        x, _ = self.emb_net(pyg.x, pyg.edge_index, pyg.edge_attr)
        
        # x shape: (NumNodes, EmbeddingDim)
        # sols shape: (Batch, Length)
        
        # Gather embeddings for the sequence
        # sols is (Batch, Length). x is (NumNodes, EmbDim).
        # We want (Batch, Length, EmbDim).
        
        emb_seq = x[sols]  # (Batch, Length, EmbeddingDim)
        
        # Pass through LSTM
        # output: (Batch, Length, HiddenDim)
        # h_n: (1, Batch, HiddenDim)
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        # Use the final hidden state to predict reward
        # h_n[-1] is shape (Batch, HiddenDim)
        pred_reward = self.mlp(h_n[-1]).squeeze(-1)  # (Batch,)
        
        return pred_reward

