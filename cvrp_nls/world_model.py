import torch
import torch.nn as nn
import torch.nn.functional as F
from net import EmbNetDyna

class WorldModel(nn.Module):
    def __init__(self, embedding_dim=32, hidden_dim=32):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Use EmbNetDyna to get node embeddings
        self.emb_net = EmbNetDyna(depth=12, feats=1, units=embedding_dim)
        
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
        
        # Look up embeddings for the sequence
        # We need to handle the batching of pyg graphs if batch_size > 1
        # But typically in these scripts, pyg.x is a concatenated list of nodes from all graphs in batch.
        # And sols contains indices into this concatenated list?
        # Let's check how `train.py` handles it.
        # In `train.py`, `train_instance` iterates over `data`.
        # `data` comes from `generate_traindata`.
        # `gen_pyg_data` creates a Data object for ONE instance.
        # `train_instance` takes `data` which is a generator?
        # No, `train_epoch` calls `generate_traindata(batch_size, ...)` which yields `(pyg_data, ...)` tuples.
        # `train_instance` takes `data` which is ONE batch (list of tuples).
        # Wait, `train_instance` loop: `for pyg_data, demands, distances, positions in data:`
        # So `train_instance` processes one instance at a time (or one batch of instances if `data` yields batches).
        # `generate_traindata` yields `gen_pyg_data(...)` which is one instance.
        # So `pyg_data` corresponds to a single graph (one instance).
        # `sols` corresponds to multiple ants (solutions) for that SINGLE instance.
        # So `x` is (NumNodes, EmbDim).
        # `sols` indices are in [0, NumNodes-1].
        
        # Gather embeddings
        # sols is (Batch, Length). x is (NumNodes, EmbDim).
        # We want (Batch, Length, EmbDim).
        
        emb_seq = x[sols] # (Batch, Length, EmbDim)
        
        # Pass through LSTM
        # output: (Batch, Length, HiddenDim)
        # h_n: (1, Batch, HiddenDim)
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        # Use the final hidden state to predict reward
        # h_n[-1] is shape (Batch, HiddenDim)
        pred_reward = self.mlp(h_n[-1]).squeeze(-1) # (Batch,)
        
        return pred_reward
