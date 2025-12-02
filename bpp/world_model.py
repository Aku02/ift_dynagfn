import torch
from torch import nn
from net import EmbNet

class WorldModel(nn.Module):
    def __init__(self, embedding_dim=32, hidden_dim=32, output_dim=1):
        super().__init__()
        self.emb_net = EmbNet(units=embedding_dim)
        
        # Sequence processing
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_dim, batch_first=True)
        
        # Reward prediction
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, pyg_data, sols):
        """
        Args:
            pyg_data: PyG data object for the problem instance.
            sols: Tensor of shape (n_ants, max_seq_len) containing node indices.
        Returns:
            predicted_rewards: Tensor of shape (n_ants,)
        """
        # 1. Get node embeddings
        # x, edge_index, edge_attr = pyg_data.x, pyg_data.edge_index, pyg_data.edge_attr
        # emb = self.emb_net(x, edge_index, edge_attr) # (n_nodes, embedding_dim)
        
        # Re-use the forward of EmbNet but we need to call it with the right args
        # The Net class in net.py does:
        # x, edge_index, edge_attr = pyg.x, pyg.edge_index, pyg.edge_attr
        # emb = self.emb_net(x, edge_index, edge_attr)
        
        x, edge_index, edge_attr = pyg_data.x, pyg_data.edge_index, pyg_data.edge_attr
        node_embeddings, _ = self.emb_net(x, edge_index, edge_attr) # (n_nodes, embedding_dim)
        
        gathered_embeddings = node_embeddings[sols] 
        
        lstm_out, (h_n, c_n) = self.lstm(gathered_embeddings)
        
        final_state = h_n[-1] # (B, hidden_dim)
        
        predicted_rewards = self.predictor(final_state).squeeze(-1) # (B,)
        
        return predicted_rewards
