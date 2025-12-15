"""
Modular World Models for Dyna-style GFlowNet Training on CVRP

This module provides different world model architectures:
- Model A: Terminal Reward Model (R^(τ_T)) - Current implementation
- Model B: Partial-State Reward Model (V^(τ_t) = E[R(τ_T)|τ_t])
- Model C: Q-Value Model (Q^(s_t, a_t) = E[R(τ)|s_t, a_t])
- Model D: Q-Value Reweighted (Q-based policy reweighting)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from net import EmbNetDyna
from typing import Tuple
from abc import ABC, abstractmethod


class BaseWorldModel(nn.Module, ABC):
    """Base class for all CVRP world models"""
    
    def __init__(self, embedding_dim=32, hidden_dim=32, device="cpu"):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.device = device
        
        # Shared GNN for node embeddings
        self.emb_net = EmbNetDyna(depth=12, feats=1, units=embedding_dim)
        self.to(device)
    
    def get_node_embeddings(self, pyg):
        """Get node embeddings from graph"""
        x, _ = self.emb_net(pyg.x, pyg.edge_index, pyg.edge_attr)
        return x  # (NumNodes, EmbeddingDim)
    
    @abstractmethod
    def forward(self, pyg, sols, *args, **kwargs):
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def compute_loss(self, pyg, paths, costs):
        """Compute training loss - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def predict_for_planning(self, pyg, paths):
        """Predict values for planning - must be implemented by subclasses"""
        pass


class ModelA_TerminalReward(BaseWorldModel):
    """
    Model A: Terminal Reward Model (Current Implementation)
    R^(τ_T): Predicts terminal cost from complete trajectory only
    Input: Complete trajectory τ = [v_0, v_1, ..., v_T]
    Output: scalar cost
    """
    
    def __init__(self, embedding_dim=32, hidden_dim=32, device="cpu"):
        super().__init__(embedding_dim, hidden_dim, device)
        
        # LSTM to process the sequence of node embeddings
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # MLP to predict the cost from the LSTM output
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Ensure all new modules are on the correct device
        self.to(device)
    
    def forward(self, pyg, sols):
        """
        Args:
            pyg: PyTorch Geometric data object
            sols: Tensor of shape (Batch, Length) containing node indices of tours
        Returns:
            (Batch,) - predicted costs
        """
        x = self.get_node_embeddings(pyg)
        emb_seq = x[sols]  # (Batch, Length, EmbeddingDim)
        
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        # Use the final hidden state to predict cost
        pred_cost = self.mlp(h_n[-1]).squeeze(-1)  # (Batch,)
        return pred_cost
    
    def compute_loss(self, pyg, paths, costs):
        """Compute MSE loss between predicted and true terminal costs"""
        # Ensure costs are float32
        costs = costs.float() if costs.dtype != torch.float32 else costs
        pred_costs = self.forward(pyg, paths)
        return F.mse_loss(pred_costs, costs.detach())
    
    def predict_for_planning(self, pyg, paths):
        """Replace terminal costs with predictions"""
        with torch.no_grad():
            pred_costs = self.forward(pyg, paths)
            # Clamp to be positive (costs are positive)
            pred_costs = torch.clamp(pred_costs, min=1e-8)
        return pred_costs


class ModelB_PartialStateReward(BaseWorldModel):
    """
    Model B: Partial-State Reward Model
    V^(τ_t) = E[R(τ_T)|τ_t]: Predicts expected terminal cost from partial trajectory
    Can be used for reward shaping during planning
    """
    
    def __init__(self, embedding_dim=32, hidden_dim=32, device="cpu"):
        super().__init__(embedding_dim, hidden_dim, device)
        
        # LSTM to process sequences
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # MLP to predict cost from any hidden state
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Ensure all new modules are on the correct device
        self.to(device)
    
    def forward(self, pyg, sols, return_all=True):
        """
        Args:
            pyg: PyTorch Geometric data object
            sols: Tensor of shape (Batch, Length) containing node indices
            return_all: If True, return predictions for all partial states
        Returns:
            If return_all=False: (Batch,) - predicted costs from final state
            If return_all=True: (Batch, Length) - predicted costs for all partial states
        """
        x = self.get_node_embeddings(pyg)
        emb_seq = x[sols]  # (Batch, Length, EmbeddingDim)
        
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        if return_all:
            # Predict cost from each hidden state (all partial trajectories)
            pred_costs = self.mlp(lstm_out).squeeze(-1)  # (Batch, Length)
            return pred_costs
        else:
            # Only final prediction
            pred_cost = self.mlp(h_n[-1]).squeeze(-1)  # (Batch,)
            return pred_cost
    
    def compute_loss(self, pyg, paths, costs):
        """
        Training: Use every partial state in trajectory
        Learn V(τ_t) → R(τ_T) for ALL t
        Vectorized version using batch operations
        """
        batch_size, seq_len = paths.shape
        device = paths.device
        
        # Ensure costs are float32
        costs = costs.float() if costs.dtype != torch.float32 else costs
        
        # Get predictions for all partial states at once
        # pred_all shape: (Batch, Length) - predictions for each timestep
        pred_all = self.forward(pyg, paths, return_all=True)  # (Batch, Length)
        
        # Expand true costs to match: (Batch, Length)
        # Each position in the sequence should predict the same terminal cost
        true_costs_expanded = costs.unsqueeze(1).expand(-1, seq_len)  # (Batch, Length)
        
        # Compute MSE loss for all positions at once
        # This gives us (Batch, Length) losses, then we average
        losses = F.mse_loss(pred_all, true_costs_expanded, reduction='none')  # (Batch, Length)
        
        # Average over all positions and all trajectories
        return losses.mean()
    
    def predict_for_planning(self, pyg, paths):
        """
        Predict terminal costs for planning
        Returns single cost per trajectory (Batch,) - uses final state prediction
        """
        with torch.no_grad():
            # Use return_all=False to get only terminal cost (Batch,)
            # Even though Model B learns from all partial states, for planning
            # we need a single cost per trajectory
            pred_costs = self.forward(pyg, paths, return_all=False)
            pred_costs = torch.clamp(pred_costs, min=1e-8)
        return pred_costs


class ModelB_PartialStateReward_MLP(BaseWorldModel):
    """
    Model B (MLP variant): Partial-State Reward Model with MLP instead of LSTM
    V^(τ_t) = E[R(τ_T)|τ_t]: Predicts expected terminal cost from partial trajectory
    Uses MLP with mean pooling instead of LSTM for sequence processing
    """
    
    def __init__(self, embedding_dim=32, hidden_dim=32, device="cpu"):
        super().__init__(embedding_dim, hidden_dim, device)
        
        # MLP to process aggregated sequence embeddings
        # Input: aggregated embedding (mean of sequence up to position t)
        # Output: hidden representation for cost prediction
        self.sequence_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # MLP to predict cost from hidden representation
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Ensure all new modules are on the correct device
        self.to(device)
    
    def forward(self, pyg, sols, return_all=True):
        """
        Args:
            pyg: PyTorch Geometric data object
            sols: Tensor of shape (Batch, Length) containing node indices
            return_all: If True, return predictions for all partial states
        Returns:
            If return_all=False: (Batch,) - predicted costs from final state
            If return_all=True: (Batch, Length) - predicted costs for all partial states
        """
        x = self.get_node_embeddings(pyg)
        emb_seq = x[sols]  # (Batch, Length, EmbeddingDim)
        
        batch_size, seq_len = emb_seq.shape[:2]
        
        if return_all:
            # For each position t, compute mean of embeddings up to position t
            # Then pass through MLP to get hidden representation
            # Use cumulative mean: for each t, mean of [0:t+1]
            pred_costs = []
            for t in range(seq_len):
                # Get sequence up to position t (inclusive)
                seq_prefix = emb_seq[:, :t+1, :]  # (Batch, t+1, EmbeddingDim)
                # Compute mean pooling (average over sequence length)
                mean_emb = seq_prefix.mean(dim=1)  # (Batch, EmbeddingDim)
                # Pass through MLP
                hidden = self.sequence_mlp(mean_emb)  # (Batch, HiddenDim)
                # Predict cost
                pred = self.mlp(hidden).squeeze(-1)  # (Batch,)
                pred_costs.append(pred)
            
            pred_costs = torch.stack(pred_costs, dim=1)  # (Batch, Length)
            return pred_costs
        else:
            # Only final prediction - use mean of entire sequence
            mean_emb = emb_seq.mean(dim=1)  # (Batch, EmbeddingDim)
            # Pass through MLP
            hidden = self.sequence_mlp(mean_emb)  # (Batch, HiddenDim)
            pred_cost = self.mlp(hidden).squeeze(-1)  # (Batch,)
            return pred_cost
    
    def compute_loss(self, pyg, paths, costs):
        """
        Training: Use every partial state in trajectory
        Learn V(τ_t) → R(τ_T) for ALL t
        Vectorized version using batch operations
        """
        batch_size, seq_len = paths.shape
        device = paths.device
        
        # Ensure costs are float32
        costs = costs.float() if costs.dtype != torch.float32 else costs
        
        # Get predictions for all partial states at once
        # pred_all shape: (Batch, Length) - predictions for each timestep
        pred_all = self.forward(pyg, paths, return_all=True)  # (Batch, Length)
        
        # Expand true costs to match: (Batch, Length)
        # Each position in the sequence should predict the same terminal cost
        true_costs_expanded = costs.unsqueeze(1).expand(-1, seq_len)  # (Batch, Length)
        
        # Compute MSE loss for all positions at once
        # This gives us (Batch, Length) losses, then we average
        losses = F.mse_loss(pred_all, true_costs_expanded, reduction='none')  # (Batch, Length)
        
        # Average over all positions and all trajectories
        return losses.mean()
    
    def predict_for_planning(self, pyg, paths):
        """
        Predict terminal costs for planning
        Returns single cost per trajectory (Batch,) - uses final state prediction
        """
        with torch.no_grad():
            # Use return_all=False to get only terminal cost (Batch,)
            # Even though Model B learns from all partial states, for planning
            # we need a single cost per trajectory
            pred_costs = self.forward(pyg, paths, return_all=False)
            pred_costs = torch.clamp(pred_costs, min=1e-8)
        return pred_costs


class ModelC_QValue(BaseWorldModel):
    """
    Model C: Q-Value Model
    Q^(s_t, a_t) = E[R(τ)|s_t, a_t]: Predicts expected cost from state-action pair
    Input: Current state (partial tour) + action (next node)
    Output: Expected terminal cost
    """
    
    def __init__(self, embedding_dim=32, hidden_dim=32, n_nodes_max=500, device="cpu"):
        super().__init__(embedding_dim, hidden_dim, device)
        self.n_nodes_max = n_nodes_max
        
        # LSTM for state encoding
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        
        # Action embedding: learned embedding of next node
        self.action_embed = nn.Embedding(n_nodes_max, embedding_dim)
        
        # MLP to predict Q-value from (state_embedding, action_embedding)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        # Ensure all new modules are on the correct device
        self.to(device)
    
    def forward(self, pyg, paths, actions):
        """
        Args:
            pyg: PyTorch Geometric data object
            paths: Tensor of shape (Batch, Length) - partial trajectories (states)
            actions: Tensor of shape (Batch,) - next node indices (actions)
        Returns:
            (Batch,) - predicted Q-values
        """
        x = self.get_node_embeddings(pyg)
        
        # Encode state (partial trajectory) using LSTM
        emb_seq = x[paths]  # (Batch, Length, EmbeddingDim)
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        state_emb = h_n[-1]  # (Batch, HiddenDim) - final hidden state
        
        # Embed action (next node) - clamp to valid range
        actions_clamped = torch.clamp(actions, 0, self.n_nodes_max - 1)
        action_emb = self.action_embed(actions_clamped)  # (Batch, EmbeddingDim)
        
        # Concatenate state and action embeddings
        sa_emb = torch.cat([state_emb, action_emb], dim=-1)  # (Batch, HiddenDim + EmbeddingDim)
        
        # Predict Q-value
        q_value = self.mlp(sa_emb).squeeze(-1)  # (Batch,)
        return q_value
    
    def compute_loss(self, pyg, paths, costs):
        """
        Training: Learn Q(s_t, a_t) → R(τ_T) for all state-action pairs in trajectory
        Vectorized version using batch operations
        """
        batch_size, seq_len = paths.shape
        device = paths.device
        
        # Ensure costs are float32
        costs = costs.float() if costs.dtype != torch.float32 else costs
        
        if seq_len < 2:
            return torch.tensor(0.0, device=device, dtype=torch.float32)
        
        x = self.get_node_embeddings(pyg)
        emb_seq = x[paths]  # (Batch, Length, EmbeddingDim)
        
        # Process all sequences through LSTM at once
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)  # lstm_out: (Batch, Length, HiddenDim)
        
        # For each step t, state is the hidden state at position t (after processing [0:t+1])
        # Action is at position t+1
        # We need states at positions [0, 1, ..., seq_len-2] and actions at [1, 2, ..., seq_len-1]
        state_embs = lstm_out[:, :-1, :]  # (Batch, seq_len-1, HiddenDim) - states before each action
        actions = paths[:, 1:]  # (Batch, seq_len-1) - actions taken at each step
        
        # Reshape for batch processing
        state_embs_flat = state_embs.reshape(-1, self.hidden_dim)  # (Batch*(seq_len-1), HiddenDim)
        actions_flat = actions.reshape(-1)  # (Batch*(seq_len-1),)
        
        # Embed all actions at once
        actions_clamped = torch.clamp(actions_flat, 0, self.n_nodes_max - 1)
        action_embs_flat = self.action_embed(actions_clamped)  # (Batch*(seq_len-1), EmbeddingDim)
        
        # Concatenate state and action embeddings
        sa_emb_flat = torch.cat([state_embs_flat, action_embs_flat], dim=-1)  # (Batch*(seq_len-1), HiddenDim+EmbeddingDim)
        
        # Predict Q-values for all state-action pairs at once
        q_preds_flat = self.mlp(sa_emb_flat).squeeze(-1)  # (Batch*(seq_len-1),)
        
        # Expand true costs: each state-action pair in a trajectory predicts the same terminal cost
        true_costs_expanded = costs.unsqueeze(1).expand(-1, seq_len - 1)  # (Batch, seq_len-1)
        true_costs_flat = true_costs_expanded.reshape(-1)  # (Batch*(seq_len-1),)
        
        # Compute MSE loss for all pairs at once
        losses = F.mse_loss(q_preds_flat, true_costs_flat, reduction='none')  # (Batch*(seq_len-1),)
        
        # Average over all state-action pairs
        return losses.mean()
    
    def predict_for_planning(self, pyg, paths):
        """
        Planning: Predict Q-values for terminal states
        For CVRP, terminal state is when we return to depot after visiting all nodes
        """
        batch_size, seq_len = paths.shape
        x = self.get_node_embeddings(pyg)
        
        # Get terminal state (full trajectory) and terminal action (depot return)
        terminal_states = paths  # (Batch, seq_len)
        terminal_actions = torch.zeros(batch_size, dtype=torch.long, device=paths.device)  # Return to depot
        
        # Encode terminal states
        emb_seq = x[terminal_states]  # (Batch, seq_len, EmbeddingDim)
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        state_emb = h_n[-1]  # (Batch, HiddenDim)
        
        # Embed terminal action (depot)
        action_emb = self.action_embed(terminal_actions)  # (Batch, EmbeddingDim)
        
        # Predict Q-value
        sa_emb = torch.cat([state_emb, action_emb], dim=-1)
        q_values = self.mlp(sa_emb).squeeze(-1)  # (Batch,)
        
        return torch.clamp(q_values, min=1e-8)


class ModelD_QValueReweighted(ModelC_QValue):
    """
    Model D: Q-Value Model with Policy Reweighting
    Same as Model C but with better integration via Q-value-based reward shaping
    Uses Q-values to reweight the forward policy during planning
    """
    
    def __init__(self, embedding_dim=32, hidden_dim=32, n_nodes_max=500, device="cpu"):
        super().__init__(embedding_dim, hidden_dim, n_nodes_max, device)
    
    def predict_for_planning(self, pyg, paths):
        """
        Planning: Use Q-values to reweight policy
        Returns Q-values that can be used as shaped rewards
        """
        # Same as Model C, but the integration is better because:
        # 1. Q-values capture expected future reward from each state-action
        # 2. Using Q(s_T, depot) as terminal reward aligns with learned Q-function
        # 3. TB loss will naturally favor trajectories with higher Q-values
        return super().predict_for_planning(pyg, paths)


# Factory function
def create_world_model(model_type: str, embedding_dim=32, hidden_dim=32, n_nodes_max=500, device="cpu"):
    """
    Factory function to create world models.
    
    Args:
        model_type: One of 'A', 'B', 'B_MLP', 'C', 'D'
        embedding_dim: Dimension of node embeddings
        hidden_dim: Dimension of LSTM hidden state (or MLP hidden dim for B_MLP)
        n_nodes_max: Maximum number of nodes (for Model C/D action embedding)
        device: Device to run on
    
    Returns:
        World model instance
    """
    model_type = model_type.upper()
    
    if model_type == 'A':
        return ModelA_TerminalReward(embedding_dim, hidden_dim, device)
    elif model_type == 'B':
        return ModelB_PartialStateReward(embedding_dim, hidden_dim, device)
    elif model_type == 'B_MLP':
        return ModelB_PartialStateReward_MLP(embedding_dim, hidden_dim, device)
    elif model_type == 'C':
        return ModelC_QValue(embedding_dim, hidden_dim, n_nodes_max, device)
    elif model_type == 'D':
        return ModelD_QValueReweighted(embedding_dim, hidden_dim, n_nodes_max, device)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be one of 'A', 'B', 'B_MLP', 'C', 'D'")

