"""
Modular World Models for Dyna-style GFlowNet Training on Discovery Tasks

This module provides different world model architectures:
- Model A: Terminal Reward Model (R^(τ_T)) - Predicts terminal reward from complete trajectory
- Model B: Partial-State Reward Model (V^(τ_t) = E[R(τ_T)|τ_t]) - Predicts expected reward from partial trajectory
- Model C: Q-Value Model (Q^(s_t, a_t) = E[R(τ)|s_t, a_t]) - Predicts expected reward from state-action pair

Uses the same GNN architecture as the main GFlowNet for better performance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from abc import ABC, abstractmethod

from . import network
from . import utils
from .data import Experience


class BaseWorldModel(nn.Module, ABC):
    """Base class for all discovery world models"""
    
    def __init__(self, args, actor, embedding_dim=None, hidden_dim=None, device="cpu"):
        super().__init__()
        self.args = args
        self.actor = actor
        self.device = device
        
        # Use same architecture dimensions as main model
        if embedding_dim is None:
            embedding_dim = args.ssr_embed_dim if args.sa_or_ssr == 'ssr' else args.sa_hid_dim
        if hidden_dim is None:
            hidden_dim = args.ssr_encoder_hid_dim if args.sa_or_ssr == 'ssr' else args.sa_hid_dim
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Shared encoder using same architecture as actor
        if args.sa_or_ssr == 'ssr':
            # Use SSR encoder architecture
            self.encoder = actor.net_encoder_ssr()
        else:
            # Use SA forward network architecture
            self.encoder_net = actor.net_forward_sa()
            # Wrap to handle state featurization
            self.encoder = network.StateFeaturizeWrap(
                self.encoder_net, 
                actor.featurize
            )
        
        self.to(device)
    
    def get_state_embeddings(self, states: List):
        """Get state embeddings from encoder"""
        if self.args.sa_or_ssr == 'ssr':
            # SSR encoder returns embeddings directly
            return self.encoder(states)  # (batch_size, embedding_dim)
        else:
            # SA encoder returns action scores, we need to extract state representation
            # For now, use global pooling or mean of action scores
            action_scores = self.encoder(states)  # List of tensors
            # Take mean as state representation (could be improved)
            if isinstance(action_scores, list):
                embeddings = torch.stack([scores.mean() if scores.numel() > 0 else torch.zeros(1, device=self.device) 
                                        for scores in action_scores])
            else:
                embeddings = action_scores.mean(dim=-1) if action_scores.ndim > 1 else action_scores
            return embeddings
    
    @abstractmethod
    def forward(self, batch: List[Experience], *args, **kwargs):
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def compute_loss(self, batch: List[Experience], rewards: torch.Tensor):
        """Compute training loss - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def predict_for_planning(self, batch: List[Experience]):
        """Predict values for planning - must be implemented by subclasses"""
        pass


class ModelA_TerminalReward(BaseWorldModel):
    """
    Model A: Terminal Reward Model
    R^(τ_T): Predicts terminal reward from complete trajectory only
    Input: Complete trajectory τ = [s_0, s_1, ..., s_T]
    Output: scalar reward
    """
    
    def __init__(self, args, actor, embedding_dim=None, hidden_dim=None, device="cpu"):
        super().__init__(args, actor, embedding_dim, hidden_dim, device)
        
        # LSTM to process the sequence of state embeddings
        self.lstm = nn.LSTM(self.embedding_dim, self.hidden_dim, batch_first=True)
        
        # MLP to predict the reward from the LSTM output
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        self.to(device)
    
    def forward(self, batch: List[Experience]):
        """
        Args:
            batch: List of Experience objects with trajectories
        Returns:
            (batch_size,) - predicted rewards
        """
        batch_size = len(batch)
        max_len = max(len(exp.traj) for exp in batch)
        
        # Get embeddings for all states in all trajectories
        all_states = []
        traj_lengths = []
        for exp in batch:
            traj_states = exp.traj
            traj_lengths.append(len(traj_states))
            all_states.extend(traj_states)
        
        # Encode all states
        state_embs = self.get_state_embeddings(all_states)  # (total_states, embedding_dim)
        
        # Reshape into batch sequences
        emb_seq = []
        idx = 0
        for length in traj_lengths:
            seq = state_embs[idx:idx+length]
            # Pad to max_len
            if length < max_len:
                padding = torch.zeros(max_len - length, self.embedding_dim, device=self.device)
                seq = torch.cat([seq, padding], dim=0)
            emb_seq.append(seq)
            idx += length
        
        emb_seq = torch.stack(emb_seq)  # (batch_size, max_len, embedding_dim)
        
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        # Use the final hidden state to predict reward
        # Get last valid hidden state for each trajectory
        final_hiddens = []
        for i, length in enumerate(traj_lengths):
            final_hiddens.append(h_n[-1, i, :])
        final_hiddens = torch.stack(final_hiddens)  # (batch_size, hidden_dim)
        
        pred_reward = self.mlp(final_hiddens).squeeze(-1)  # (batch_size,)
        return pred_reward
    
    def compute_loss(self, batch: List[Experience], rewards: torch.Tensor):
        """Compute MSE loss between predicted and true terminal rewards"""
        rewards = rewards.float() if rewards.dtype != torch.float32 else rewards
        pred_rewards = self.forward(batch)
        return F.mse_loss(pred_rewards, rewards.detach())
    
    def predict_for_planning(self, batch: List[Experience]):
        """Replace terminal rewards with predictions"""
        with torch.no_grad():
            pred_rewards = self.forward(batch)
            # Clamp to be positive (rewards are positive)
            pred_rewards = torch.clamp(pred_rewards, min=1e-8)
        return pred_rewards


class ModelB_PartialStateReward(BaseWorldModel):
    """
    Model B: Partial-State Reward Model
    V^(τ_t) = E[R(τ_T)|τ_t]: Predicts expected terminal reward from partial trajectory
    Can be used for reward shaping during planning
    """
    
    def __init__(self, args, actor, embedding_dim=None, hidden_dim=None, device="cpu"):
        super().__init__(args, actor, embedding_dim, hidden_dim, device)
        
        # LSTM to process sequences
        self.lstm = nn.LSTM(self.embedding_dim, self.hidden_dim, batch_first=True)
        
        # MLP to predict reward from any hidden state
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        self.to(device)
    
    def forward(self, batch: List[Experience], return_all=True):
        """
        Args:
            batch: List of Experience objects with trajectories
            return_all: If True, return predictions for all partial states
        Returns:
            If return_all=False: (batch_size,) - predicted rewards from final state
            If return_all=True: (batch_size, max_len) - predicted rewards for all partial states
        """
        batch_size = len(batch)
        max_len = max(len(exp.traj) for exp in batch)
        
        # Get embeddings for all states
        all_states = []
        traj_lengths = []
        for exp in batch:
            traj_states = exp.traj
            traj_lengths.append(len(traj_states))
            all_states.extend(traj_states)
        
        state_embs = self.get_state_embeddings(all_states)
        
        # Reshape into batch sequences
        emb_seq = []
        idx = 0
        for length in traj_lengths:
            seq = state_embs[idx:idx+length]
            if length < max_len:
                padding = torch.zeros(max_len - length, self.embedding_dim, device=self.device)
                seq = torch.cat([seq, padding], dim=0)
            emb_seq.append(seq)
            idx += length
        
        emb_seq = torch.stack(emb_seq)  # (batch_size, max_len, embedding_dim)
        
        # Pass through LSTM
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)  # lstm_out: (batch_size, max_len, hidden_dim)
        
        if return_all:
            # Predict reward from each hidden state (all partial trajectories)
            pred_rewards = self.mlp(lstm_out).squeeze(-1)  # (batch_size, max_len)
            return pred_rewards
        else:
            # Only final prediction
            final_hiddens = []
            for i, length in enumerate(traj_lengths):
                final_hiddens.append(h_n[-1, i, :])
            final_hiddens = torch.stack(final_hiddens)
            pred_reward = self.mlp(final_hiddens).squeeze(-1)  # (batch_size,)
            return pred_reward
    
    def compute_loss(self, batch: List[Experience], rewards: torch.Tensor):
        """
        Training: Use every partial state in trajectory
        Learn V(τ_t) → R(τ_T) for ALL t
        """
        batch_size = len(batch)
        max_len = max(len(exp.traj) for exp in batch)
        
        rewards = rewards.float() if rewards.dtype != torch.float32 else rewards
        
        # Get predictions for all partial states at once
        pred_all = self.forward(batch, return_all=True)  # (batch_size, max_len)
        
        # Expand true rewards to match: (batch_size, max_len)
        traj_lengths = [len(exp.traj) for exp in batch]
        true_rewards_expanded = []
        for i, length in enumerate(traj_lengths):
            true_r = rewards[i].unsqueeze(0).expand(length)
            if length < max_len:
                padding = torch.zeros(max_len - length, device=self.device)
                true_r = torch.cat([true_r, padding], dim=0)
            true_rewards_expanded.append(true_r)
        true_rewards_expanded = torch.stack(true_rewards_expanded)  # (batch_size, max_len)
        
        # Compute MSE loss for all positions at once
        losses = F.mse_loss(pred_all, true_rewards_expanded, reduction='none')  # (batch_size, max_len)
        
        # Mask out padding positions
        mask = torch.zeros(batch_size, max_len, device=self.device, dtype=torch.bool)
        for i, length in enumerate(traj_lengths):
            mask[i, :length] = True
        
        losses = losses[mask]
        
        # Average over all positions and all trajectories
        return losses.mean()
    
    def predict_for_planning(self, batch: List[Experience]):
        """
        Predict terminal rewards for planning
        Returns single reward per trajectory (batch_size,) - uses final state prediction
        """
        with torch.no_grad():
            pred_rewards = self.forward(batch, return_all=False)
            pred_rewards = torch.clamp(pred_rewards, min=1e-8)
        return pred_rewards


class ModelC_QValue(BaseWorldModel):
    """
    Model C: Q-Value Model
    Q^(s_t, a_t) = E[R(τ)|s_t, a_t]: Predicts expected reward from state-action pair
    Input: Current state (partial trajectory) + action (next state)
    Output: Expected terminal reward
    """
    
    def __init__(self, args, actor, embedding_dim=None, hidden_dim=None, device="cpu"):
        super().__init__(args, actor, embedding_dim, hidden_dim, device)
        
        # LSTM for state encoding
        self.lstm = nn.LSTM(self.embedding_dim, self.hidden_dim, batch_first=True)
        
        # Action embedding: use same encoder for next state
        # (actions are represented as next states in GFlowNet)
        
        # MLP to predict Q-value from (state_embedding, action_embedding)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_dim + self.embedding_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 1)
        )
        self.to(device)
    
    def forward(self, batch: List[Experience], actions: List = None):
        """
        Args:
            batch: List of Experience objects with trajectories
            actions: List of next states (actions) for each trajectory
                    If None, uses the next state in the trajectory
        Returns:
            (batch_size,) - predicted Q-values
        """
        batch_size = len(batch)
        
        # Get state embeddings (current states)
        states = [exp.traj[-1] for exp in batch]  # Terminal states for Q-value
        state_embs = self.get_state_embeddings(states)  # (batch_size, embedding_dim)
        
        # Encode state sequences through LSTM
        max_len = max(len(exp.traj) for exp in batch)
        all_states = []
        traj_lengths = []
        for exp in batch:
            traj_states = exp.traj
            traj_lengths.append(len(traj_states))
            all_states.extend(traj_states)
        
        state_seq_embs = self.get_state_embeddings(all_states)
        
        # Reshape into sequences
        emb_seq = []
        idx = 0
        for length in traj_lengths:
            seq = state_seq_embs[idx:idx+length]
            if length < max_len:
                padding = torch.zeros(max_len - length, self.embedding_dim, device=self.device)
                seq = torch.cat([seq, padding], dim=0)
            emb_seq.append(seq)
            idx += length
        
        emb_seq = torch.stack(emb_seq)  # (batch_size, max_len, embedding_dim)
        lstm_out, (h_n, c_n) = self.lstm(emb_seq)
        
        # Get final state embedding from LSTM
        final_state_embs = []
        for i, length in enumerate(traj_lengths):
            final_state_embs.append(h_n[-1, i, :])
        final_state_embs = torch.stack(final_state_embs)  # (batch_size, hidden_dim)
        
        # Get action embeddings (next states)
        if actions is None:
            # Use terminal state as "action" (completion action)
            action_states = states
        else:
            action_states = actions
        
        action_embs = self.get_state_embeddings(action_states)  # (batch_size, embedding_dim)
        
        # Concatenate state and action embeddings
        sa_emb = torch.cat([final_state_embs, action_embs], dim=-1)  # (batch_size, hidden_dim + embedding_dim)
        
        # Predict Q-value
        q_value = self.mlp(sa_emb).squeeze(-1)  # (batch_size,)
        return q_value
    
    def compute_loss(self, batch: List[Experience], rewards: torch.Tensor):
        """
        Training: Learn Q(s_t, a_t) → R(τ_T) for all state-action pairs in trajectory
        """
        batch_size = len(batch)
        rewards = rewards.float() if rewards.dtype != torch.float32 else rewards
        
        # For each trajectory, extract all state-action pairs
        all_states = []
        all_actions = []
        all_rewards = []
        
        for i, exp in enumerate(batch):
            traj = exp.traj
            if len(traj) < 2:
                continue
            
            # States are [s_0, s_1, ..., s_{T-1}]
            # Actions are [s_1, s_2, ..., s_T]
            for j in range(len(traj) - 1):
                all_states.append(traj[j])
                all_actions.append(traj[j + 1])
                all_rewards.append(rewards[i])
        
        if len(all_states) == 0:
            return torch.tensor(0.0, device=self.device, dtype=torch.float32)
        
        # Get embeddings
        state_embs = self.get_state_embeddings(all_states)  # (n_pairs, embedding_dim)
        action_embs = self.get_state_embeddings(all_actions)  # (n_pairs, embedding_dim)
        
        # For state encoding, we need to encode partial trajectories
        # Simplified: use direct state embedding + LSTM encoding
        # Use a simple MLP for state encoding instead of full LSTM for efficiency
        state_encoded = state_embs  # Simplified: use direct embedding
        
        # Concatenate state and action embeddings
        sa_emb = torch.cat([state_encoded, action_embs], dim=-1)  # (n_pairs, embedding_dim * 2)
        
        # Predict Q-values
        q_preds = self.mlp(sa_emb).squeeze(-1)  # (n_pairs,)
        
        # Expand true rewards
        true_rewards = torch.stack(all_rewards)  # (n_pairs,)
        
        # Compute MSE loss
        losses = F.mse_loss(q_preds, true_rewards, reduction='none')
        
        # Average over all state-action pairs
        return losses.mean()
    
    def predict_for_planning(self, batch: List[Experience]):
        """
        Planning: Predict Q-values for terminal states
        """
        with torch.no_grad():
            q_values = self.forward(batch)
            q_values = torch.clamp(q_values, min=1e-8)
        return q_values


# Factory function
def create_world_model(model_type: str, args, actor, embedding_dim=None, hidden_dim=None, device="cpu"):
    """
    Factory function to create world models.
    
    Args:
        model_type: One of 'A', 'B', 'C'
        args: Arguments object
        actor: Actor object for accessing encoder architecture
        embedding_dim: Dimension of state embeddings (optional)
        hidden_dim: Dimension of LSTM hidden state (optional)
        device: Device to run on
    
    Returns:
        World model instance
    """
    model_type = model_type.upper()
    
    if model_type == 'A':
        return ModelA_TerminalReward(args, actor, embedding_dim, hidden_dim, device)
    elif model_type == 'B':
        return ModelB_PartialStateReward(args, actor, embedding_dim, hidden_dim, device)
    elif model_type == 'C':
        return ModelC_QValue(args, actor, embedding_dim, hidden_dim, device)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be one of 'A', 'B', 'C'")

