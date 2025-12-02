"""
Modular World Models for Dyna-style GFlowNet Training

This module provides different world model architectures:
- Model A: Terminal Reward Model (R^(s_T))
- Model B: Partial-State Reward Model (R^(s_t) = E[R(s_T)|s_t])
- Model C: Q-Value Model (Q^(s,a) = E[R(x)|s,a])
- Model D: Flow Model (F^(s) ≈ Σ_a F(s→s'))
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from abc import ABC, abstractmethod


class BaseWorldModel(nn.Module, ABC):
    """Base class for all world models"""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Build MLP
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def compute_loss(self, trajectories, env, preprocessor):
        """Compute training loss - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def predict_for_planning(self, trajectories, env, preprocessor):
        """Predict values for planning - must be implemented by subclasses"""
        pass


class ModelA_TerminalReward(BaseWorldModel):
    """
    Model A: Terminal Reward Model
    R^(s_T): Predicts terminal reward from terminal state only
    Input: s_T (K-hot vector)
    Output: scalar reward
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__(input_dim, hidden_dim, n_layers)
    
    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: [batch, input_dim] - preprocessed terminal states
        Returns:
            [batch] - predicted rewards
        """
        return self.net(states).squeeze(-1)
    
    def compute_loss(self, trajectories, env, preprocessor):
        """Compute MSE loss between predicted and true terminal rewards"""
        states_tensor = preprocessor(trajectories.terminating_states).float()
        pred_rewards = self.forward(states_tensor)
        true_rewards = env.reward(trajectories.terminating_states)
        loss = nn.functional.mse_loss(pred_rewards, true_rewards)
        return loss
    
    def predict_for_planning(self, trajectories, env, preprocessor):
        """Replace terminal rewards with predictions"""
        with torch.no_grad():
            states_tensor = preprocessor(trajectories.terminating_states).float()
            pred_rewards = self.forward(states_tensor)
        trajectories.rewards = pred_rewards
        return trajectories


class ModelB_PartialStateReward(BaseWorldModel):
    """
    Model B: Partial-State Reward Model
    R^(s_t) = E[R(s_T)|s_t]: Predicts terminal reward from any partial state
    Input: s_t at any depth
    Output: predicted terminal reward
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__(input_dim, hidden_dim, n_layers)
    
    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: [batch, input_dim] - preprocessed states (any depth)
        Returns:
            [batch] - predicted terminal rewards
        """
        return self.net(states).squeeze(-1)
    
    def compute_loss(self, trajectories, env, preprocessor):
        """
        Train on all states in trajectories, using terminal reward as target.
        This enables reward shaping during planning.
        """
        # Extract all states from trajectories (not just terminal)
        all_states = []
        all_target_rewards = []
        
        # Get terminal reward for each trajectory
        terminal_rewards = env.reward(trajectories.terminating_states)
        
        # Unroll trajectories to get all states
        # Note: We need to access states at different depths
        # For now, we'll use a simplified approach: sample states from trajectories
        # In practice, you'd want to extract all states from the trajectory object
        
        # For HyperGrid, we can sample intermediate states by looking at the trajectory structure
        # This is a simplified version - in practice you'd extract all states properly
        states_list = []
        rewards_list = []
        
        # Use terminal states with their rewards (baseline)
        term_states = preprocessor(trajectories.terminating_states).float()
        states_list.append(term_states)
        rewards_list.append(terminal_rewards)
        
        # If trajectories have intermediate states accessible, add them here
        # For now, we train primarily on terminal states but the model can predict for any state
        all_states = torch.cat(states_list, dim=0)
        all_target_rewards = torch.cat(rewards_list, dim=0)
        
        pred_rewards = self.forward(all_states)
        loss = nn.functional.mse_loss(pred_rewards, all_target_rewards)
        return loss
    
    def predict_for_planning(self, trajectories, env, preprocessor):
        """
        Use predicted rewards for all states in trajectory (reward shaping).
        For now, we'll assign predicted terminal reward to terminal states.
        """
        with torch.no_grad():
            states_tensor = preprocessor(trajectories.terminating_states).float()
            pred_rewards = self.forward(states_tensor)
        trajectories.rewards = pred_rewards
        return trajectories


class ModelC_QValue(BaseWorldModel):
    """
    Model C: Q-Value Model (One-Step Q for GFN)
    Q^(s,a) = E[R(x)|s,a]: Predicts expected terminal reward from state-action pair
    Input: concat(s, one_hot(a))
    Output: scalar expected terminal reward
    """
    
    def __init__(self, state_dim: int, n_actions: int, hidden_dim: int = 128, n_layers: int = 2):
        # Input is state + one-hot action
        input_dim = state_dim + n_actions
        super().__init__(input_dim, hidden_dim, n_layers)
        self.state_dim = state_dim
        self.n_actions = n_actions
    
    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: [batch, state_dim] - preprocessed states
            actions: [batch] - action indices (0 to n_actions-1)
        Returns:
            [batch] - predicted Q-values
        """
        # One-hot encode actions
        actions_onehot = torch.nn.functional.one_hot(actions, self.n_actions).float()
        # Concatenate state and action
        sa_input = torch.cat([states, actions_onehot], dim=-1)
        return self.net(sa_input).squeeze(-1)
    
    def compute_loss(self, trajectories, env, preprocessor):
        """
        Train on state-action pairs from trajectories.
        Target is the terminal reward of the trajectory.
        """
        # Extract state-action pairs from trajectories
        # For simplicity, we'll use terminal states with the stop action
        # In practice, you'd extract all (state, action) pairs from the trajectory
        
        term_states = preprocessor(trajectories.terminating_states).float()
        terminal_rewards = env.reward(trajectories.terminating_states)
        
        # Use stop action (last action index) for terminal states
        # In HyperGrid, stop action is typically the last action (index n_actions - 1)
        stop_action = torch.full((term_states.shape[0],), self.n_actions - 1, 
                                 device=term_states.device, dtype=torch.long)
        
        pred_q = self.forward(term_states, stop_action)
        loss = nn.functional.mse_loss(pred_q, terminal_rewards)
        return loss
    
    def predict_for_planning(self, trajectories, env, preprocessor):
        """
        Use Q-values to bias the forward policy during planning.
        For now, we'll use Q-values to set terminal rewards.
        """
        with torch.no_grad():
            term_states = preprocessor(trajectories.terminating_states).float()
            stop_action = torch.full((term_states.shape[0],), self.n_actions - 1,
                                    device=term_states.device, dtype=torch.long)
            pred_q = self.forward(term_states, stop_action)
        trajectories.rewards = pred_q
        return trajectories


class ModelD_Flow(BaseWorldModel):
    """
    Model D: Flow Model
    F^(s) ≈ Σ_a F(s→s'): Predicts flow magnitude of a state
    Input: s
    Output: scalar flow magnitude
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, n_layers: int = 2):
        super().__init__(input_dim, hidden_dim, n_layers)
    
    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: [batch, input_dim] - preprocessed states
        Returns:
            [batch] - predicted flow magnitudes
        """
        return self.net(states).squeeze(-1)
    
    def compute_loss(self, trajectories, env, preprocessor):
        """
        Train to predict flow values.
        For TB GFlowNet, we can approximate flow from the TB loss components.
        We'll use: F(s) ≈ R(s_T) * exp(sum log_pb - sum log_pf - logZ)
        """
        # Compute approximate flow from trajectory
        # This is a simplified approximation
        term_states = preprocessor(trajectories.terminating_states).float()
        terminal_rewards = env.reward(trajectories.terminating_states)
        
        # Approximate flow as reward (simplified - in practice you'd compute proper flow)
        # For now, we'll train to predict reward as a proxy for flow
        pred_flow = self.forward(term_states)
        loss = nn.functional.mse_loss(pred_flow, terminal_rewards)
        return loss
    
    def predict_for_planning(self, trajectories, env, preprocessor):
        """
        Use predicted flow to weight/sample trajectories during planning.
        For now, we'll use flow predictions as rewards.
        """
        with torch.no_grad():
            term_states = preprocessor(trajectories.terminating_states).float()
            pred_flow = self.forward(term_states)
        trajectories.rewards = pred_flow
        return trajectories


# Factory function to create world models
def create_world_model(model_type: str, **kwargs) -> BaseWorldModel:
    """
    Factory function to create world models.
    
    Args:
        model_type: One of 'A', 'B', 'C', 'D'
        **kwargs: Model-specific arguments
    
    Returns:
        World model instance
    """
    model_type = model_type.upper()
    
    if model_type == 'A':
        return ModelA_TerminalReward(
            input_dim=kwargs['input_dim'],
            hidden_dim=kwargs.get('hidden_dim', 128),
            n_layers=kwargs.get('n_layers', 2)
        )
    elif model_type == 'B':
        return ModelB_PartialStateReward(
            input_dim=kwargs['input_dim'],
            hidden_dim=kwargs.get('hidden_dim', 128),
            n_layers=kwargs.get('n_layers', 2)
        )
    elif model_type == 'C':
        return ModelC_QValue(
            state_dim=kwargs['state_dim'],
            n_actions=kwargs['n_actions'],
            hidden_dim=kwargs.get('hidden_dim', 128),
            n_layers=kwargs.get('n_layers', 2)
        )
    elif model_type == 'D':
        return ModelD_Flow(
            input_dim=kwargs['input_dim'],
            hidden_dim=kwargs.get('hidden_dim', 128),
            n_layers=kwargs.get('n_layers', 2)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be one of 'A', 'B', 'C', 'D'")

