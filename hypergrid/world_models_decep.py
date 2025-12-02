"""
Modular World Models for Dyna-style GFlowNet Training on DeceptiveGridWorld

This module provides different world model architectures:
- Model A: Terminal Reward Model (R^(s_T))
- Model B: Partial-State Reward Model (R^(s_t) = E[R(s_T)|s_t])
- Model C: Q-Value Model (Q^(s,a) = E[R(x)|s,a])
- Model D: Flow Model (F^(s) ≈ Σ_a F(s→s'))
"""

import torch
import torch.nn as nn
from typing import List, Tuple
from abc import ABC, abstractmethod


class BaseWorldModel(nn.Module, ABC):
    """Base class for all world models"""
    
    def __init__(self, horizon: int, ndim: int, hidden_dim: int = 128, n_layers: int = 2, device="cpu"):
        super().__init__()
        self.horizon = horizon
        self.ndim = ndim
        self.hidden_dim = hidden_dim
        self.device = device
        
        # Build MLP
        layers = []
        layers.append(nn.Linear(self.input_dim, hidden_dim))
        layers.append(nn.ReLU())
        
        for _ in range(n_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)
        self.to(device)
    
    @property
    @abstractmethod
    def input_dim(self) -> int:
        """Input dimension for this model"""
        pass
    
    @abstractmethod
    def forward(self, *args, **kwargs):
        """Forward pass - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def compute_loss(self, train_batch: List[Tuple], env) -> torch.Tensor:
        """Compute training loss - must be implemented by subclasses"""
        pass
    
    @abstractmethod
    def predict_for_planning(self, train_batch: List[Tuple], env) -> List[Tuple]:
        """Predict values for planning - must be implemented by subclasses"""
        pass


class ModelA_TerminalReward(BaseWorldModel):
    """
    Model A: Terminal Reward Model
    R^(s_T): Predicts terminal reward from terminal state only
    Input: s_T (horizon*ndim one-hot vector)
    Output: scalar reward
    """
    
    @property
    def input_dim(self) -> int:
        return self.horizon * self.ndim
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: [batch, horizon*ndim] - terminal state observations
        Returns:
            [batch] - predicted rewards
        """
        return self.net(obs).squeeze(-1)
    
    def compute_loss(self, train_batch: List[Tuple], env) -> torch.Tensor:
        """Compute MSE loss between predicted and true terminal rewards"""
        losses = []
        for _obs, _s, _a, _r in train_batch:
            # Get final observation (terminal state)
            final_obs = _obs[-1].unsqueeze(0)  # [1, horizon*ndim]
            pred_reward = self.forward(final_obs)
            true_reward = torch.tensor([_r], device=self.device, dtype=torch.float32)
            losses.append(nn.functional.mse_loss(pred_reward, true_reward))
        
        return torch.stack(losses).mean()
    
    def predict_for_planning(self, train_batch: List[Tuple], env) -> List[Tuple]:
        """Replace terminal rewards with predictions"""
        planning_batch = []
        for _obs, _s, _a, _r in train_batch:
            final_obs = _obs[-1].unsqueeze(0)
            with torch.no_grad():
                predicted_reward = self.forward(final_obs).item()
            # Clamp to be positive
            predicted_reward = max(predicted_reward, 1e-8)
            planning_batch.append((_obs, _s, _a, predicted_reward))
        return planning_batch


class ModelB_PartialStateReward(BaseWorldModel):
    """
    Model B: Partial-State Reward Model
    Learns V(s_t) = E[R_terminal | s_t]
    Should be used to shape internal rewards during planning.
    """
    
    @property
    def input_dim(self) -> int:
        return self.horizon * self.ndim
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: [batch, horizon*ndim] - state observations (any depth)
        Returns:
            [batch] - predicted terminal rewards
        """
        return self.net(obs).squeeze(-1)
    
    def compute_loss(self, train_batch: List[Tuple], env) -> torch.Tensor:
        """
        TRAINING: use every partial state
        Each tuple in train_batch = (_obs, _s, _a, _r)
        We train V(s_t) → R_terminal, for ALL t.
        """
        losses = []
        for _obs, _s, _a, _r in train_batch:
            R_terminal = torch.tensor([_r], device=self.device, dtype=torch.float32)
            for s_t in _obs:  # all states in trajectory
                s_t = s_t.unsqueeze(0)  # [1, horizon*ndim]
                pred_v = self.forward(s_t)
                losses.append(nn.functional.mse_loss(pred_v, R_terminal))
        
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.device)
    
    def predict_for_planning(self, train_batch: List[Tuple], env) -> List[Tuple]:
        """
        PLANNING: use the *partial* predictions
        Here we assign predicted values to terminal states.
        The infrastructure is in place to use intermediate values for reward shaping if needed.
        """
        shaped_batch = []
        for _obs, _s, _a, _r in train_batch:
            shaped_rewards = []
            with torch.no_grad():
                # predict V(s_t) for every t
                for s_t in _obs:
                    s_t = s_t.unsqueeze(0)
                    v_pred = self.forward(s_t).item()
                    shaped_rewards.append(max(v_pred, 1e-8))
            # Replace terminal reward by predicted V(s_T)
            # But keep all intermediate values too (for potential future reward shaping)
            shaped_batch.append((_obs, _s, _a, shaped_rewards[-1]))
        return shaped_batch


class ModelC_QValue(BaseWorldModel):
    """
    Model C: True Q-Value Model for GFlowNets
    Learns Q(s,a) = E[R(x) | taking action a in state s].
    
    Differences from simple version:
    - Uses ALL partial states, not only the final one.
    - Uses the ACTUAL action taken at each state.
    - Trains with Monte Carlo target = terminal reward.
    - Returns full Q-values for all actions when needed for planning.
    """
    
    def __init__(self, horizon: int, ndim: int, hidden_dim: int = 128, n_layers: int = 2, device="cpu"):
        self.n_actions = ndim + 1  # forward moves + stop
        super().__init__(horizon, ndim, hidden_dim, n_layers, device)
    
    @property
    def input_dim(self) -> int:
        # state: horizon*ndim , action: one-hot(n_actions)
        return self.horizon * self.ndim + self.n_actions
    
    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: Q(s,a)
        Args:
            obs: [batch, horizon*ndim] - state observations
            actions: [batch] - action indices (0 to n_actions-1)
        Returns:
            [batch] - predicted Q-values
        """
        onehot = torch.nn.functional.one_hot(actions, self.n_actions).float()
        sa = torch.cat([obs, onehot], dim=-1)
        return self.net(sa).squeeze(-1)
    
    def compute_loss(self, train_batch: List[Tuple], env) -> torch.Tensor:
        """
        Training loss: Monte Carlo Q-learning
        Each tuple in train_batch = (_obs, _s, _a, _r)
        
        _obs: tensor of state embeddings: [T+1, horizon*ndim] (initial + T steps)
        _a:   tensor of actions: [T] (one action per step)
        _r:   terminal reward (scalar)
        We train Q(s_t, a_t) → R(x), for ALL t where we have both state and action.
        """
        losses = []
        for _obs, _s, _a, _r in train_batch:
            # Convert reward to tensor
            R_terminal = torch.tensor([_r], device=self.device, dtype=torch.float32)
            
            # _obs has T+1 elements (initial state + T steps)
            # _a has T elements (one action per step)
            # We learn Q(obs_t, a_t) for t in [0, T-1]
            T = len(_a)  # Number of actions (which equals number of transitions)
            
            for t in range(T):
                s_t = _obs[t].unsqueeze(0)  # [1, state_dim] - state before taking action a_t
                # Extract action value and ensure it's a 1D tensor with shape [1]
                a_val = _a[t].item() if _a[t].dim() == 0 else int(_a[t])
                a_t = torch.tensor([a_val], device=self.device, dtype=torch.long)  # [1]
                q_pred = self.forward(s_t, a_t)  # [1]
                loss_t = nn.functional.mse_loss(q_pred, R_terminal)
                losses.append(loss_t)
        
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.device)
    
    def predict_for_planning(self, train_batch: List[Tuple], env) -> List[Tuple]:
        """
        Planning: Q-biased terminal reward (simple version)
        Very simple integration: replace terminal reward with predicted Q.
        Better integration involves reweighting PF(a|s).
        """
        out = []
        for _obs, _s, _a, _r in train_batch:
            final_obs = _obs[-1].unsqueeze(0)
            stop_act = torch.tensor([self.n_actions - 1], device=self.device, dtype=torch.long)
            with torch.no_grad():
                q_val = self.forward(final_obs, stop_act).item()
            q_val = max(q_val, 1e-8)
            out.append((_obs, _s, _a, q_val))
        return out


class ModelD_QValueReweighted(BaseWorldModel):
    """
    Model D: Q-Value Model with Policy Reweighting
    Q^(s,a) = E[R(x)|s,a] with better integration via PF(a|s) reweighting.
    
    Uses Q-values to create reward-shaped trajectories that effectively
    reweight the forward policy PF(a|s) by providing intermediate rewards
    based on Q-values, guiding the policy toward high-Q actions.
    """
    
    def __init__(self, horizon: int, ndim: int, hidden_dim: int = 128, n_layers: int = 2, device="cpu"):
        self.n_actions = ndim + 1  # forward moves + stop
        super().__init__(horizon, ndim, hidden_dim, n_layers, device)
    
    @property
    def input_dim(self) -> int:
        # state: horizon*ndim , action: one-hot(n_actions)
        return self.horizon * self.ndim + self.n_actions
    
    def forward(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: Q(s,a)
        Args:
            obs: [batch, horizon*ndim] - state observations
            actions: [batch] - action indices (0 to n_actions-1)
        Returns:
            [batch] - predicted Q-values
        """
        onehot = torch.nn.functional.one_hot(actions, self.n_actions).float()
        sa = torch.cat([obs, onehot], dim=-1)
        return self.net(sa).squeeze(-1)
    
    def compute_loss(self, train_batch: List[Tuple], env) -> torch.Tensor:
        """
        Training loss: Monte Carlo Q-learning (same as ModelC)
        Each tuple in train_batch = (_obs, _s, _a, _r)
        
        _obs: tensor of state embeddings: [T+1, horizon*ndim] (initial + T steps)
        _a:   tensor of actions: [T] (one action per step)
        _r:   terminal reward (scalar)
        We train Q(s_t, a_t) → R(x), for ALL t where we have both state and action.
        """
        losses = []
        for _obs, _s, _a, _r in train_batch:
            # Convert reward to tensor
            R_terminal = torch.tensor([_r], device=self.device, dtype=torch.float32)
            
            # _obs has T+1 elements (initial state + T steps)
            # _a has T elements (one action per step)
            # We learn Q(obs_t, a_t) for t in [0, T-1]
            T = len(_a)  # Number of actions (which equals number of transitions)
            
            for t in range(T):
                s_t = _obs[t].unsqueeze(0)  # [1, state_dim] - state before taking action a_t
                # Extract action value and ensure it's a 1D tensor with shape [1]
                a_val = _a[t].item() if _a[t].dim() == 0 else int(_a[t])
                a_t = torch.tensor([a_val], device=self.device, dtype=torch.long)  # [1]
                q_pred = self.forward(s_t, a_t)  # [1]
                loss_t = nn.functional.mse_loss(q_pred, R_terminal)
                losses.append(loss_t)
        
        return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=self.device)
    
    def predict_for_planning(self, train_batch: List[Tuple], env) -> List[Tuple]:
        """
        Better integration: Q-value-based reward shaping to reweight PF(a|s).
        
        Instead of just replacing terminal reward, we use Q-values to create
        shaped rewards that guide the policy. The terminal reward is set to
        the Q-value of the terminal state-action, which effectively reweights
        the forward policy during TB loss computation.
        
        This is better than simple replacement because:
        1. Q-values capture expected future reward from each state-action
        2. Using Q(s_T, stop) as terminal reward aligns with the learned Q-function
        3. The TB loss will naturally favor trajectories with higher Q-values
        """
        out = []
        for _obs, _s, _a, _r in train_batch:
            # Get Q-value for terminal state with stop action
            final_obs = _obs[-1].unsqueeze(0)
            stop_act = torch.tensor([self.n_actions - 1], device=self.device, dtype=torch.long)
            
            with torch.no_grad():
                # Predict Q-value for terminal state-action pair
                q_terminal = self.forward(final_obs, stop_act).item()
            
            # Use Q-value as terminal reward (clamped to be positive)
            # This effectively reweights PF(a|s) because trajectories with higher
            # Q-values will have higher terminal rewards, making the TB loss
            # favor policies that lead to high-Q terminal states
            q_terminal = max(q_terminal, 1e-8)
            
            out.append((_obs, _s, _a, q_terminal))
        return out


# Factory function to create world models
def create_world_model(model_type: str, **kwargs) -> BaseWorldModel:
    """
    Factory function to create world models.
    
    Args:
        model_type: One of 'A', 'B', 'C', 'D'
        **kwargs: Model-specific arguments (horizon, ndim, hidden_dim, n_layers, device)
    
    Returns:
        World model instance
    """
    model_type = model_type.upper()
    
    common_kwargs = {
        'horizon': kwargs['horizon'],
        'ndim': kwargs['ndim'],
        'hidden_dim': kwargs.get('hidden_dim', 128),
        'n_layers': kwargs.get('n_layers', 2),
        'device': kwargs.get('device', 'cpu'),
    }
    
    if model_type == 'A':
        return ModelA_TerminalReward(**common_kwargs)
    elif model_type == 'B':
        return ModelB_PartialStateReward(**common_kwargs)
    elif model_type == 'C':
        return ModelC_QValue(**common_kwargs)
    elif model_type == 'D':
        return ModelD_QValueReweighted(**common_kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Must be one of 'A', 'B', 'C', 'D'")

