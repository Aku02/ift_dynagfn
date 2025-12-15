"""
Q-Value Guided Local Search for Model C Integration

Uses Q-values from Model C to guide action selection and trajectory comparison.
Implements pure Q-greedy action selection with temperature and sum-of-Q trajectory evaluation.
"""

from typing import List, Tuple, cast
import torch
from torch import nn
import numpy as np

from grid.models import BaseAgent
import sys
import os

_current_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_current_dir, "..", ".."))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from hypergrid.world_models_decep import ModelC_QValue


def back_and_forth_qguided(
    agent: BaseAgent,
    train_batch: List[Tuple],
    world_model: ModelC_QValue,
    ls_back_ratio=0.5,
    iterations=8,
    q_temp=1.0,
    reward_weight=0.5,
    q_consistency_weight=0.5,
) -> Tuple[List[Tuple], List[Tuple]]:
    """
    Q-value guided back & forth local search
    
    Args:
        agent: BaseAgent for environment access
        train_batch: List of (traj_obs, traj_s, traj_a, reward) tuples
        world_model: ModelC_QValue for Q-value predictions
        ls_back_ratio: Ratio of steps to go back
        iterations: Number of local search iterations
        q_temp: Temperature for Q-value softmax (pure Q-greedy)
        reward_weight: Weight for terminal reward in trajectory comparison
        q_consistency_weight: Weight for Q-value consistency in trajectory comparison
    
    Returns:
        Updated train_batch and visited states
    """
    device = world_model.device
    n_actions = world_model.n_actions
    
    # Batch compute Q-values for all trajectories (vectorized)
    def compute_traj_metrics_batch(traj_batch):
        """Compute Q-sums and Q-consistencies for a batch of trajectories"""
        if len(traj_batch) == 0:
            return torch.tensor([], device=device), torch.tensor([], device=device)
        
        # Collect all state-action pairs and terminal states
        all_states = []
        all_actions = []
        terminal_obs_list = []
        terminal_rewards = []
        traj_lengths = []
        
        for traj_obs, traj_s, traj_a, reward in traj_batch:
            if len(traj_a) > 0 and len(traj_obs) > len(traj_a):
                # Non-terminal states and actions
                # Ensure traj_obs[:-1] is 2D [T, horizon*ndim] and traj_a is 1D [T]
                states_t = traj_obs[:-1]  # [T, horizon*ndim]
                actions_t = traj_a  # [T]
                
                # Ensure states are 2D and actions are 1D
                if states_t.dim() == 1:
                    states_t = states_t.unsqueeze(0)  # [1, horizon*ndim]
                if actions_t.dim() == 0:
                    actions_t = actions_t.unsqueeze(0)  # [1]
                elif actions_t.dim() > 1:
                    actions_t = actions_t.flatten()  # [T]
                
                all_states.append(states_t)  # [T, horizon*ndim]
                all_actions.append(actions_t)  # [T]
                traj_lengths.append(len(actions_t))
            else:
                traj_lengths.append(0)
            
            # Terminal state
            if len(traj_obs) > 0:
                terminal_obs = traj_obs[-1]  # [horizon*ndim]
                # Ensure it's 1D
                if terminal_obs.dim() > 1:
                    terminal_obs = terminal_obs.flatten()
                elif terminal_obs.dim() == 0:
                    terminal_obs = terminal_obs.unsqueeze(0)
                terminal_obs_list.append(terminal_obs)
                terminal_rewards.append(reward)
            else:
                terminal_obs_list.append(torch.zeros(world_model.horizon * world_model.ndim, device=device))
                terminal_rewards.append(0.0)
        
        # Batch compute Q-values for all state-action pairs
        q_sums = []
        if len(all_states) > 0:
            # Stack all states and actions (flatten across trajectories)
            # Ensure all states are 2D [T_i, horizon*ndim] before concatenating
            flat_states_list = []
            flat_actions_list = []
            for states, actions in zip(all_states, all_actions):
                # Ensure states is 2D
                if states.dim() == 1:
                    states = states.unsqueeze(0)
                # Ensure actions is 1D
                if actions.dim() == 0:
                    actions = actions.unsqueeze(0)
                elif actions.dim() > 1:
                    actions = actions.flatten()
                flat_states_list.append(states)
                flat_actions_list.append(actions)
            
            flat_states = torch.cat(flat_states_list, dim=0)  # [total_states, horizon*ndim]
            flat_actions = torch.cat(flat_actions_list, dim=0)  # [total_states]
            
            # Ensure flat_states is 2D and flat_actions is 1D
            if flat_states.dim() != 2:
                if flat_states.dim() == 1:
                    flat_states = flat_states.unsqueeze(0)
                else:
                    flat_states = flat_states.view(-1, world_model.horizon * world_model.ndim)
            if flat_actions.dim() != 1:
                flat_actions = flat_actions.flatten()
            
            with torch.no_grad():
                flat_q_vals = world_model.forward(flat_states, flat_actions)  # [total_states]
            
            # Sum Q-values per trajectory
            idx = 0
            for length in traj_lengths:
                if length > 0:
                    q_sums.append(flat_q_vals[idx:idx+length].sum())
                    idx += length
                else:
                    q_sums.append(torch.tensor(0.0, device=device))
        else:
            q_sums = [torch.tensor(0.0, device=device) for _ in traj_batch]
        
        # Batch compute terminal Q-values
        if len(terminal_obs_list) > 0:
            # Ensure all terminal obs are 1D [horizon*ndim]
            terminal_obs_clean = []
            for obs in terminal_obs_list:
                if obs.dim() > 1:
                    obs = obs.flatten()
                elif obs.dim() == 0:
                    obs = obs.unsqueeze(0)
                terminal_obs_clean.append(obs)
            
            terminal_obs_batch = torch.stack(terminal_obs_clean)  # [batch_size, horizon*ndim]
            stop_actions = torch.full((len(terminal_obs_list),), n_actions - 1, device=device, dtype=torch.long)
            
            with torch.no_grad():
                q_terminal_batch = world_model.forward(terminal_obs_batch, stop_actions)  # [batch_size]
            
            terminal_rewards_t = torch.tensor(terminal_rewards, device=device, dtype=torch.float32)
            q_consistencies = torch.abs(q_terminal_batch - terminal_rewards_t)  # [batch_size]
        else:
            q_consistencies = torch.tensor([], device=device)
        
        q_sums_t = torch.stack(q_sums) if len(q_sums) > 0 else torch.tensor([], device=device)
        return q_sums_t, q_consistencies
    
    def select_action_qguided(obs, device, n_actions, q_temp):
        """Select action using pure Q-greedy (softmax over Q-values)"""
        obs_batch = obs.unsqueeze(0)  # [1, horizon*ndim]
        
        # Compute Q-values for all actions
        with torch.no_grad():
            all_actions = torch.arange(n_actions, device=device, dtype=torch.long)  # [n_actions]
            # Expand obs to match all actions
            obs_expanded = obs_batch.expand(n_actions, -1)  # [n_actions, horizon*ndim]
            q_values = world_model.forward(obs_expanded, all_actions)  # [n_actions]
            
            # Pure Q-greedy: softmax over Q-values with temperature
            q_probs = torch.softmax(q_values / q_temp, dim=0)  # [n_actions]
            action = q_probs.multinomial(1).item()
        
        return action
    
    # Main local search loop
    for iteration in range(iterations):
        new_train_batch = []
        
        # Process all trajectories (can be batched further if needed)
        for i, (traj_obs, traj_s, traj_a, reward) in enumerate(train_batch):
            n_back_steps = int(traj_s.shape[0] * ls_back_ratio)
            if n_back_steps == 0:
                new_train_batch.append((traj_obs, traj_s, traj_a, reward))
                continue
            
            # Go back n_back_steps
            back_arrs = agent.envs[i].generate_backward(traj_s[-1].cpu().numpy())
            source_to_mid = [torch.from_numpy(arr[:-n_back_steps]) for arr in back_arrs]
            
            if len(source_to_mid[0]) == 0:
                # If we go back to the start, just resample from beginning
                obs_last = agent.to_ft(agent.envs[i].obs(agent.envs[i].state))
                s_last = agent.to_lt(agent.envs[i].state.copy())
            else:
                obs_last = agent.to_ft(source_to_mid[0][-1].numpy())
                s_last = agent.to_lt(source_to_mid[1][-1].numpy())
            
            # Forward resampling with Q-guided action selection
            mid_to_target_a, mid_to_target_obs, mid_to_target_s = [], [], []
            done = False
            
            while not done:
                # Q-guided action selection
                action = select_action_qguided(obs_last, device, n_actions, q_temp)
                
                # Step in environment - convert s_last to numpy if it's a tensor
                if isinstance(s_last, torch.Tensor):
                    s_last_np = s_last.cpu().numpy() if s_last.is_cuda else s_last.numpy()
                else:
                    s_last_np = s_last.copy() if hasattr(s_last, 'copy') else s_last
                
                new_obs, new_r, done, new_s = agent.envs[i].step(action, s_last_np)
                obs_last = agent.to_ft(new_obs).to(device)
                s_last = agent.to_lt(new_s)
                
                mid_to_target_a.append(torch.tensor(action, device=device, dtype=torch.long))
                mid_to_target_obs.append(obs_last)
                mid_to_target_s.append(s_last)
            
            # Construct new trajectory - ensure all tensors are on the same device and have compatible shapes
            # Actions must be 2D [T, 1] for the gather operation in learn_from
            if len(source_to_mid[0]) > 0:
                # Convert source_to_mid tensors to the correct device
                source_obs = source_to_mid[0].to(device) if isinstance(source_to_mid[0], torch.Tensor) else torch.tensor(source_to_mid[0], device=device)
                source_s = source_to_mid[1].to(device) if isinstance(source_to_mid[1], torch.Tensor) else torch.tensor(source_to_mid[1], device=device)
                source_a = source_to_mid[2].to(device) if isinstance(source_to_mid[2], torch.Tensor) else torch.tensor(source_to_mid[2], device=device)
                
                # Ensure source_a is 2D [T, 1] for gather operation
                if source_a.dim() == 0:
                    source_a = source_a.unsqueeze(0).unsqueeze(1)  # [1, 1]
                elif source_a.dim() == 1:
                    source_a = source_a.unsqueeze(1)  # [T, 1]
                elif source_a.dim() > 2:
                    source_a = source_a.flatten().unsqueeze(1)  # [T, 1]
                
                # Stack mid_to_target tensors
                mid_obs_stacked = torch.stack(mid_to_target_obs) if len(mid_to_target_obs) > 0 else torch.empty((0,), device=device)
                mid_s_stacked = torch.stack(mid_to_target_s) if len(mid_to_target_s) > 0 else torch.empty((0,), device=device)
                mid_a_stacked = torch.stack(mid_to_target_a) if len(mid_to_target_a) > 0 else torch.empty((0,), device=device, dtype=torch.long)
                
                # Ensure mid_a_stacked is 2D [T, 1] for gather operation
                if mid_a_stacked.dim() == 0:
                    mid_a_stacked = mid_a_stacked.unsqueeze(0).unsqueeze(1)  # [1, 1]
                elif mid_a_stacked.dim() == 1:
                    mid_a_stacked = mid_a_stacked.unsqueeze(1)  # [T, 1]
                elif mid_a_stacked.dim() > 2:
                    mid_a_stacked = mid_a_stacked.flatten().unsqueeze(1)  # [T, 1]
                
                traj_obs_new = torch.cat([source_obs, mid_obs_stacked], dim=0)
                traj_s_new = torch.cat([source_s, mid_s_stacked], dim=0)
                traj_a_new = torch.cat([source_a, mid_a_stacked], dim=0)  # [T_total, 1]
            else:
                traj_obs_new = torch.stack(mid_to_target_obs) if len(mid_to_target_obs) > 0 else torch.empty((0,), device=device)
                traj_s_new = torch.stack(mid_to_target_s) if len(mid_to_target_s) > 0 else torch.empty((0,), device=device)
                mid_a_stacked = torch.stack(mid_to_target_a) if len(mid_to_target_a) > 0 else torch.empty((0,), device=device, dtype=torch.long)
                # Ensure actions are 2D [T, 1]
                if mid_a_stacked.dim() == 0:
                    mid_a_stacked = mid_a_stacked.unsqueeze(0).unsqueeze(1)
                elif mid_a_stacked.dim() == 1:
                    mid_a_stacked = mid_a_stacked.unsqueeze(1)
                traj_a_new = mid_a_stacked
            
            new_train_batch.append((traj_obs_new, traj_s_new, traj_a_new, new_r))
        
        # Selection: Compare trajectories using both terminal reward and Q-value metrics
        # Batch compute all Q-values for efficiency
        batch_size = len(train_batch)
        
        # Batch compute Q-sums and Q-consistency for old trajectories
        old_q_sums_t, old_q_consistencies_t = compute_traj_metrics_batch(train_batch)
        old_rewards_t = torch.tensor([r for _, _, _, r in train_batch], device=device, dtype=torch.float32)
        
        # Batch compute Q-sums and Q-consistency for new trajectories
        new_q_sums_t, new_q_consistencies_t = compute_traj_metrics_batch(new_train_batch)
        new_rewards_t = torch.tensor([r for _, _, _, r in new_train_batch], device=device, dtype=torch.float32)
        
        # Normalize Q-sums and Q-consistencies for fair comparison
        # (Q-sums: higher is better, Q-consistency: lower is better)
        if old_q_sums_t.std() > 1e-8:
            old_q_sums_norm = (old_q_sums_t - old_q_sums_t.mean()) / old_q_sums_t.std()
            new_q_sums_norm = (new_q_sums_t - new_q_sums_t.mean()) / new_q_sums_t.std()
        else:
            old_q_sums_norm = old_q_sums_t
            new_q_sums_norm = new_q_sums_t
        
        if old_q_consistencies_t.std() > 1e-8:
            old_q_consistencies_norm = (old_q_consistencies_t - old_q_consistencies_t.mean()) / old_q_consistencies_t.std()
            new_q_consistencies_norm = (new_q_consistencies_t - new_q_consistencies_t.mean()) / new_q_consistencies_t.std()
        else:
            old_q_consistencies_norm = old_q_consistencies_t
            new_q_consistencies_norm = new_q_consistencies_t
        
        # Normalize rewards
        if old_rewards_t.std() > 1e-8:
            old_rewards_norm = (old_rewards_t - old_rewards_t.mean()) / old_rewards_t.std()
            new_rewards_norm = (new_rewards_t - new_rewards_t.mean()) / new_rewards_t.std()
        else:
            old_rewards_norm = old_rewards_t
            new_rewards_norm = new_rewards_t
        
        # Combined score: reward_weight * reward + q_consistency_weight * (q_sum - q_consistency)
        # Higher is better (higher reward, higher Q-sum, lower Q-consistency error)
        old_scores = (reward_weight * old_rewards_norm + 
                     q_consistency_weight * (old_q_sums_norm - old_q_consistencies_norm))
        new_scores = (reward_weight * new_rewards_norm + 
                     q_consistency_weight * (new_q_sums_norm - new_q_consistencies_norm))
        
        # Select better trajectories
        replace_mask = new_scores > old_scores
        replace_mask_cpu = replace_mask.cpu().numpy()
        
        train_batch = [
            new_train_batch[i] if replace_mask_cpu[i] else train_batch[i]
            for i in range(batch_size)
        ]
    
    visited_x = [tuple(tup[1][-1].tolist()) for tup in train_batch]
    return train_batch, visited_x

