"""
Trainer for GridWorld with Model B/C Q-Value Guided Local Search

Integrates Model B (Partial-State Reward) and Model C (Q-Value Model) with:
- HER-like replay using Model B to label partial trajectories
- Energy normalization for training stability
- Pure Q-greedy action selection (softmax over Q-values)
- Sum of Q-values for trajectory comparison
- Both terminal reward and Q-value consistency for selection
"""

import gc
import os
import sys

sys.path.append("..")

# Add root directory to path to allow importing hypergrid
# From adaptive-teacher/grid/ we need to go up 2 levels to get to gfacs/
_current_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.abspath(os.path.join(_current_dir, "..", ".."))
if _root_dir not in sys.path:
    sys.path.insert(0, _root_dir)

from grid.local_search_qguided import back_and_forth_qguided

from typing import Callable, Dict, Optional, List, Tuple, Union
import itertools

from tqdm import tqdm
import numpy as np
import torch

torch.set_num_threads(1)
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim import Adam

from grid.buffer import TerminalStateBuffer
from grid.env import DeceptiveGridWorld
from grid.models import BaseAgent, TBAgent, GAFNTBAgent, TeacherStudentTBAgent
from grid.models.teacher import get_teacher_reward
from grid.utils import compute_empirical_distribution_error, plot_empirical_distribution, plot_target_distribution, seed_everything
from hypergrid.world_models_decep import ModelC_QValue, ModelB_PartialStateReward, BaseWorldModel


class Trainer:
    def __init__(
        self,
        env: DeceptiveGridWorld,
        agent: BaseAgent,
        world_model: Union[ModelC_QValue, ModelB_PartialStateReward, BaseWorldModel],
        lr_dict: Dict[str, float],
        clip_grad_norm: float = 1.0,
        n_train_steps: int = 20000,
        batch_size: int = 16,
        ts_ratio: float = 1,
        use_buffer: bool = True,
        buffer_params: Dict = {},
        ls: bool = False,
        ls_back_ratio: float = 0.5,
        ls_iter: int = 4,
        q_temp: float = 1.0,
        reward_weight: float = 0.5,
        q_consistency_weight: float = 0.5,
        log: bool = False,
        C: float = 19.0,
        alpha: float = 0.0,
        no_tqdm: bool = False,
        num_empirical_loss: int = 100000,
        n_logs: int = 5,
        logging_fn: Optional[Callable] = None,  # wandb
        run_name: str = "",
        eval_num_empirical_loss: int = 100000,
        eval_batch_size: int = 1000,
        plot: bool = False,
        n_planning_steps: int = 3,
        use_dyna: bool = False,
        use_her: bool = False,
        her_ratio: float = 0.5,
        her_last_n_steps: Optional[int] = None,
        shared_energy_norm: bool = False,
    ) -> None:
        self.env = env
        self.env.get_true_density()  # precompute true density
        assert self.env.goals is not None
        self.goal_found_map = {goal: 0 for goal in self.env.goals}
        self.agent = agent
        self.world_model = world_model

        self.buffer = TerminalStateBuffer(**buffer_params) if use_buffer else None

        # Optimizer for agent
        self.params_list = [{"params": self.agent.model.parameters(), "lr": lr_dict["model"]}]  # type: ignore

        if isinstance(self.agent, TBAgent):  # Z for TB requires higher lr
            self.params_list.append({"params": [self.agent.log_Z], "lr": lr_dict["tb_z"]})
        elif isinstance(self.agent, GAFNTBAgent):
            self.params_list.append({"params": [self.agent.log_Z], "lr": lr_dict["tb_z"]})
            self.rnd_params_list = [
                {"params": self.agent.ri_model.parameters(), "lr": lr_dict["rnd"]},
            ]
        elif isinstance(self.agent, TeacherStudentTBAgent):
            self.params_list_teacher = [{"params": self.agent.teacher_model.parameters(), "lr": lr_dict["model"]}]
            self.params_list.extend([{"params": [self.agent.log_Z], "lr": lr_dict["tb_z"]}])
            self.params_list_teacher.extend([{"params": [self.agent.log_Z_teacher], "lr": lr_dict["tb_z"]}])
        else:
            raise NotImplementedError

        # Optimizer for world model
        self.params_list_wm = [{"params": self.world_model.parameters(), "lr": lr_dict.get("wm", lr_dict["model"])}]

        if isinstance(self.agent, GAFNTBAgent):
            self.optimizer = Adam(self.params_list + self.rnd_params_list)
        elif isinstance(self.agent, TeacherStudentTBAgent):
            self.optimizer = Adam(self.params_list)
            self.optimizer_teacher = Adam(self.params_list_teacher)
        else:
            self.optimizer = Adam(self.params_list)
        
        self.optimizer_wm = Adam(self.params_list_wm)

        self.clip_grad_norm: float = clip_grad_norm

        # training
        self.n_train_steps: int = n_train_steps
        self.batch_size: int = batch_size
        self.ts_ratio = max(int(ts_ratio), 1)  # train / sample ratio

        # Local Search with Q-guidance
        self.ls = ls
        self.ls_iter = ls_iter
        self.ls_back_ratio = ls_back_ratio
        self.q_temp = q_temp
        self.reward_weight = reward_weight
        self.q_consistency_weight = q_consistency_weight

        # Teacher
        self.log = log
        self.C = C
        self.alpha = alpha

        # logging
        self.no_tqdm: bool = no_tqdm
        self.num_empirical_loss: int = num_empirical_loss
        self.logging_fn = logging_fn
        self.run_name = run_name
        self.eval_interval = self.n_train_steps // n_logs
        self.eval_num_empirical_loss = eval_num_empirical_loss
        self.eval_batch_size = eval_batch_size
        self.plot = plot
        
        # Dyna Planning
        self.n_planning_steps = n_planning_steps
        self.use_dyna = use_dyna
        
        # HER (Hindsight Experience Replay) with Model B
        self.use_her = use_her
        self.her_ratio = her_ratio
        self.her_last_n_steps = her_last_n_steps  # None means use all steps
        
        # Energy normalization (similar to CVRP)
        self.shared_energy_norm = shared_energy_norm
        
        # Check if world model supports HER (Model B)
        if self.use_her:
            if not isinstance(self.world_model, ModelB_PartialStateReward):
                raise ValueError("HER requires Model B (PartialStateReward), but got {}".format(type(self.world_model).__name__))
    
    def generate_her_trajectories(self, train_batch: List[Tuple]) -> List[Tuple]:
        """
        Generate HER-like trajectories using Model B to label partial states.
        
        For each trajectory in train_batch, we create partial trajectories by:
        1. Taking a trajectory (s_0, a_0, ..., s_T) with terminal reward R
        2. For each partial state s_t, use Model B to predict V(s_t) ≈ R
        3. Create new training examples with these predicted rewards
        
        This is similar to Hindsight Experience Replay where we relabel
        partial trajectories with the terminal reward.
        
        Args:
            train_batch: List of tuples (_obs, _s, _a, _r) where:
                - _obs: tensor [T+1, horizon*ndim] - state observations including initial state
                - _s: tensor [T+1] - state indices
                - _a: tensor [T] - actions taken
                - _r: scalar - terminal reward
        
        Returns:
            List of new training tuples with Model B predicted rewards for partial states
        """
        if not self.use_her or not isinstance(self.world_model, ModelB_PartialStateReward):
            return []
        
        if not train_batch:
            return []
        
        # Vectorized collection of partial states
        all_partial_states_list = []
        trajectory_info = []  # Store (traj_idx, state_idx, terminal_reward)
        
        for traj_idx, (_obs, _s, _a, _r) in enumerate(train_batch):
            # _obs has shape [T+1, horizon*ndim] where T is the number of actions
            T = _obs.shape[0] - 1  # Number of actions = number of transitions
            # Determine start index based on her_last_n_steps
            # If her_last_n_steps is None, use all steps (start from 1 to skip root)
            # Otherwise, only consider the last her_last_n_steps states
            if self.her_last_n_steps is None:
                # Use all steps (skip root at index 0)
                start_idx = 1
            else:
                # Only consider the last her_last_n_steps states (excluding initial state)
                # If trajectory is shorter than her_last_n_steps, use all available states
                start_idx = max(1, T + 1 - self.her_last_n_steps)  # Start from 1 to skip initial state
            end_idx = T + 1  # Up to and including terminal state
            
            if start_idx < end_idx:
                # Vectorized extraction: get all states at once
                partial_states = _obs[start_idx:end_idx]  # [n_steps, horizon*ndim]
                all_partial_states_list.append(partial_states)
                
                # Store trajectory info for each state
                for state_idx in range(start_idx, end_idx):
                    trajectory_info.append((traj_idx, state_idx, _r))
        
        if not all_partial_states_list:
            return []
        
        # Batch all partial states and predict V(s_t) using Model B (vectorized)
        states_batch = torch.cat(all_partial_states_list, dim=0)  # [total_states, horizon*ndim]
        
        with torch.no_grad():
            self.world_model.eval()
            v_preds = self.world_model.forward(states_batch)  # [total_states]
            v_preds = torch.clamp(v_preds, min=1e-8)  # Ensure positive
            self.world_model.train()
        
        # Convert predictions to list (only once)
        v_preds_list = v_preds.cpu().tolist()
        
        # Create HER trajectories: vectorized where possible
        her_batch = []
        v_pred_idx = 0
        
        for traj_idx, state_idx, terminal_reward in trajectory_info:
            _obs, _s, _a, _r = train_batch[traj_idx]
            
            # Vectorized slicing: create partial trajectory up to state_idx
            # _obs has shape [T+1, ...], so we take [:state_idx+1] to get states [0, ..., state_idx]
            partial_obs = _obs[:state_idx + 1]  # [state_idx+1, horizon*ndim]
            # _s has shape [T+1], so we take [:state_idx+1]
            partial_s = _s[:state_idx + 1]  # [state_idx+1]
            # _a has shape [T], so we take [:state_idx] (actions up to but not including state_idx)
            partial_a = _a[:state_idx]  # [state_idx]
            
            # Use predicted V(s_t) as the reward for this partial trajectory
            v_pred = v_preds_list[v_pred_idx]
            v_pred_idx += 1
            
            her_batch.append((partial_obs, partial_s, partial_a, v_pred))
        
        return her_batch

    def train(self) -> None:
        # Plot the target distribution
        _, true_density, _, _ = self.env.get_true_density()
        VMAX = max(0.0, true_density.max())
        if self.plot:
            plot_target_distribution(self.env, vmax=VMAX, logging_fn=self.logging_fn)

        losses = []
        wm_losses = []
        teacher_losses = []
        infos = []
        all_visited = []
        n_reward_calls = n_grad_steps = 0

        for i in tqdm(range(self.n_train_steps), disable=self.no_tqdm, dynamic_ncols=True, desc="Main Training Loop"):
            train_batch = []

            ### Teacher ###
            # Maybe use off-policy sampling, local search, or replay buffer
            if isinstance(self.agent, TeacherStudentTBAgent):
                if i % 2 == 0 or self.buffer is None:
                    if (i // 2) % 2 == 0:  # onpolicy (student)
                        _batch, _visited = self.agent.sample_many(self.batch_size)
                        n_reward_calls += self.batch_size
                    else:  # offpolicy (teacher)
                        _batch, _visited = self.agent.sample_many(self.batch_size, is_teacher=True)
                        n_reward_calls += self.batch_size
                        if self.ls and (i // 4) % 4 == 3:  # do Q-guided local search
                            _batch, _visited = back_and_forth_qguided(
                                self.agent,
                                _batch,
                                self.world_model,
                                self.ls_back_ratio,
                                self.ls_iter,
                                q_temp=self.q_temp,
                                reward_weight=self.reward_weight,
                                q_consistency_weight=self.q_consistency_weight,
                            )
                            n_reward_calls += self.batch_size * self.ls_iter

                else:  # Buffer
                    xs_and_rs = self.buffer.sample(self.batch_size)
                    _batch = []
                    for _x, _r in xs_and_rs:
                        # Fix: Use agent's to_ft and to_lt methods to ensure tensors are on the correct device
                        _obs_arr, _s_arr, _a_arr = self.env.generate_backward(np.array(_x))
                        _obs = self.agent.to_ft(_obs_arr)
                        _s = self.agent.to_lt(_s_arr)
                        _a = self.agent.to_lt(_a_arr)
                        _batch.append((_obs, _s, _a, _r))
                    _visited = []

            ### TB ###
            elif isinstance(self.agent, TBAgent):  # Maybe use local search or replay buffer
                if i % 2 == 0 or self.buffer is None:  # onpolicy
                    _batch, _visited = self.agent.sample_many(self.batch_size)
                    n_reward_calls += self.batch_size
                    if self.ls and (i // 2) % 8 == 7:  # Q-guided local search
                        _batch, _visited = back_and_forth_qguided(
                            self.agent,
                            _batch,
                            self.world_model,
                            self.ls_back_ratio,
                            self.ls_iter,
                            q_temp=self.q_temp,
                            reward_weight=self.reward_weight,
                            q_consistency_weight=self.q_consistency_weight,
                        )
                        n_reward_calls += self.batch_size * self.ls_iter
                else:  # Buffer
                    xs_and_rs = self.buffer.sample(self.batch_size)
                    _batch = []
                    for _x, _r in xs_and_rs:
                        # Fix: Use agent's to_ft and to_lt methods to ensure tensors are on the correct device
                        _obs_arr, _s_arr, _a_arr = self.env.generate_backward(np.array(_x))
                        _obs = self.agent.to_ft(_obs_arr)
                        _s = self.agent.to_lt(_s_arr)
                        _a = self.agent.to_lt(_a_arr)
                        _batch.append((_obs, _s, _a, _r))
                    _visited = []

            ### GAFN ###
            elif isinstance(self.agent, GAFNTBAgent):  # Don't use local search or replay buffer
                _batch, _visited = self.agent.sample_many(self.batch_size)
                n_reward_calls += self.batch_size

            else:
                raise NotImplementedError

            train_batch += _batch
            all_visited += _visited
            for s in _visited:
                if s in self.goal_found_map:
                    self.goal_found_map[s] += 1

            # Generate HER trajectories if enabled
            her_batch = []
            if self.use_her and len(train_batch) > 0:
                her_batch = self.generate_her_trajectories(train_batch)
                # Sample a subset of HER trajectories based on her_ratio
                if len(her_batch) > 0:
                    n_her = int(len(her_batch) * self.her_ratio)
                    if n_her > 0:
                        her_indices = np.random.choice(len(her_batch), size=n_her, replace=False)
                        her_batch = [her_batch[idx] for idx in her_indices]
            
            # Combine original batch with HER batch
            combined_batch = train_batch.copy()
            if len(her_batch) > 0:
                combined_batch.extend(her_batch)
            
            # Apply energy normalization to rewards if enabled
            if self.shared_energy_norm and len(combined_batch) > 0:
                # Extract rewards and compute mean
                rewards = [tup[3] for tup in combined_batch]
                if isinstance(rewards[0], torch.Tensor):
                    reward_tensor = torch.stack(rewards)
                    reward_mean = reward_tensor.mean()
                    # Normalize rewards by subtracting mean, then clamp to ensure positivity for log()
                    normalized_batch = []
                    for _obs, _s, _a, _r in combined_batch:
                        if isinstance(_r, torch.Tensor):
                            normalized_r = _r - reward_mean
                            # Clamp to ensure positive for math.log() (TB loss requires positive rewards)
                            normalized_r = torch.clamp(normalized_r, min=1e-8)
                        else:
                            normalized_r = _r - reward_mean.item()
                            # Clamp to ensure positive
                            normalized_r = max(normalized_r, 1e-8)
                        normalized_batch.append((_obs, _s, _a, normalized_r))
                    combined_batch = normalized_batch
                else:
                    reward_mean = np.mean(rewards)
                    # Normalize rewards by subtracting mean, then clamp to ensure positivity for log()
                    normalized_batch = []
                    for _obs, _s, _a, _r in combined_batch:
                        normalized_r = _r - reward_mean
                        # Clamp to ensure positive for math.log() (TB loss requires positive rewards)
                        normalized_r = max(normalized_r, 1e-8)
                        normalized_batch.append((_obs, _s, _a, normalized_r))
                    combined_batch = normalized_batch

            for _ in range(self.ts_ratio):
                if isinstance(self.agent, TeacherStudentTBAgent):
                    loss, discrepancies, info = self.agent.learn_from(combined_batch, is_teacher=False)
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()

                    teacher_rewards = get_teacher_reward(discrepancies, combined_batch, self.log, self.C, self.alpha)

                    teacher_loss, _, teacher_info = self.agent.learn_from(combined_batch, is_teacher=True, new_rewards=teacher_rewards)  # type: ignore
                    self.optimizer_teacher.zero_grad()
                    teacher_loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list_teacher]), self.clip_grad_norm
                        )
                    self.optimizer_teacher.step()

                    info.update(teacher_info)
                    teacher_losses.append(teacher_loss.item())

                elif isinstance(self.agent, TBAgent):
                    loss, discrepancies, info = self.agent.learn_from(combined_batch)
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()

                    if self.buffer is not None and self.buffer.prioritized == "teacher_reward":
                        teacher_rewards = get_teacher_reward(discrepancies, combined_batch, self.log, self.C, self.alpha)

                elif isinstance(self.agent, GAFNTBAgent):
                    loss, info = self.agent.learn_from(combined_batch)

                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()

                else:
                    raise NotImplementedError

                n_grad_steps += 1

                losses.append(loss.item())
                if len(info) > 0:
                    infos.append(info)

                # Update World Model (Model B or Model C)
                if len(train_batch) > 0:
                    # Strip intrinsic rewards from GAFN batches if needed
                    wm_batch = train_batch
                    if isinstance(self.agent, GAFNTBAgent):
                        # Convert from (_obs, _s, _a, _r, _ri) to (_obs, _s, _a, _r)
                        wm_batch = [(_obs, _s, _a, _r) for _obs, _s, _a, _r, _ri in train_batch]
                    
                    wm_loss = self.world_model.compute_loss(wm_batch, self.env)
                    
                    self.optimizer_wm.zero_grad()
                    wm_loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list_wm]), self.clip_grad_norm
                        )
                    self.optimizer_wm.step()
                    wm_losses.append(wm_loss.item())
                
                # --- IMAGINARY PLANNING (Dyna) ---
                if self.use_dyna and len(train_batch) > 0:
                    for _ in range(self.n_planning_steps):
                        # Sample trajectories using the policy
                        planning_trajs, _ = self.agent.sample_many(self.batch_size, eval=False)
                        
                        # Replace rewards with world model predictions (Model B or Model C)
                        planning_batch = self.world_model.predict_for_planning(planning_trajs, self.env)
                        
                        # Apply energy normalization to planning batch if enabled
                        if self.shared_energy_norm and len(planning_batch) > 0:
                            rewards = [tup[3] for tup in planning_batch]
                            if isinstance(rewards[0], torch.Tensor):
                                reward_tensor = torch.stack(rewards)
                                reward_mean = reward_tensor.mean()
                                normalized_planning_batch = []
                                for _obs, _s, _a, _r in planning_batch:
                                    if isinstance(_r, torch.Tensor):
                                        normalized_r = _r - reward_mean
                                        # Clamp to ensure positive for math.log() (TB loss requires positive rewards)
                                        normalized_r = torch.clamp(normalized_r, min=1e-8)
                                    else:
                                        normalized_r = _r - reward_mean.item()
                                        # Clamp to ensure positive
                                        normalized_r = max(normalized_r, 1e-8)
                                    normalized_planning_batch.append((_obs, _s, _a, normalized_r))
                                planning_batch = normalized_planning_batch
                            else:
                                reward_mean = np.mean(rewards)
                                normalized_planning_batch = []
                                for _obs, _s, _a, _r in planning_batch:
                                    normalized_r = _r - reward_mean
                                    # Clamp to ensure positive for math.log() (TB loss requires positive rewards)
                                    normalized_r = max(normalized_r, 1e-8)
                                    normalized_planning_batch.append((_obs, _s, _a, normalized_r))
                                planning_batch = normalized_planning_batch
                        
                        # Learn from imaginary experience
                        if isinstance(self.agent, GAFNTBAgent):
                            # Convert planning batches (4 elements) to GAFN format (5 elements)
                            gafn_planning_batch = []
                            for _obs, _s, _a, _r in planning_batch:
                                _r_tensor = self.agent.to_ft(_r) if not isinstance(_r, torch.Tensor) else _r
                                _ri = torch.zeros(len(_a), device=self.agent.device, dtype=torch.float32)
                                gafn_planning_batch.append((_obs, _s, _a, _r_tensor, _ri))
                            plan_loss, _ = self.agent.learn_from(gafn_planning_batch)
                        elif isinstance(self.agent, TeacherStudentTBAgent):
                            plan_loss, _, _ = self.agent.learn_from(planning_batch, is_teacher=False)
                        else:
                            plan_loss, _, _ = self.agent.learn_from(planning_batch)
                        
                        self.optimizer.zero_grad()
                        plan_loss.backward()
                        if self.clip_grad_norm > 0:
                            clip_grad_norm_(
                                itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                            )
                        self.optimizer.step()
                        n_grad_steps += 1
                        losses.append(plan_loss.item())

            # Add to buffer
            if self.buffer is not None and len(_visited) > 0:
                rewards = [tup[3] for tup in train_batch]
                if self.buffer.prioritized == "reward":
                    priorities = [tup[3] for tup in train_batch]
                elif self.buffer.prioritized == "loss":
                    priorities = [d**2 for d in discrepancies]
                elif self.buffer.prioritized == "teacher_reward":
                    if isinstance(teacher_rewards[0], torch.Tensor):
                        priorities = [t_r.sum() for t_r in teacher_rewards]  # type: ignore
                    else:
                        priorities = teacher_rewards
                else:
                    priorities = None
                self.buffer.add_batch(_visited, rewards, priorities)  # type: ignore

            # Logging
            if i == 0 or (i + 1) % self.eval_interval == 0 or (i + 1) == self.n_train_steps:
                l1, w_l1 = compute_empirical_distribution_error(self.env, all_visited[-self.num_empirical_loss:])

                print(f"Step: {i}, Loss: {np.mean(losses[-100:]):.6f}")
                if len(wm_losses) > 0:
                    print(f"WM Loss: {np.mean(wm_losses[-100:]):.6f}")
                if self.use_her:
                    if self.her_last_n_steps is None:
                        print(f"HER enabled: using Model B to label all steps of trajectories")
                    else:
                        print(f"HER enabled: using Model B to label last {self.her_last_n_steps} steps of trajectories")
                if self.shared_energy_norm:
                    print(f"Energy normalization enabled: subtracting mean reward")
                print(f"empirical L1 dist: {l1:.6f}, weighted L1 dist: {w_l1:.6f}, #visited: {len(all_visited)}")

                n_goals_found = sum([1 for v in self.goal_found_map.values() if v > 0])
                print(f"n_goals_found: {n_goals_found}/{len(self.goal_found_map)}")

                if self.logging_fn is not None:
                    log_dict = {
                        "loss": np.mean(losses[-100:]),
                        "empirical_l1": l1,
                        "empirical_w_l1": w_l1,
                        "n_goals_found": n_goals_found,
                        "n_reward_calls": n_reward_calls,
                        "n_grad_steps": n_grad_steps,
                    }
                    if len(wm_losses) > 0:
                        log_dict["wm_loss"] = np.mean(wm_losses[-100:])
                    if self.use_her:
                        log_dict["use_her"] = 1
                    if self.shared_energy_norm:
                        log_dict["shared_energy_norm"] = 1
                    self.logging_fn(log_dict, step=i)

                # Sampling and Evaluation
                self.agent.eval()
                self.world_model.eval()

                eval_n_sampled = 0
                eval_visited, _batch = [], []
                pbar = tqdm(total=self.eval_num_empirical_loss, disable=self.no_tqdm, dynamic_ncols=True, desc="Sampling for eval")
                while eval_n_sampled < self.eval_num_empirical_loss:
                    bs = min(self.eval_batch_size, self.eval_num_empirical_loss - eval_n_sampled)
                    _batch, _eval_visited = self.agent.sample_many(bs, eval=True)
                    eval_visited += _eval_visited
                    eval_n_sampled += bs
                    pbar.update(bs)

                assert len(eval_visited) == self.eval_num_empirical_loss
                eval_l1, eval_w_l1 = compute_empirical_distribution_error(self.env, eval_visited)
                print(
                    f"Eval: empirical L1 dist: {eval_l1:.6f}, weighted L1 dist: {eval_w_l1:.6f}, #visited: {self.eval_num_empirical_loss}"
                )
                if self.logging_fn is not None:
                    self.logging_fn({"eval_empirical_l1": eval_l1, "eval_empirical_w_l1": eval_w_l1}, step=i)

                # Plot empirical distribution
                if self.plot:
                    plot_empirical_distribution(
                        self.env, eval_visited, label=f"empirical_density", logging_fn=self.logging_fn, step=i, vmax=VMAX
                    )

                del eval_visited[:], _batch[:]
                gc.collect()

                self.agent.train()
                self.world_model.train()

        # Save the models
        os.makedirs("pretrained", exist_ok=True)
        torch.save(self.agent.state_dict(), f"pretrained/model_d{self.env.ndim}_H{self.env.horizon}_{self.run_name}.pt")
        torch.save(self.world_model.state_dict(), f"pretrained/wm_C_d{self.env.ndim}_H{self.env.horizon}_{self.run_name}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device_num", type=int, default=0)

    # Env
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--beta_teacher", type=float, default=1.0)
    # Agent
    parser.add_argument(
        "--agent",
        type=str,
        default="tb",
        choices=["tb", "gafntb", "teacher"],
    )
    parser.add_argument("--learn_pb", action="store_true")
    parser.add_argument("--eps", type=float, default=0.0)  # epsilon for exploration
    parser.add_argument("--logit_temp", type=float, default=1.0)  # logit temp for exploration-exploitation trade-off
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=2)

    # Buffer
    parser.add_argument("--use_buffer", action="store_true")
    parser.add_argument("--buffer_size", type=int, default=-1)
    parser.add_argument("--buffer_pri", type=str, default="none", choices=["none", "reward", "loss", "teacher_reward"])

    # Logger
    parser.add_argument("--n_logs", type=int, default=5)
    parser.add_argument("--logger", type=str, default="none", choices=["none", "wandb"])

    # Trainer
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tb_z_lr", type=float, default=1e-1)
    parser.add_argument("--wm_lr", type=float, default=1e-3)  # World model learning rate
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--n_train_steps", type=int, default=-1)  # -1 for automatic setting
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ts_ratio", type=float, default=1)
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument("--num_empirical_loss", type=int, default=-1)  # -1 for automatic setting

    # GAFN
    parser.add_argument(
        "--no_edge_ri", action="store_true", help="Do not use edge-based intrinsic reward for training"
    )
    parser.add_argument("--ri_scale", type=float, default=0.01)  # 0.005 or 0.001 is used in the GAFN paper
    parser.add_argument("--ri_loss_weight", type=float, default=1.0)
    # RND params ... when agent == "gafntb"
    parser.add_argument("--rnd_hidden_dim", type=int, default=256)
    parser.add_argument("--rnd_latent_dim", type=int, default=128)

    # Teacher params
    parser.add_argument("--log", action="store_true", default=True)
    parser.add_argument("--no_log", action="store_false", dest="log")
    parser.add_argument("--C", type=float, default=19.0)
    parser.add_argument("--alpha", type=float, default=0.0)  # reward mixing coefficient

    # Q-guided Local Search
    parser.add_argument("--ls", action="store_true", default=False)
    parser.add_argument("--ls_back_ratio", type=float, default=0.5)
    parser.add_argument("--ls_iter", type=int, default=4)
    parser.add_argument("--q_temp", type=float, default=1.0)  # Temperature for Q-value softmax
    parser.add_argument("--reward_weight", type=float, default=0.5)  # Weight for terminal reward in trajectory comparison
    parser.add_argument("--q_consistency_weight", type=float, default=0.5)  # Weight for Q-value consistency

    # World Model
    parser.add_argument("--wm_type", type=str, default="C", choices=["B", "C"], 
                        help="World model type: B=Partial-State Reward (HER compatible), C=Q-Value")
    parser.add_argument("--wm_hidden_dim", type=int, default=128)
    parser.add_argument("--wm_n_layers", type=int, default=2)
    
    # Dyna Planning
    parser.add_argument("--n_planning_steps", type=int, default=1)  # Number of imaginary planning steps
    parser.add_argument("--use_dyna", action="store_true", default=False)  # Whether to use Dyna planning
    
    # HER (Hindsight Experience Replay) with Model B
    parser.add_argument("--use_her", action="store_true", default=False, 
                        help="Use HER-like replay with Model B to label partial trajectories")
    parser.add_argument("--her_ratio", type=float, default=0.5, 
                        help="Ratio of HER trajectories to use (0.0 to 1.0)")
    parser.add_argument("--her_last_n_steps", type=lambda x: None if x.lower() == 'none' else int(x), default=None,
                        help="Number of last steps to use for HER (default: None means use all steps, or specify N to use last N steps)")
    
    # Energy Normalization
    parser.add_argument("--shared_energy_norm", action="store_true", default=False,
                        help="Use shared energy normalization (subtract mean reward) for training stability")

    # Evaluation
    parser.add_argument("--eval_num_empirical_loss", type=int, default=100000)
    parser.add_argument("--eval_batch_size", type=int, default=1000)
    parser.add_argument("--plot", action="store_true")

    args = parser.parse_args()

    if int(args.n_train_steps) == -1:
        if args.ndim == 2:
            args.n_train_steps = 4000 if args.horizon <= 256 else 8000
        elif args.ndim == 4:
            args.n_train_steps = 4000 if args.horizon <= 16 else 16000
        else:
            args.n_train_steps = 4000

        if not args.ls:
            args.n_train_steps = int(args.n_train_steps * 1.5) 
        if args.use_buffer:
            args.n_train_steps = int(args.n_train_steps * 2.0)

    if int(args.num_empirical_loss) == -1:
        if args.ndim == 2:
            args.num_empirical_loss = 10000 if args.horizon <= 256 else 20000
        elif args.ndim == 4:
            args.num_empirical_loss = 10000 if args.horizon <= 16 else 20000
        else:
            args.num_empirical_loss = 20000

    if int(args.eval_num_empirical_loss) == -1:
        args.eval_num_empirical_loss = args.num_empirical_loss

    if args.plot:
        assert args.logger == "wandb", "plot option is only available when logger is wandb"

    # Set seed
    seed_everything(args.seed)

    # Set device
    device = torch.device(f"cuda:{args.device_num}" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    env_params = {
        "horizon": args.horizon,
        "ndim": args.ndim,
        "beta": args.beta,
    }
    env = DeceptiveGridWorld(**env_params)

    agent_common_params = {
        "horizon": args.horizon,
        "ndim": args.ndim,
        "eps": args.eps,
        "logit_temp": args.logit_temp,
        "device": device,
        "n_hidden": args.n_hidden,
        "n_layers": args.n_layers,
    }
    rnd_params = (
        {
            # state_dim is the dimension of the observation, which will be automatically set
            "hidden_dim": args.rnd_hidden_dim,
            "latent_dim": args.rnd_latent_dim,
        }
        if args.agent == "gafntb"
        else None
    )
    teacher_params = {"learn_pb": args.learn_pb, "beta_teacher": args.beta_teacher}
    agent_dict = {
        "tb": (TBAgent, {"learn_pb": args.learn_pb}),
        "teacher": (TeacherStudentTBAgent, teacher_params),
        "gafntb": (
            GAFNTBAgent,
            {
                "augmented": True,
                "rnd_params": rnd_params,
                "ri_scale": args.ri_scale,
                "ri_loss_weight": args.ri_loss_weight,
                "no_edge_ri": args.no_edge_ri,
                "learn_pb": args.learn_pb,
            },
        ),
    }

    agent_class, agent_param = agent_dict[args.agent]
    agent = agent_class(
        envs=[DeceptiveGridWorld(**env_params) for _ in range(max(args.batch_size, args.eval_batch_size))],
        **agent_common_params,
        **agent_param,
    )
    
    # Fix: Patch to_ft and to_lt to handle both numpy arrays and existing tensors
    def to_ft_fixed(x):
        if isinstance(x, torch.Tensor):
            return x.to(device) if x.device != device else x
        elif isinstance(x, list) and len(x) > 0 and isinstance(x[0], torch.Tensor):
            # Handle list of tensors (e.g., batch_ri in GAFN)
            return torch.stack([t.to(device) if t.device != device else t for t in x])
        elif isinstance(x, list) and len(x) == 0:
            # Handle empty list - return empty tensor on correct device
            return torch.tensor([], dtype=torch.float32, device=device)
        else:
            return torch.tensor(np.array(x, dtype=np.float32), device=device)
    
    def to_lt_fixed(x):
        if isinstance(x, torch.Tensor):
            return x.to(device) if x.device != device else x
        elif isinstance(x, list) and len(x) > 0 and isinstance(x[0], torch.Tensor):
            # Handle list of tensors
            return torch.stack([t.to(device) if t.device != device else t for t in x])
        elif isinstance(x, list) and len(x) == 0:
            # Handle empty list - return empty tensor on correct device
            return torch.tensor([], dtype=torch.int64, device=device)
        else:
            return torch.tensor(np.array(x, dtype=np.int64), device=device)
    
    agent.to_ft = to_ft_fixed
    agent.to_lt = to_lt_fixed

    # Create world model (Model B or Model C)
    from hypergrid.world_models_decep import create_world_model
    world_model = create_world_model(
        model_type=args.wm_type,
        horizon=args.horizon,
        ndim=args.ndim,
        hidden_dim=args.wm_hidden_dim,
        n_layers=args.wm_n_layers,
        device=device,
    )

    lr_dict = {
        "model": args.lr,
        "tb_z": args.tb_z_lr,
        "rnd": args.lr,  # only for GAFN
        "wm": args.wm_lr,  # World model learning rate
    }

    trainer_params = {
        "lr_dict": lr_dict,
        "clip_grad_norm": args.clip_grad_norm,
        "n_train_steps": args.n_train_steps,
        "batch_size": args.batch_size,
        "ts_ratio": args.ts_ratio,
        "ls": args.ls,
        "ls_back_ratio": args.ls_back_ratio,
        "ls_iter": args.ls_iter,
        "q_temp": args.q_temp,
        "reward_weight": args.reward_weight,
        "q_consistency_weight": args.q_consistency_weight,
        "log": args.log,
        "C": args.C,
        "alpha": args.alpha,
        "no_tqdm": args.no_tqdm,
        "num_empirical_loss": args.num_empirical_loss,
        "eval_num_empirical_loss": args.eval_num_empirical_loss,
        "eval_batch_size": args.eval_batch_size,
        "plot": args.plot,
        "use_buffer": args.use_buffer,
        "buffer_params": {
            "buffer_size": (
                args.buffer_size
                if args.buffer_size > 0 else
                int(0.1 * (args.horizon - 1 + args.ndim) * ((args.horizon - 1) ** (args.ndim - 1)))
            ),
            "prioritized": args.buffer_pri,
        },
        "n_logs": args.n_logs,
        "run_name": args.run_name,
        "n_planning_steps": args.n_planning_steps,
        "use_dyna": args.use_dyna,
        "use_her": args.use_her,
        "her_ratio": args.her_ratio,
        "her_last_n_steps": args.her_last_n_steps,
        "shared_energy_norm": args.shared_energy_norm,
    }

    logging_fn = None
    if args.logger == "wandb":
        import wandb

        model_tag = f"model{args.wm_type}"
        if args.use_her:
            model_tag += "_her"
        if args.shared_energy_norm:
            model_tag += "_enorm"
        wandb.init(
            project=f"TeacherGFN-Grid-QGuided",
            name=f"{args.agent}_ls{args.wm_type}{'_'+args.run_name if args.run_name else ''}",
            tags=[args.agent, "qguided_ls", model_tag, f"h{args.horizon}ndim{args.ndim}"],
            settings=wandb.Settings(init_timeout=300),
        )
        for config in [env_params, agent_common_params, agent_param, trainer_params]:
            wandb.config.update(config)
        wandb.config.update(
            {"env_param_str": f"h{args.horizon}ndim{args.ndim}", "agent": args.agent, "run_name": args.run_name, "seed": args.seed}
        )
        # wandb.watch(agent)
        logging_fn = wandb.log

    trainer = Trainer(env, agent, world_model, logging_fn=logging_fn, **trainer_params)
    trainer.train()
    if args.logger == "wandb":
        wandb.finish()

