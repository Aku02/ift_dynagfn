"""
Trainer for the GridWorld environment with Dyna-style learning and modular world models
Combines TB/DB GFlowNets with modular World Models (A/B/C/D) for reward prediction and imaginary planning
"""
import gc
import os
import sys

sys.path.append("..")
# Add path to hypergrid for world models
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "hypergrid"))

from grid.local_search import back_and_forth

from typing import Callable, Dict, Optional
import itertools

from tqdm import tqdm
import numpy as np
import torch

torch.set_num_threads(1)
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim import Adam
import torch.nn as nn

from grid.buffer import StateBuffer, TerminalStateBuffer
from grid.env import DeceptiveGridWorld
from grid.models import BaseAgent, DBAgent, TBAgent
from grid.models.gafn import GAFNTBAgent
from grid.models.teacher import TeacherStudentTBAgent, get_teacher_reward
from grid.utils import compute_empirical_distribution_error, plot_empirical_distribution, plot_target_distribution, seed_everything

# Import modular world models
from world_models_decep import create_world_model, BaseWorldModel


class DynaAgent(BaseAgent):
    """Wrapper agent that adds Dyna-style planning to TB or DB agents with modular world models"""
    def __init__(self, base_agent: BaseAgent, world_model: BaseWorldModel):
        super().__init__(
            base_agent.envs,
            base_agent.horizon,
            base_agent.ndim,
            base_agent.eps,
            base_agent.logit_temp,
            base_agent.device
        )
        self.base_agent = base_agent
        self.world_model = world_model
        self.model = base_agent.model  # For optimizer compatibility
        
    def sample_many(self, batch_size: int, eval: bool = False, beta=1.0, **kwargs):
        return self.base_agent.sample_many(batch_size, eval=eval, beta=beta, **kwargs)
    
    def learn_from(self, train_batch, **kwargs):
        return self.base_agent.learn_from(train_batch, **kwargs)
    
    def learn_from_transition(self, buffer_batch, **kwargs):
        if hasattr(self.base_agent, 'learn_from_transition'):
            return self.base_agent.learn_from_transition(buffer_batch, **kwargs)
        else:
            raise NotImplementedError("Base agent does not support transition learning")
    
    def sample_planning_batch(self, batch_size: int):
        """Sample trajectories for imaginary planning using world model"""
        # Sample trajectories using the policy
        train_batch, visited = self.base_agent.sample_many(batch_size, eval=False)
        
        # Strip intrinsic rewards from GAFN batches (GAFN has 5 elements, world model expects 4)
        if isinstance(self.base_agent, GAFNTBAgent):
            # Convert from (_obs, _s, _a, _r, _ri) to (_obs, _s, _a, _r)
            train_batch = [(_obs, _s, _a, _r) for _obs, _s, _a, _r, _ri in train_batch]
        
        # Replace true rewards with world model predictions
        planning_batch = self.world_model.predict_for_planning(train_batch, None)
        
        return planning_batch, visited


class Trainer:
    def __init__(
        self,
        env: DeceptiveGridWorld,
        agent: BaseAgent,
        world_model: BaseWorldModel,
        lr_dict: Dict[str, float],
        clip_grad_norm: float = 1.0,
        n_train_steps: int = 20000,
        batch_size: int = 16,
        ts_ratio: float = 1,
        use_buffer: bool = True,
        buffer_params: Dict = {},
        ls: bool = False,
        ls_back_ratio: float = 0.5,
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
        n_planning_steps: int = 3,  # Number of imaginary planning steps
        use_dyna: bool = True,  # Whether to use Dyna or just baseline
    ) -> None:
        self.env = env
        self.env.get_true_density()  # precompute true density
        assert self.env.goals is not None
        self.goal_found_map = {goal: 0 for goal in self.env.goals}
        
        # Wrap agent with Dyna if using Dyna
        self.use_dyna = use_dyna
        if use_dyna:
            self.dyna_agent = DynaAgent(agent, world_model)
            self.agent = self.dyna_agent.base_agent
            self.world_model = world_model
        else:
            self.agent = agent
            self.world_model = None

        # Choose buffer type based on agent type
        # TB agents use TerminalStateBuffer, DB agents use StateBuffer
        is_tb_agent = isinstance(self.agent, (TBAgent, TeacherStudentTBAgent, GAFNTBAgent))
        if use_buffer:
            if is_tb_agent:
                self.buffer = TerminalStateBuffer(**buffer_params)
            else:
                self.buffer = StateBuffer(**buffer_params)
        else:
            self.buffer = None

        # Optimizer for agent
        self.params_list = [{"params": self.agent.model.parameters(), "lr": lr_dict["model"]}]
        if isinstance(self.agent, (TBAgent, TeacherStudentTBAgent, GAFNTBAgent)):
            self.params_list.append({"params": [self.agent.log_Z], "lr": lr_dict["tb_z"]})
        
        # Add RND optimizer for GAFN
        if isinstance(self.agent, GAFNTBAgent):
            self.params_list.append({"params": self.agent.ri_model.parameters(), "lr": lr_dict.get("rnd", lr_dict["model"])})
        
        # Add teacher optimizer for TeacherStudent agents
        if isinstance(self.agent, TeacherStudentTBAgent):
            self.params_list_teacher = [{"params": self.agent.teacher_model.parameters(), "lr": lr_dict["model"]}]
            self.params_list_teacher.append({"params": [self.agent.log_Z_teacher], "lr": lr_dict["tb_z"]})
            self.optimizer_teacher = Adam(self.params_list_teacher)
        
        self.optimizer = Adam(self.params_list)
        
        # Optimizer for world model (if using Dyna)
        if self.use_dyna:
            self.params_list_wm = [{"params": self.world_model.parameters(), "lr": lr_dict.get("wm", lr_dict["model"])}]
            self.optimizer_wm = Adam(self.params_list_wm)

        self.clip_grad_norm: float = clip_grad_norm

        # training
        self.n_train_steps: int = n_train_steps
        self.batch_size: int = batch_size
        self.ts_ratio = max(int(ts_ratio), 1)  # train / sample ratio
        self.n_planning_steps = n_planning_steps

        # Local Search
        self.ls = ls
        self.ls_iter = 4
        self.ls_back_ratio = ls_back_ratio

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
            train_buffer_batch = []
            _batch = []
            _buffer_batch = []

            # --- REAL EXPERIENCE ---
            is_tb_agent = isinstance(self.agent, (TBAgent, TeacherStudentTBAgent, GAFNTBAgent))
            is_teacher_agent = isinstance(self.agent, TeacherStudentTBAgent)
            is_gafn_agent = isinstance(self.agent, GAFNTBAgent)
            
            # TeacherStudent agent handling
            if is_teacher_agent:
                if i % 2 == 0 or self.buffer is None:
                    if (i // 2) % 2 == 0:  # onpolicy (student)
                        _batch, _visited = self.agent.sample_many(self.batch_size)
                        n_reward_calls += self.batch_size
                    else:  # offpolicy (teacher)
                        _batch, _visited = self.agent.sample_many(self.batch_size, is_teacher=True)
                        n_reward_calls += self.batch_size
                        if self.ls and (i // 4) % 4 == 3:  # do local search
                            _batch, _visited = back_and_forth(
                                self.agent,
                                _batch,
                                self.ls_back_ratio,
                                self.ls_iter,
                                eps_noisy=False,
                                teacher_ls=True,
                                log=self.log,
                                C=self.C,
                                alpha=self.alpha,
                            )
                            n_reward_calls += self.batch_size * self.ls_iter
                else:  # Buffer
                    xs_and_rs = self.buffer.sample(self.batch_size)
                    _batch = []
                    for _x, _r in xs_and_rs:
                        # Use agent's to_ft and to_lt methods to ensure tensors are on the correct device
                        _obs_arr, _s_arr, _a_arr = self.env.generate_backward(np.array(_x))
                        _obs = self.agent.to_ft(_obs_arr)
                        _s = self.agent.to_lt(_s_arr)
                        _a = self.agent.to_lt(_a_arr)
                        _batch.append((_obs, _s, _a, _r))
                    _visited = []
            
            # GAFN agent handling (no buffer or local search)
            elif is_gafn_agent:
                _batch, _visited = self.agent.sample_many(self.batch_size)
                n_reward_calls += self.batch_size
            
            # TB agent handling
            elif is_tb_agent:
                use_buffer_this_iter = (i % 2 == 1) and (self.buffer is not None)
                if not use_buffer_this_iter:  # onpolicy
                    _batch, _visited = self.agent.sample_many(self.batch_size)
                    n_reward_calls += self.batch_size
                    if self.ls and (i // 2) % 8 == 7:  # local search
                        _batch, _visited = back_and_forth(
                            self.agent, _batch, self.ls_back_ratio, self.ls_iter, eps_noisy=False
                        )
                        n_reward_calls += self.batch_size * self.ls_iter
                else:  # Buffer
                    xs_and_rs = self.buffer.sample(self.batch_size)
                    _batch = []
                    for _x, _r in xs_and_rs:
                        # Use agent's to_ft and to_lt methods to ensure tensors are on the correct device
                        _obs_arr, _s_arr, _a_arr = self.env.generate_backward(np.array(_x))
                        _obs = self.agent.to_ft(_obs_arr)
                        _s = self.agent.to_lt(_s_arr)
                        _a = self.agent.to_lt(_a_arr)
                        _batch.append((_obs, _s, _a, _r))
                    _visited = []
            
            # DB agent handling
            else:
                use_buffer_this_iter = (i % 2 == 1) and (self.buffer is not None)
                if not use_buffer_this_iter:  # onpolicy
                    _batch, _visited = self.agent.sample_many(self.batch_size)
                    n_reward_calls += self.batch_size
                    if self.ls and (i // 2) % 8 == 7:  # local search
                        _batch, _visited = back_and_forth(
                            self.agent, _batch, self.ls_back_ratio, self.ls_iter, eps_noisy=False
                        )
                        n_reward_calls += self.batch_size * self.ls_iter
                else:  # Buffer (only for DB agents)
                    _buffer_batch = self.buffer.sample(self.batch_size * (self.env.horizon // 2))
                    _visited = []

            train_batch += _batch
            train_buffer_batch += _buffer_batch
            all_visited += _visited
            for s in _visited:
                if s in self.goal_found_map:
                    self.goal_found_map[s] += 1

            assert not ((len(train_batch) > 0) and (len(train_buffer_batch) > 0))

            # Initialize discrepancies for buffer handling
            discrepancies = []

            # --- LEARNING ---
            for j in range(self.ts_ratio):
                # Learn from real experience
                if isinstance(self.agent, TeacherStudentTBAgent):
                    # Student learning
                    loss, discrepancies, info = self.agent.learn_from(train_batch, is_teacher=False)
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()
                    n_grad_steps += 1
                    losses.append(loss.item())

                    # Teacher learning
                    teacher_rewards = get_teacher_reward(discrepancies, train_batch, self.log, self.C, self.alpha)
                    teacher_loss, _, teacher_info = self.agent.learn_from(train_batch, is_teacher=True, new_rewards=teacher_rewards)
                    self.optimizer_teacher.zero_grad()
                    teacher_loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list_teacher]), self.clip_grad_norm
                        )
                    self.optimizer_teacher.step()
                    teacher_losses.append(teacher_loss.item())
                    info.update(teacher_info)
                
                elif isinstance(self.agent, GAFNTBAgent):
                    # GAFN agent returns (loss, info) not (loss, discrepancies, info)
                    loss, info = self.agent.learn_from(train_batch)
                    # GAFN doesn't return discrepancies - keep it empty for buffer handling
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()
                    n_grad_steps += 1
                    losses.append(loss.item())
                
                elif len(train_batch) > 0:
                    loss, discrepancies, info = self.agent.learn_from(train_batch)
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()
                    n_grad_steps += 1
                    losses.append(loss.item())
                else:
                    # Only DB agents should reach here (buffer transitions)
                    loss, discrepancies, info = self.agent.learn_from_transition(train_buffer_batch)
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.clip_grad_norm > 0:
                        clip_grad_norm_(
                            itertools.chain(*[_l["params"] for _l in self.params_list]), self.clip_grad_norm
                        )
                    self.optimizer.step()
                    n_grad_steps += 1
                    losses.append(loss.item())
                
                # Update World Model (if using Dyna)
                if self.use_dyna and len(train_batch) > 0:
                    # Strip intrinsic rewards from GAFN batches (GAFN has 5 elements, world model expects 4)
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
                if self.use_dyna:
                    for _ in range(self.n_planning_steps):
                        # Sample imaginary trajectories with predicted rewards
                        planning_batch, _ = self.dyna_agent.sample_planning_batch(self.batch_size)
                        
                        # Learn from imaginary experience
                        if isinstance(self.agent, GAFNTBAgent):
                            # Convert planning batches (4 elements) to GAFN format (5 elements) by adding empty intrinsic rewards
                            # Planning batches don't have real intrinsic rewards, so we use zero tensors
                            gafn_planning_batch = []
                            for _obs, _s, _a, _r in planning_batch:
                                # Convert reward from float to tensor (world model returns float, GAFN expects tensor)
                                _r_tensor = self.agent.to_ft(_r) if not isinstance(_r, torch.Tensor) else _r
                                # Create zero intrinsic reward tensor
                                # GAFN collects one intrinsic reward per step/action, so _ri length = len(_a)
                                # Each element in _ri corresponds to one action/transition
                                _ri = torch.zeros(len(_a), device=self.agent.device, dtype=torch.float32)
                                gafn_planning_batch.append((_obs, _s, _a, _r_tensor, _ri))
                            plan_loss, _ = self.agent.learn_from(gafn_planning_batch)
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

                if len(info) > 0:
                    infos.append(info)

            # Add to buffer
            if self.buffer is not None and len(_visited) > 0:
                is_tb_agent = isinstance(self.agent, (TBAgent, TeacherStudentTBAgent, GAFNTBAgent))
                
                if isinstance(self.buffer, TerminalStateBuffer):
                    # TerminalStateBuffer for TB agents
                    # Handle GAFN batches (5 elements) vs standard TB batches (4 elements)
                    if isinstance(self.agent, GAFNTBAgent):
                        rewards = [tup[3] for tup in train_batch]  # GAFN: (_obs, _s, _a, _r, _ri), reward is at index 3
                    else:
                        rewards = [tup[3] for tup in train_batch]  # Standard: (_obs, _s, _a, _r), reward is at index 3
                    if self.buffer.prioritized == "reward":
                        priorities = [tup[3] for tup in train_batch]
                    elif self.buffer.prioritized == "loss" and len(discrepancies) > 0:
                        priorities = [d**2 for d in discrepancies]
                    elif self.buffer.prioritized == "teacher_reward" and isinstance(self.agent, TeacherStudentTBAgent):
                        teacher_rewards = get_teacher_reward(discrepancies, train_batch, self.log, self.C, self.alpha)
                        if isinstance(teacher_rewards[0], torch.Tensor):
                            priorities = [t_r.sum() for t_r in teacher_rewards]
                        else:
                            priorities = teacher_rewards
                    else:
                        priorities = None
                    self.buffer.add_batch(_visited, rewards, priorities)
                else:
                    # StateBuffer for DB agents
                    for _i, (_obs, states, actions, reward) in enumerate(train_batch):
                        states_list = list(map(tuple, states.cpu().numpy()))
                        
                        # Handle different discrepancy formats
                        # TB agent: discrepancies is list of floats (one per trajectory)
                        # DB agent: discrepancies is list of tensors (one tensor per trajectory with one element per transition)
                        
                        for _j in range(len(actions)):
                            _r = reward if _j == len(actions) - 1 else 0.0

                            if self.buffer.prioritized == "loss" and len(discrepancies) > 0:
                                if is_tb_agent:
                                    # For TB, use the same discrepancy for all transitions in trajectory
                                    _priority = abs(discrepancies[_i]) ** 2
                                else:
                                    # For DB, use per-transition discrepancy
                                    _priority = discrepancies[_i][_j].item() ** 2
                            else:
                                _priority = 1.0

                            self.buffer.add(
                                states_list[_j],
                                actions[_j].item(),
                                states_list[_j + 1],
                                _r,
                                is_terminal=_j == len(actions) - 1,
                                priority=_priority,
                            )

            # Logging
            if i == 0 or (i + 1) % self.eval_interval == 0 or (i + 1) == self.n_train_steps:
                l1, w_l1 = compute_empirical_distribution_error(self.env, all_visited[-self.num_empirical_loss:])

                print(f"Step: {i}, Loss: {np.mean(losses[-100:]):.6f}")
                if self.use_dyna and len(wm_losses) > 0:
                    print(f"WM Loss: {np.mean(wm_losses[-100:]):.6f}")
                if isinstance(self.agent, TeacherStudentTBAgent) and len(teacher_losses) > 0:
                    print(f"Teacher Loss: {np.mean(teacher_losses[-100:]):.6f}")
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
                    if self.use_dyna and len(wm_losses) > 0:
                        log_dict["wm_loss"] = np.mean(wm_losses[-100:])
                    if isinstance(self.agent, TeacherStudentTBAgent) and len(teacher_losses) > 0:
                        log_dict["teacher_loss"] = np.mean(teacher_losses[-100:])
                    
                    self.logging_fn(log_dict, step=i)

                # Sampling and Evaluation
                self.agent.eval()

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

        os.makedirs("pretrained", exist_ok=True)
        torch.save(self.agent.model.state_dict(), f"pretrained/model_d{self.env.ndim}_H{self.env.horizon}_{self.run_name}.pt")
        if self.use_dyna:
            torch.save(self.world_model.state_dict(), f"pretrained/wm_d{self.env.ndim}_H{self.env.horizon}_{self.run_name}.pt")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Dyna-style GFlowNet with modular world models")

    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device_num", type=int, default=0)

    # Env
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--beta", type=float, default=1.0)
    
    # Agent
    parser.add_argument(
        "--agent",
        type=str,
        default="tb_dyna",
        choices=["tb_dyna", "db_dyna", "tb", "db"],  # tb/db without _dyna are baselines without world model
    )
    parser.add_argument("--learn_pb", action="store_true")
    parser.add_argument("--eps", type=float, default=0.0)  # epsilon for exploration
    parser.add_argument("--logit_temp", type=float, default=1.0)  # logit temp for exploration-exploitation trade-off
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=2)
    
    # Agent variants (for tb_dyna)
    parser.add_argument("--use_teacher", action="store_true", help="Use TeacherStudentTBAgent instead of TBAgent")
    parser.add_argument("--use_gafn", action="store_true", help="Use GAFNTBAgent instead of TBAgent")
    parser.add_argument("--beta_teacher", type=float, default=1.0, help="Beta for teacher agent")
    
    # GAFN params
    parser.add_argument("--no_edge_ri", action="store_true", help="Do not use edge-based intrinsic reward for training")
    parser.add_argument("--ri_scale", type=float, default=0.01, help="Scale for intrinsic reward (GAFN)")
    parser.add_argument("--ri_loss_weight", type=float, default=1.0, help="Weight for RND loss (GAFN)")
    parser.add_argument("--rnd_hidden_dim", type=int, default=256, help="Hidden dimension for RND network (GAFN)")
    parser.add_argument("--rnd_latent_dim", type=int, default=128, help="Latent dimension for RND network (GAFN)")
    
    # World Model
    parser.add_argument(
        "--world_model", type=str, default="A", choices=["A", "B", "C"],
        help="World model type: A=Terminal Reward, B=Partial-State Reward, C=Q-Value"
    )
    parser.add_argument("--wm_hidden", type=int, default=128, help="Hidden dimension for world model")
    parser.add_argument("--wm_layers", type=int, default=2, help="Number of hidden layers for world model")

    # Buffer
    parser.add_argument("--use_buffer", action="store_true")
    parser.add_argument("--buffer_size", type=int, default=-1)
    parser.add_argument("--buffer_pri", type=str, default="none", choices=["none", "reward", "loss", "teacher_reward"])
    
    # Teacher params
    parser.add_argument("--log", action="store_true", default=True)
    parser.add_argument("--no_log", action="store_false", dest="log")
    parser.add_argument("--C", type=float, default=19.0)
    parser.add_argument("--alpha", type=float, default=0.0)  # reward mixing coefficient

    # Logger
    parser.add_argument("--n_logs", type=int, default=5)
    parser.add_argument("--logger", type=str, default="none", choices=["none", "wandb"])

    # Trainer
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tb_z_lr", type=float, default=1e-1)
    parser.add_argument("--lr_wm", type=float, default=1e-3)  # Learning rate for world model
    parser.add_argument("--lr_rnd", type=float, default=1e-3)  # Learning rate for RND network (GAFN)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--n_train_steps", type=int, default=-1)  # -1 for automatic setting
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ts_ratio", type=float, default=1)
    parser.add_argument("--no_tqdm", action="store_true")
    parser.add_argument("--num_empirical_loss", type=int, default=-1)  # -1 for automatic setting

    # Dyna params
    parser.add_argument("--n_planning_steps", type=int, default=1)  # Number of imaginary planning steps per real step

    # Back&Forth Local Search
    parser.add_argument("--ls", action="store_true", default=False)
    parser.add_argument("--ls_back_ratio", type=float, default=0.5)

    # Evaluation
    parser.add_argument("--eval_num_empirical_loss", type=int, default=100000)
    parser.add_argument("--eval_batch_size", type=int, default=1000)
    parser.add_argument("--plot", action="store_true")

    args = parser.parse_args()

    # Determine if using Dyna
    use_dyna = "_dyna" in args.agent
    base_agent_type = args.agent.replace("_dyna", "")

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
        if use_dyna:
            # Increase steps since we're doing planning steps too
            args.n_train_steps = int(args.n_train_steps * 1.0)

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

    # Determine agent class based on flags
    if args.use_gafn and base_agent_type == "tb":
        rnd_params = {
            "hidden_dim": args.rnd_hidden_dim,
            "latent_dim": args.rnd_latent_dim,
        }
        agent_class = GAFNTBAgent
        agent_param = {
            "learn_pb": args.learn_pb,
            "augmented": True,
            "rnd_params": rnd_params,
            "ri_scale": args.ri_scale,
            "ri_loss_weight": args.ri_loss_weight,
            "no_edge_ri": args.no_edge_ri,
        }
    elif args.use_teacher and base_agent_type == "tb":
        agent_class = TeacherStudentTBAgent
        agent_param = {
            "learn_pb": args.learn_pb,
            "beta_teacher": args.beta_teacher,
        }
    else:
        agent_dict = {
            "tb": (TBAgent, {"learn_pb": args.learn_pb}),
            "db": (DBAgent, {"learn_pb": args.learn_pb}),
        }
        agent_class, agent_param = agent_dict[base_agent_type]
    
    agent = agent_class(
        envs=[DeceptiveGridWorld(**env_params) for _ in range(max(args.batch_size, args.eval_batch_size))],
        **agent_common_params,
        **agent_param,
    )
    
    # Fix: Patch to_ft and to_lt to handle both numpy arrays and existing tensors (from trainer_fix.py)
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

    # Create world model if using Dyna
    world_model = None
    if use_dyna:
        world_model = create_world_model(
            args.world_model,
            horizon=args.horizon,
            ndim=args.ndim,
            hidden_dim=args.wm_hidden,
            n_layers=args.wm_layers,
            device=device,
        )

    lr_dict = {
        "model": args.lr,
        "tb_z": args.tb_z_lr,
        "wm": args.lr_wm,
        "rnd": args.lr_rnd,  # For GAFN
    }

    trainer_params = {
        "lr_dict": lr_dict,
        "clip_grad_norm": args.clip_grad_norm,
        "n_train_steps": args.n_train_steps,
        "batch_size": args.batch_size,
        "ts_ratio": args.ts_ratio,
        "ls": args.ls,
        "ls_back_ratio": args.ls_back_ratio,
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
        "log": args.log,
        "C": args.C,
        "alpha": args.alpha,
        "n_logs": args.n_logs,
        "run_name": args.run_name,
        "n_planning_steps": args.n_planning_steps,
        "use_dyna": use_dyna,
    }

    logging_fn = None
    if args.logger == "wandb":
        import wandb

        world_model_tag = f"wm{args.world_model}"
        agent_tag = args.agent
        if args.use_teacher:
            agent_tag += "_teacher"
        if args.use_gafn:
            agent_tag += "_gafn"
        wandb.init(
            project=f"TeacherGFN-Grid-Dyna-Better",
            name=f"{agent_tag}_{world_model_tag}{'_'+args.run_name if args.run_name else ''}",
            tags=[args.agent, world_model_tag, f"h{args.horizon}ndim{args.ndim}"] + (["teacher"] if args.use_teacher else []) + (["gafn"] if args.use_gafn else []),
            settings=wandb.Settings(init_timeout=300),
        )
        for config in [env_params, agent_common_params, agent_param, trainer_params]:
            wandb.config.update(config)
        wandb.config.update(
            {
                "env_param_str": f"h{args.horizon}ndim{args.ndim}",
                "agent": args.agent,
                "world_model": args.world_model,
                "run_name": args.run_name,
                "seed": args.seed,
                "use_teacher": args.use_teacher,
                "use_gafn": args.use_gafn,
            }
        )
        logging_fn = wandb.log

    trainer = Trainer(env, agent, world_model, logging_fn=logging_fn, **trainer_params)
    trainer.train()
    if args.logger == "wandb":
        wandb.finish()

