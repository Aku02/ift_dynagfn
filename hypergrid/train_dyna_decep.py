#!/usr/bin/env python
"""
Dyna-style GFlowNet training on the Deceptive HyperGrid environment.

Uses the DeceptiveGridWorld environment from adaptive-teacher with:
- World Model learning (predicting rewards from states)
- Dyna loop: Alternating between Real Experience (Env) and Planning (World Model)
- Visualization and logging from adaptive-teacher

Key difference from standard HyperGrid: uses the deceptive reward structure
where outer regions have low reward and a thin ring band has high reward.
"""

import argparse
import gc
import itertools
import os
import sys
from math import ceil
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim import Adam
from tqdm import tqdm

# Add adaptive-teacher to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "adaptive-teacher"))

from grid.env import DeceptiveGridWorld
from grid.models.mlp import MLP
from grid.utils import (
    compute_empirical_distribution_error,
    plot_empirical_distribution,
    plot_target_distribution,
    seed_everything,
)


class WorldModel(nn.Module):
    """World Model for predicting rewards from states.
    
    Can use either terminal state only or full trajectory.
    If use_full_trajectory=True, expects input of shape [batch, traj_len, horizon*ndim]
    and will pad/truncate to horizon length, then flatten.
    If use_full_trajectory=False, expects input of shape [batch, horizon*ndim] (terminal state).
    """

    def __init__(self, horizon: int, ndim: int, hidden_dim: int = 128, device="cpu", use_full_trajectory: bool = True):
        super().__init__()
        self.horizon = horizon
        self.ndim = ndim
        self.use_full_trajectory = use_full_trajectory
        
        if use_full_trajectory:
            # Full trajectory: pad to horizon, then flatten
            input_dim = horizon * horizon * ndim
        else:
            # Terminal state only
            input_dim = horizon * ndim
            
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.to(device)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Predict reward from observation.
        
        Args:
            obs: If use_full_trajectory=True, shape [batch, traj_len, horizon*ndim]
                 If use_full_trajectory=False, shape [batch, horizon*ndim]
        """
        if self.use_full_trajectory:
            # obs shape: [batch, traj_len, horizon*ndim]
            batch_size = obs.shape[0]
            traj_len = obs.shape[1]
            
            # Pad or truncate to horizon length
            if traj_len < self.horizon:
                # Pad with zeros
                padding = torch.zeros(
                    batch_size, 
                    self.horizon - traj_len, 
                    self.horizon * self.ndim,
                    device=obs.device,
                    dtype=obs.dtype
                )
                obs = torch.cat([obs, padding], dim=1)
            elif traj_len > self.horizon:
                # Truncate to last horizon steps
                obs = obs[:, -self.horizon:, :]
            
            # Flatten: [batch, horizon, horizon*ndim] -> [batch, horizon*horizon*ndim]
            obs = obs.flatten(start_dim=1)
        
        return self.model(obs).squeeze(-1)


class DeceptiveDynaAgent:
    """
    TB GFlowNet agent with Dyna-style planning for Deceptive HyperGrid
    """

    def __init__(
        self,
        envs: List[DeceptiveGridWorld],
        horizon: int,
        ndim: int,
        world_model: WorldModel,
        eps: float = 0.0,
        logit_temp: float = 1.0,
        device: torch.device | str = "cpu",
        n_hidden: int = 256,
        n_layers: int = 2,
        learn_pb: bool = True,
    ):
        self.envs = envs
        self.horizon = horizon
        self.ndim = ndim
        self.eps = eps
        self.logit_temp = logit_temp
        self.device = device
        self.world_model = world_model

        # Model: outputs forward and backward logits + log_Z
        out_dim = 2 * ndim + 1  # forward + backward actions
        self.model = MLP(dim_list=[horizon * ndim] + [n_hidden] * n_layers + [out_dim])
        self.model.to(device)
        self.log_Z = nn.parameter.Parameter(torch.zeros((), device=device, requires_grad=True))
        self.learn_pb = learn_pb

        self.to_ft = lambda x: torch.tensor(np.array(x, dtype=np.float32), device=device)
        self.to_lt = lambda x: torch.tensor(np.array(x, dtype=np.int64), device=device)

    def sample_many(self, batch_size: int, eval: bool = False) -> Tuple[List[Tuple], List[Tuple]]:
        """Sample trajectories from the environment"""
        assert batch_size <= len(self.envs)

        # Save trajectory
        batch_traj_obs, batch_traj_s, batch_traj_a = (
            [[] for _ in range(batch_size)],
            [[] for _ in range(batch_size)],
            [[] for _ in range(batch_size)],
        )

        # Save step results
        batch_obs, batch_r, batch_done, batch_s = [list(x) for x in zip(*[e.reset() for e in self.envs[:batch_size]])]
        batch_obs = self.to_ft(batch_obs)
        batch_s = self.to_lt(batch_s)

        visited_x = [None] * batch_size
        not_done_indices = [i for i in range(batch_size)]

        while not all(batch_done):
            with torch.no_grad():
                pred = self.model(batch_obs)
                f_probs = pred[..., : self.ndim + 1].softmax(1)
                eps = 0.0 if eval else self.eps
                f_probs = (1 - eps) * f_probs + (eps) / (self.ndim + 1)
                actions = f_probs.multinomial(1)

            batch_step = [self.envs[i].step(int(a)) for i, a in zip(not_done_indices, actions)]

            for i, (curr_obs, curr_s, curr_a) in enumerate(zip(batch_obs, batch_s, actions)):
                env_idx = not_done_indices[i]
                batch_traj_obs[env_idx].append(curr_obs)
                batch_traj_s[env_idx].append(curr_s)
                batch_traj_a[env_idx].append(curr_a)

            new_batch_obs, new_batch_s, new_not_done_indices = [], [], []
            for i, (_obs, _r, _d, _s) in enumerate(batch_step):
                env_idx = not_done_indices[i]
                batch_done[env_idx] = _d

                if _d:
                    batch_r[env_idx] = _r
                    batch_traj_obs[env_idx].append(self.to_ft(_obs))
                    batch_traj_s[env_idx].append(self.to_lt(_s))
                    visited_x[env_idx] = tuple(_s)
                else:
                    new_batch_obs.append(_obs)
                    new_batch_s.append(_s)
                    new_not_done_indices.append(env_idx)

            batch_obs, batch_s = self.to_ft(new_batch_obs), self.to_lt(new_batch_s)
            not_done_indices = new_not_done_indices

        batch_traj_obs_t = list(map(torch.stack, batch_traj_obs))
        batch_traj_s_t = list(map(torch.stack, batch_traj_s))
        batch_traj_a_t = list(map(torch.stack, batch_traj_a))

        train_batch = list(zip(batch_traj_obs_t, batch_traj_s_t, batch_traj_a_t, batch_r))

        return train_batch, visited_x

    def sample_planning_batch(self, batch_size: int):
        """Sample trajectories for imaginary planning using world model"""
        # Sample trajectories using the policy
        train_batch, visited = self.sample_many(batch_size, eval=False)

        # Replace true rewards with world model predictions
        planning_batch = []
        for _obs, _s, _a, _r in train_batch:
            # Use full trajectory if world model supports it, otherwise just terminal state
            if self.world_model.use_full_trajectory:
                # _obs shape: [traj_len, horizon*ndim], add batch dimension
                traj_obs = _obs.unsqueeze(0)  # [1, traj_len, horizon*ndim]
            else:
                # Terminal state only
                traj_obs = _obs[-1].unsqueeze(0)  # [1, horizon*ndim]
            
            with torch.no_grad():
                predicted_reward = self.world_model(traj_obs).item()

            # Clamp to be positive
            predicted_reward = max(predicted_reward, 1e-8)

            planning_batch.append((_obs, _s, _a, predicted_reward))

        return planning_batch, visited

    def learn_from(self, train_batch: List[Tuple]) -> Tuple[torch.Tensor, List[float], dict]:
        """TB loss"""
        inf = 1000000000
        loss = torch.tensor(0.0, dtype=torch.float, device=self.device)
        discrepancies = []

        for _obs, _s, _a, _r in train_batch:
            pred = self.model(_obs)

            edge_mask = torch.cat(
                [(_s == self.horizon - 1).float(), torch.zeros((_s.shape[0], 1), device=self.device)], 1
            )
            logits = (pred[..., : self.ndim + 1] - inf * edge_mask).log_softmax(1)

            init_edge_mask = (_s == 0).float()
            if self.learn_pb:
                back_logits = (pred[..., self.ndim + 1 :] - inf * init_edge_mask).log_softmax(1)
            else:
                back_logits = (-inf * init_edge_mask).log_softmax(1)

            logits = logits[:-1, :].gather(1, _a).squeeze(1)
            back_logits = (
                back_logits[1:-1, :].gather(1, _a[:-1, :]).squeeze(1)
                if _a[-1] == self.ndim
                else back_logits[1:, :].gather(1, _a).squeeze(1)
            )

            sum_logits = torch.sum(logits)
            sum_back_logits = torch.sum(back_logits)

            discrepancy = np.log(_r + 1e-8) + sum_back_logits - self.log_Z - sum_logits
            loss += discrepancy**2

            discrepancies.append(discrepancy.item())

        loss /= len(train_batch)
        return loss, discrepancies, {}

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def parameters(self):
        return itertools.chain(self.model.parameters(), [self.log_Z])


def main(args):
    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.device_num}" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    # Calculate iterations from trajectories
    n_iterations = ceil(args.n_trajectories / args.batch_size)

    # Initialize WandB
    use_wandb = args.logger == "wandb"
    if use_wandb:
        import wandb

        traj_suffix = "_fulltraj" if args.wm_use_full_trajectory else "_termstate"
        run_name = f"dyna_decep_ndim{args.ndim}_h{args.horizon}_plan{args.n_planning_steps}{traj_suffix}_seed{args.seed}"
        wandb.init(project="gfn-deceptive-hypergrid", name=run_name)
        wandb.config.update(args)
        wandb.config.update({"script": "train_dyna_decep", "env": "deceptive"})

    # Setup the Environment
    env_params = {"horizon": args.horizon, "ndim": args.ndim, "beta": args.beta}
    env = DeceptiveGridWorld(**env_params)

    # Precompute true density
    env.get_true_density()
    assert env.goals is not None
    goal_found_map = {goal: 0 for goal in env.goals}

    # Create agent with world model
    world_model = WorldModel(
        horizon=args.horizon, 
        ndim=args.ndim, 
        hidden_dim=args.wm_hidden, 
        device=device,
        use_full_trajectory=args.wm_use_full_trajectory
    )

    agent = DeceptiveDynaAgent(
        envs=[DeceptiveGridWorld(**env_params) for _ in range(max(args.batch_size, args.eval_batch_size))],
        horizon=args.horizon,
        ndim=args.ndim,
        world_model=world_model,
        eps=args.eps,
        logit_temp=args.logit_temp,
        device=device,
        n_hidden=args.n_hidden,
        n_layers=args.n_layers,
        learn_pb=args.learn_pb,
    )

    # Optimizers
    optimizer = Adam([{"params": agent.model.parameters(), "lr": args.lr}, {"params": [agent.log_Z], "lr": args.lr_logz}])
    wm_optimizer = Adam(world_model.parameters(), lr=args.lr_wm)

    # Plot target distribution
    _, true_density, _, _ = env.get_true_density()
    VMAX = max(0.0, true_density.max())
    if args.plot:
        plot_target_distribution(env, vmax=VMAX, logging_fn=wandb.log if use_wandb else None)

    # Training loop
    losses = []
    wm_losses = []
    all_visited = []
    n_reward_calls = n_grad_steps = 0
    eval_interval = n_iterations // args.n_logs

    for i in tqdm(range(n_iterations), dynamic_ncols=True, desc="Dyna Training (Deceptive)"):
        # --- REAL STEP ---
        real_trajs, _visited = agent.sample_many(args.batch_size)
        n_reward_calls += args.batch_size

        all_visited += _visited
        for s in _visited:
            if s in goal_found_map:
                goal_found_map[s] += 1

        # Update GFlowNet on real trajectories
        loss = agent.learn_from(real_trajs)[0]
        optimizer.zero_grad()
        loss.backward()
        if args.clip_grad_norm > 0:
            clip_grad_norm_(agent.parameters(), args.clip_grad_norm)
        optimizer.step()
        n_grad_steps += 1
        losses.append(loss.item())

        # Update World Model
        wm_loss = torch.tensor(0.0, device=device)
        for _obs, _s, _a, _r in real_trajs:
            # Use full trajectory if world model supports it, otherwise just terminal state
            if world_model.use_full_trajectory:
                # _obs shape: [traj_len, horizon*ndim], add batch dimension
                traj_obs = _obs.unsqueeze(0)  # [1, traj_len, horizon*ndim]
            else:
                # Terminal state only
                traj_obs = _obs[-1].unsqueeze(0)  # [1, horizon*ndim]
            
            pred_reward = world_model(traj_obs)
            true_reward = torch.tensor([_r], device=device, dtype=torch.float32)
            wm_loss += nn.functional.mse_loss(pred_reward, true_reward)

        wm_loss /= len(real_trajs)
        wm_optimizer.zero_grad()
        wm_loss.backward()
        if args.clip_grad_norm > 0:
            clip_grad_norm_(world_model.parameters(), args.clip_grad_norm)
        wm_optimizer.step()
        wm_losses.append(wm_loss.item())

        # --- PLANNING STEPS (Dyna) ---
        for _ in range(args.n_planning_steps):
            planning_batch, _ = agent.sample_planning_batch(args.batch_size)

            plan_loss = agent.learn_from(planning_batch)[0]
            optimizer.zero_grad()
            plan_loss.backward()
            if args.clip_grad_norm > 0:
                clip_grad_norm_(agent.parameters(), args.clip_grad_norm)
            optimizer.step()
            n_grad_steps += 1
            losses.append(plan_loss.item())

        # Logging and Evaluation
        if i == 0 or (i + 1) % eval_interval == 0 or (i + 1) == n_iterations:
            num_empirical = min(args.num_empirical_loss, len(all_visited))
            l1, w_l1 = compute_empirical_distribution_error(env, all_visited[-num_empirical:])

            n_goals_found = sum([1 for v in goal_found_map.values() if v > 0])

            print(f"Step: {i}, Loss: {np.mean(losses[-100:]):.6f}, WM Loss: {np.mean(wm_losses[-100:]):.6f}")
            print(f"L1: {l1:.6f}, weighted L1: {w_l1:.6f}, goals: {n_goals_found}/{len(goal_found_map)}")

            if use_wandb:
                wandb.log(
                    {
                        "loss": np.mean(losses[-100:]),
                        "wm_loss": np.mean(wm_losses[-100:]),
                        "empirical_l1": l1,
                        "empirical_w_l1": w_l1,
                        "n_goals_found": n_goals_found,
                        "n_reward_calls": n_reward_calls,
                        "n_grad_steps": n_grad_steps,
                    },
                    step=i,
                )

            # Evaluation
            agent.eval()
            eval_visited = []
            pbar = tqdm(total=args.eval_num_empirical_loss, dynamic_ncols=True, desc="Eval")
            eval_n_sampled = 0
            while eval_n_sampled < args.eval_num_empirical_loss:
                bs = min(args.eval_batch_size, args.eval_num_empirical_loss - eval_n_sampled)
                _, _eval_visited = agent.sample_many(bs, eval=True)
                eval_visited += _eval_visited
                eval_n_sampled += bs
                pbar.update(bs)

            eval_l1, eval_w_l1 = compute_empirical_distribution_error(env, eval_visited)
            print(f"Eval: L1={eval_l1:.6f}, weighted L1={eval_w_l1:.6f}")

            if use_wandb:
                wandb.log({"eval_empirical_l1": eval_l1, "eval_empirical_w_l1": eval_w_l1}, step=i)

            if args.plot:
                plot_empirical_distribution(
                    env, eval_visited, label="empirical_density", logging_fn=wandb.log, step=i, vmax=VMAX
                )

            del eval_visited[:]
            gc.collect()
            agent.train()

    # Save model
    os.makedirs("pretrained", exist_ok=True)
    torch.save(
        {"agent": agent.model.state_dict(), "log_Z": agent.log_Z, "world_model": world_model.state_dict()},
        f"pretrained/dyna_decep_d{args.ndim}_H{args.horizon}_plan{args.n_planning_steps}.pt",
    )

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Environment
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--ndim", type=int, default=2)
    parser.add_argument("--beta", type=float, default=1.0)

    # Agent
    parser.add_argument("--learn_pb", action="store_true")
    parser.add_argument("--eps", type=float, default=0.0)
    parser.add_argument("--logit_temp", type=float, default=1.0)
    parser.add_argument("--n_hidden", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--wm_hidden", type=int, default=128)
    parser.add_argument("--wm_use_full_trajectory", action="store_true", 
                        help="Use full trajectory (padded to horizon) instead of just terminal state for world model")

    # Training
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_trajectories", type=int, default=int(1e6))
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr_logz", type=float, default=1e-1)
    parser.add_argument("--lr_wm", type=float, default=1e-3)
    parser.add_argument("--clip_grad_norm", type=float, default=1.0)
    parser.add_argument("--n_planning_steps", type=int, default=1)

    # Logging
    parser.add_argument("--logger", type=str, default="none", choices=["none", "wandb"])
    parser.add_argument("--n_logs", type=int, default=25)
    parser.add_argument("--num_empirical_loss", type=int, default=10000)
    parser.add_argument("--eval_num_empirical_loss", type=int, default=100000)
    parser.add_argument("--eval_batch_size", type=int, default=1000)
    parser.add_argument("--plot", action="store_true")

    # Device
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device_num", type=int, default=0)

    args = parser.parse_args()

    if args.plot:
        assert args.logger == "wandb", "plot option requires wandb logger"

    main(args)
