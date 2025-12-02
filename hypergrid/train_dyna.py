#!/usr/bin/env python
r"""
A version of GFlowNet training that implements Dyna-style training on the
HyperGrid environment.

Key features:
- World Model learning (predicting rewards from states)
- Dyna loop: Alternating between Real Experience (Env) and Planning (World Model)
- Based on TB loss
"""

import argparse
from typing import cast
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

from gfn.estimators import DiscretePolicyEstimator, Estimator
from gfn.gflownet import FMGFlowNet, TBGFlowNet
from gfn.gym import HyperGrid
from gfn.preprocessors import KHotPreprocessor
from gfn.samplers import Sampler
from gfn.states import DiscreteStates
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP, DiscreteUniform
from gfn.utils.training import validate


def get_exact_P_T(env: HyperGrid, gflownet: TBGFlowNet) -> torch.Tensor:
    r"""Evaluates the exact terminating state distribution P_T for HyperGrid."""
    if env.ndim != 2:
        raise ValueError("plotting is only supported for 2D environments")

    grid = env.all_states
    assert grid is not None, "all_states is not implemented in the environment"

    # Get the forward policy distribution for all states
    with torch.no_grad():
        # Handle both FM and other GFlowNet types
        policy: Estimator = cast(
            Estimator, gflownet.logF if isinstance(gflownet, FMGFlowNet) else gflownet.pf
        )

        estimator_outputs = policy(grid)
        dist = policy.to_probability_distribution(grid, estimator_outputs)
        probabilities = torch.exp(dist.logits)  # Get raw probabilities

    u = torch.ones(grid.batch_shape, device=grid.device)

    indices = env.all_indices()
    for index in indices[1:]:
        parents = [
            tuple(list(index[:i]) + [index[i] - 1] + list(index[i + 1 :]) + [i])
            for i in range(len(index))
            if index[i] > 0
        ]
        parents_tensor = torch.tensor(parents, device=grid.device)
        parents_indices = parents_tensor[:, :-1].long()  # All but last column for u
        action_indices = parents_tensor[:, -1].long()  # Last column for probabilities

        # Compute u values for parent states.
        parent_u_values = []
        for p in parents_indices:
            grid_idx = torch.all(grid.tensor == p, 1)  # index along flattened grid.
            parent_u_values.append(u[grid_idx])
        parent_u_values = torch.stack(parent_u_values)

        # Compute probabilities for parent transitions.
        parent_probs = []
        for p, a in zip(parents_indices, action_indices):
            grid_idx = torch.all(grid.tensor == p, 1)  # index along flattened grid.
            parent_probs.append(probabilities[grid_idx, a])
        parent_probs = torch.stack(parent_probs)

        u[indices.index(index)] = torch.sum(parent_u_values * parent_probs)

    return (u * probabilities[..., -1]).detach().cpu()


def plot_results(env, gflownet, l1_distances, validation_steps, it, args):
    # Create figure with 3 subplots with proper spacing
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 0.1, 1.2])

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    cax = fig.add_subplot(gs[2])  # Colorbar axis
    ax3 = fig.add_subplot(gs[3])

    # Get distributions and find global min/max for consistent color scaling
    true_dist = env.true_dist.reshape(args.height, args.height).cpu().numpy()
    learned_dist = (
        get_exact_P_T(env, gflownet).reshape(args.height, args.height).numpy()
    )

    # Ensure consistent orientation by transposing
    true_dist = true_dist.T
    learned_dist = learned_dist.T

    vmin = min(true_dist.min(), learned_dist.min())
    vmax = max(true_dist.max(), learned_dist.max())

    # True reward distribution
    im1 = ax1.imshow(
        true_dist,
        cmap="viridis",
        interpolation="none",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax1.set_title("True Distribution")

    # Learned reward distribution
    _ = ax2.imshow(
        learned_dist,
        cmap="viridis",
        interpolation="none",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax2.set_title("Learned Distribution")

    # Add colorbar in its own axis
    plt.colorbar(im1, cax=cax)

    # L1 distances over time
    ax3.plot(validation_steps, l1_distances)
    ax3.set_xlabel("States Visited")
    ax3.set_ylabel("L1 Distance")
    ax3.set_title("L1 Distance Evolution")
    ax3.set_yscale("log")  # Set log scale for y-axis

    plt.tight_layout()
    
    os.makedirs(f"plots_dyna_{args.ndim}d_{args.height}", exist_ok=True)
    plt.savefig(f"plots_dyna_{args.ndim}d_{args.height}/results_dyna_{args.ndim}d_{args.height}_iteration_{it}.png")
    plt.close()


class WorldModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) # Scalar reward
        )

    def forward(self, x):
        return self.net(x)


def main(args):
    from math import ceil
    set_seed(args.seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu"
    )
    
    # Calculate iterations from trajectories
    n_iterations = ceil(args.n_trajectories / args.batch_size)

    # Check if plotting is allowed.
    if args.plot:
        if args.wandb_project:
            raise ValueError("plot argument is incompatible with wandb_project")
        if args.ndim != 2:
            raise ValueError("plotting is only supported for 2D environments")

    # Initialize WandB.
    use_wandb = args.wandb_project != ""
    if use_wandb:
        import wandb
        run_name = f"train_dyna_ndim{args.ndim}_height{args.height}_plan{args.n_planning_steps}_seed{args.seed}"
        wandb.init(project="gfn-hypergrid-num", name=run_name, entity=args.wandb_entity)
        wandb.config.update(args)
        wandb.config.update({"script": "train_dyna", "loss_type": "TB"})

    # Setup the Environment.
    # env = HyperGrid(
    #     ndim=args.ndim,
    #     height=args.height,
    #     device=device,
    #     calculate_partition=True,
    #     store_all_states=True,
    # )

    env = HyperGrid(
        ndim=args.ndim,
        height=args.height,
        reward_fn_str="deceptive",
        device=device,
        calculate_partition=True,
        store_all_states=True,
    )
    preprocessor = KHotPreprocessor(height=env.height, ndim=env.ndim)

    # Build the GFlowNet.
    input_dim = (
        preprocessor.output_dim
        if preprocessor.output_dim is not None
        else env.state_shape[-1]
    )
    module_PF = MLP(
        input_dim=input_dim,
        output_dim=env.n_actions,
    )
    if not args.uniform_pb:
        module_PB = MLP(
            input_dim=input_dim,
            output_dim=env.n_actions - 1,
            trunk=module_PF.trunk,
        )
    else:
        module_PB = DiscreteUniform(output_dim=env.n_actions - 1)
    pf_estimator = DiscretePolicyEstimator(
        module_PF, env.n_actions, preprocessor=preprocessor, is_backward=False
    )
    pb_estimator = DiscretePolicyEstimator(
        module_PB, env.n_actions, preprocessor=preprocessor, is_backward=True
    )
    gflownet = TBGFlowNet(pf=pf_estimator, pb=pb_estimator, init_logZ=0.0)

    # Feed pf to the sampler.
    sampler = Sampler(estimator=pf_estimator)

    # Move the gflownet to the GPU.
    gflownet = gflownet.to(device)

    # World Model
    world_model = WorldModel(input_dim=input_dim).to(device)
    wm_optimizer = torch.optim.Adam(world_model.parameters(), lr=args.lr_wm)

    # Policy parameters have their own LR. Log Z gets dedicated learning rate
    optimizer = torch.optim.Adam(gflownet.pf_pb_parameters(), lr=args.lr)
    optimizer.add_param_group({"params": gflownet.logz_parameters(), "lr": args.lr_logz})

    validation_info = {"l1_dist": float("inf")}
    visited_terminating_states = env.states_from_batch_shape((0,))
    l1_distances, validation_steps = [], []
    modes_found = set()
    gradient_updates = 0  # Track total gradient updates for fair comparison

    for it in (pbar := tqdm(range(n_iterations), dynamic_ncols=True)):
        # --- Real Step ---
        real_trajs = sampler.sample_trajectories(
            env,
            n=args.batch_size,
            save_logprobs=False,
            save_estimator_outputs=False,
        )
        visited_terminating_states.extend(
            cast(DiscreteStates, real_trajs.terminating_states)
        )

        # Update GFN (Real)
        optimizer.zero_grad()
        loss_gfn = gflownet.loss(env, real_trajs, recalculate_all_logprobs=False)
        loss_gfn.backward()
        optimizer.step()

        # Update World Model
        wm_optimizer.zero_grad()
        states_tensor = preprocessor(real_trajs.terminating_states).float()
        pred_rewards = world_model(states_tensor).squeeze(-1)
        # Get true rewards from environment
        true_rewards = env.reward(real_trajs.terminating_states)
        loss_wm = nn.MSELoss()(pred_rewards, true_rewards)
        loss_wm.backward()
        wm_optimizer.step()
        gradient_updates += 1  # Real step

        # --- Planning Step ---
        if args.n_planning_steps > 0:
            for _ in range(args.n_planning_steps):
                # Sample from policy (Planning)
                plan_trajs = sampler.sample_trajectories(
                    env,
                    n=args.batch_size,
                    save_logprobs=False,
                    save_estimator_outputs=False,
                )
                
                # Predict rewards with World Model
                with torch.no_grad():
                    states_tensor = preprocessor(plan_trajs.terminating_states).float()
                    pred_rewards = world_model(states_tensor).squeeze(-1)
                
                # Overwrite rewards
                plan_trajs.rewards = pred_rewards
                
                # Update GFN (Planning)
                optimizer.zero_grad()
                loss_plan = gflownet.loss(env, plan_trajs, recalculate_all_logprobs=False)
                loss_plan.backward()
                optimizer.step()
                gradient_updates += 1  # Planning step

        # Validation and Plotting (at validation intervals AND final iteration)
        if it % args.validation_interval == 0 or it == n_iterations - 1:
            validation_info, _ = validate(
                env,
                gflownet,
                args.validation_samples,
                visited_terminating_states,
            )
            
            # Track modes discovered
            modes_found.update(env.modes_found(visited_terminating_states))
            n_modes_found = len(modes_found)
            
            l1_distances.append(validation_info["l1_dist"])
            validation_steps.append((it + 1) * args.batch_size)
            
            # Get log_partition value (could be tensor or float)
            log_partition = env.log_partition if hasattr(env, 'log_partition') else 0.0
            if isinstance(log_partition, torch.Tensor):
                log_partition = log_partition.item()
            
            if use_wandb:
                wandb.log(
                    {
                        "val/l1_dist": validation_info["l1_dist"],
                        "val/n_modes_found": n_modes_found,
                        "val/states_visited": (it + 1) * args.batch_size,
                        "val/log_partition": log_partition,
                    },
                    step=(it + 1),
                )
            print(f"Iter {it + 1}: L1 distance {validation_info['l1_dist']:.8f}, Modes found: {n_modes_found}")
            if args.plot:
                plot_results(env, gflownet, l1_distances, validation_steps, it, args)
        
        pbar.set_postfix({
            "loss": loss_gfn.item(),
            "wm_loss": loss_wm.item(),
            "modes": len(modes_found)
        })
        if use_wandb:
            wandb.log({
                "train/loss": loss_gfn.item(),
                "train/wm_loss": loss_wm.item(),
                "train/modes_discovered": len(modes_found),
                "train/logZ": gflownet.logZ.item(),
                "train/iteration": it + 1,
                "train/gradient_updates": gradient_updates,  # Total gradient updates
            }, step=(it + 1))

    if args.plot and (n_iterations % args.validation_interval != 0):
        plot_results(env, gflownet, l1_distances, validation_steps, it, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_cuda", action="store_true", help="Prevent CUDA usage")
    parser.add_argument(
        "--ndim", type=int, default=2, help="Number of dimensions in the environment"
    )
    parser.add_argument(
        "--height", type=int, default=8, help="Height of the environment"
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for the estimators' modules",
    )
    parser.add_argument(
        "--lr_logz",
        type=float,
        default=1e-1,
        help="Learning rate for the logZ parameter",
    )
    parser.add_argument(
        "--lr_wm",
        type=float,
        default=1e-3,
        help="Learning rate for the World Model",
    )
    parser.add_argument(
        "--uniform_pb", action="store_true", help="Use a uniform backward policy"
    )
    parser.add_argument(
        "--n_trajectories", type=int, default=int(1e6), help="Total number of trajectories to train on"
    )
    parser.add_argument(
        "--validation_interval", type=int, default=25, help="Validation interval"
    )
    parser.add_argument(
        "--validation_samples",
        type=int,
        default=10000,
        help="Number of validation samples to use to evaluate the probability mass function.",
    )
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument(
        "--n_planning_steps", type=int, default=1, help="Number of planning steps per real step"
    )
    parser.add_argument(
        "--plot", action="store_true", help="Plot the results at the end of training"
    )
    parser.add_argument(
        "--wandb_project", type=str, default="", help="WandB project name"
    )
    parser.add_argument(
        "--wandb_entity", type=str, default="", help="WandB entity name"
    )

    args = parser.parse_args()

    main(args)
