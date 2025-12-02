#!/usr/bin/env python
r"""
Hybrid TB+DB GFlowNet training on HyperGrid.

This script implements a hybrid loss combining Trajectory Balance (TB) and 
Detailed Balance (DB) losses, following the logic from cvrp_nls/train_dyna_plus.py
adapted for HyperGrid using torchgfn.

Example usage:
python train_hybrid_tb_db.py --ndim 2 --height 8 --wandb_project gfn-hypergrid
"""

import argparse
from typing import cast
import os

import matplotlib.pyplot as plt
import torch
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

from gfn.estimators import DiscretePolicyEstimator, Estimator, ScalarEstimator
from gfn.gflownet import (
    DBGFlowNet,
    GFlowNet,
    TBGFlowNet,
)
from gfn.gym import HyperGrid
from gfn.preprocessors import KHotPreprocessor
from gfn.states import DiscreteStates
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP, DiscreteUniform
from gfn.utils.training import validate


class HybridGFlowNet(GFlowNet):
    def __init__(self, pf, pb, logZ, logF, weight_tb=1.0, weight_db=1.0):
        super().__init__()
        self.pf = pf
        self.pb = pb
        self.logZ = logZ
        self.logF = logF
        self.tb_gfn = TBGFlowNet(pf, pb, logZ)
        self.db_gfn = DBGFlowNet(pf, pb, logF)
        self.weight_tb = weight_tb
        self.weight_db = weight_db

    def sample_trajectories(self, env, n, **kwargs):
        return self.tb_gfn.sample_trajectories(env, n, **kwargs)

    def loss(self, env, trajectories, recalculate_all_logprobs=False):
        # TB Loss
        loss_tb = self.tb_gfn.loss(env, trajectories, recalculate_all_logprobs=recalculate_all_logprobs)
        
        # DB Loss
        # Convert trajectories to transitions for DB
        transitions = self.db_gfn.to_training_samples(trajectories)
        loss_db = self.db_gfn.loss(env, transitions, recalculate_all_logprobs=recalculate_all_logprobs)
        
        return self.weight_tb * loss_tb + self.weight_db * loss_db

    def to_training_samples(self, trajectories):
        return trajectories
        
    def pf_pb_parameters(self):
        return list(self.pf.parameters()) + list(self.pb.parameters())

    def logz_parameters(self):
        # logZ is a Parameter object, not a module
        return [self.logZ]
        
    def logf_parameters(self):
        # logF is a module (ScalarEstimator)
        return list(self.logF.parameters())


def get_exact_P_T(env: HyperGrid, gflownet) -> torch.Tensor:
    r"""Evaluates the exact terminating state distribution P_T for HyperGrid."""
    if env.ndim != 2:
        raise ValueError("plotting is only supported for 2D environments")

    grid = env.all_states
    assert grid is not None, "all_states is not implemented in the environment"

    with torch.no_grad():
        policy: Estimator = gflownet.pf
        estimator_outputs = policy(grid)
        dist = policy.to_probability_distribution(grid, estimator_outputs)
        probabilities = torch.exp(dist.logits)

    u = torch.ones(grid.batch_shape, device=grid.device)

    indices = env.all_indices()
    for index in indices[1:]:
        parents = [
            tuple(list(index[:i]) + [index[i] - 1] + list(index[i + 1 :]) + [i])
            for i in range(len(index))
            if index[i] > 0
        ]
        parents_tensor = torch.tensor(parents, device=grid.device)
        parents_indices = parents_tensor[:, :-1].long()
        action_indices = parents_tensor[:, -1].long()

        parent_u_values = []
        for p in parents_indices:
            grid_idx = torch.all(grid.tensor == p, 1)
            parent_u_values.append(u[grid_idx])
        parent_u_values = torch.stack(parent_u_values)

        parent_probs = []
        for p, a in zip(parents_indices, action_indices):
            grid_idx = torch.all(grid.tensor == p, 1)
            parent_probs.append(probabilities[grid_idx, a])
        parent_probs = torch.stack(parent_probs)

        u[indices.index(index)] = torch.sum(parent_u_values * parent_probs)

    return (u * probabilities[..., -1]).detach().cpu()


def plot_results(env, gflownet, l1_distances, validation_steps, it, args):
    fig = plt.figure(figsize=(15, 5))
    gs = GridSpec(1, 4, width_ratios=[1, 1, 0.1, 1.2])

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    cax = fig.add_subplot(gs[2])
    ax3 = fig.add_subplot(gs[3])

    true_dist = env.true_dist.reshape(args.height, args.height).cpu().numpy()
    learned_dist = (
        get_exact_P_T(env, gflownet).reshape(args.height, args.height).numpy()
    )

    true_dist = true_dist.T
    learned_dist = learned_dist.T

    vmin = min(true_dist.min(), learned_dist.min())
    vmax = max(true_dist.max(), learned_dist.max())

    im1 = ax1.imshow(
        true_dist,
        cmap="viridis",
        interpolation="none",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax1.set_title("True Distribution")

    _ = ax2.imshow(
        learned_dist,
        cmap="viridis",
        interpolation="none",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )
    ax2.set_title("Learned Distribution")

    plt.colorbar(im1, cax=cax)

    ax3.plot(validation_steps, l1_distances)
    ax3.set_xlabel("States Visited")
    ax3.set_ylabel("L1 Distance")
    ax3.set_title("L1 Distance Evolution")
    ax3.set_yscale("log")

    plt.tight_layout()
    
    os.makedirs(f"plots_hybrid_{args.ndim}d_{args.height}", exist_ok=True)
    plt.savefig(f"plots_hybrid_{args.ndim}d_{args.height}/results_hybrid_{args.ndim}d_{args.height}_iteration_{it}.png")
    plt.close()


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
        run_name = f"train_hybrid_ndim{args.ndim}_height{args.height}_seed{args.seed}"
        wandb.init(project="gfn-hypergrid-num", name=run_name, entity=args.wandb_entity)
        wandb.config.update(args)
        wandb.config.update({"script": "train_hybrid_tb_db", "loss_type": "Hybrid_TB_DB"})

    # Setup the Environment.
    env = HyperGrid(
        ndim=args.ndim,
        height=args.height,
        device=device,
        calculate_partition=True,
        store_all_states=True,
    )
    preprocessor = KHotPreprocessor(height=env.height, ndim=env.ndim)

    # Build the GFlowNet
    input_dim = (
        preprocessor.output_dim
        if preprocessor.output_dim is not None
        else env.state_shape[-1]
    )
    
    # Forward policy
    module_PF = MLP(
        input_dim=input_dim,
        output_dim=env.n_actions,
        hidden_dim=args.hidden_dim,
        n_hidden_layers=args.n_hidden,
    )
    
    # Backward policy
    if not args.uniform_pb:
        module_PB = MLP(
            input_dim=input_dim,
            output_dim=env.n_actions - 1,
            hidden_dim=args.hidden_dim,
            n_hidden_layers=args.n_hidden,
            trunk=module_PF.trunk if args.tied else None,
        )
    else:
        module_PB = DiscreteUniform(output_dim=env.n_actions - 1)
    
    pf_estimator = DiscretePolicyEstimator(
        module_PF, env.n_actions, preprocessor=preprocessor, is_backward=False
    )
    pb_estimator = DiscretePolicyEstimator(
        module_PB, env.n_actions, preprocessor=preprocessor, is_backward=True
    )
    
    # LogF estimator (for DB)
    module_logF = MLP(
        input_dim=input_dim,
        output_dim=1,
        hidden_dim=args.hidden_dim,
        n_hidden_layers=args.n_hidden,
        trunk=module_PF.trunk if args.tied else None,
    )
    logF_estimator = ScalarEstimator(module=module_logF, preprocessor=preprocessor)
    
    # LogZ parameter (for TB) - handled inside TBGFlowNet usually but we need to pass it
    # TBGFlowNet creates it if not passed, but we want to manage it.
    # Actually TBGFlowNet init_logZ creates a parameter.
    # We can let TBGFlowNet create it and then access it.
    # But HybridGFlowNet needs to know about it.
    
    # Let's instantiate HybridGFlowNet which instantiates TB and DB internally
    # But we need to pass estimators.
    
    # We need a logZ parameter.
    # We can use a dummy TBGFlowNet to create it or just create it manually.
    # Let's create it manually to be safe and pass it.
    # Actually TBGFlowNet constructor takes `init_logZ` (float) OR `logZ` (parameter/estimator)?
    # Checking torchgfn source (assumed): TBGFlowNet(pf, pb, logZ=None, init_logZ=0.0)
    
    # We will let TBGFlowNet create logZ, then we extract it.
    # Wait, we need to pass the SAME logZ to our Hybrid class if we want to track it easily,
    # but Hybrid class takes logZ as arg in my design.
    
    # Let's modify HybridGFlowNet init to handle logZ creation if needed.
    # Or just create a TBGFlowNet first, get its logZ, then create DBGFlowNet.
    
    tb_gfn = TBGFlowNet(pf=pf_estimator, pb=pb_estimator, init_logZ=0.0)
    logZ = tb_gfn.logZ # This is the parameter
    
    gflownet = HybridGFlowNet(
        pf=pf_estimator, 
        pb=pb_estimator, 
        logZ=logZ, 
        logF=logF_estimator,
        weight_tb=args.weight_tb,
        weight_db=args.weight_db
    )

    # Move to device
    gflownet = gflownet.to(device)

    # Optimizer
    # We need to optimize PF, PB, logZ, logF
    # PF, PB are in gflownet.pf_pb_parameters()
    # logZ is in gflownet.logz_parameters()
    # logF is in gflownet.logf_parameters()
    
    optimizer = torch.optim.Adam(gflownet.pf_pb_parameters(), lr=args.lr)
    optimizer.add_param_group({"params": gflownet.logz_parameters(), "lr": args.lr_logz})
    optimizer.add_param_group({"params": gflownet.logf_parameters(), "lr": args.lr}) # Use main LR for logF

    validation_info = {"l1_dist": float("inf")}
    visited_terminating_states = env.states_from_batch_shape((0,))
    l1_distances, validation_steps = [], []
    modes_found = set()
    gradient_updates = 0

    for it in (pbar := tqdm(range(n_iterations), dynamic_ncols=True)):
        # Sample trajectories
        trajectories = gflownet.sample_trajectories(
            env,
            n=args.batch_size,
            save_logprobs=False,
            save_estimator_outputs=False,
        )
        visited_terminating_states.extend(
            cast(DiscreteStates, trajectories.terminating_states)
        )

        # Update GFN
        optimizer.zero_grad()
        loss = gflownet.loss(env, trajectories, recalculate_all_logprobs=False)
        loss.backward()
        optimizer.step()
        gradient_updates += 1

        # Validation and Plotting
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
            
            # Get log_partition value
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
        
        # Log training metrics
        pbar.set_postfix({
            "loss": loss.item(),
            "modes": len(modes_found)
        })
        if use_wandb:
            log_dict = {
                "train/loss": loss.item(),
                "train/modes_discovered": len(modes_found),
                "train/iteration": it + 1,
                "train/gradient_updates": gradient_updates,
                "train/logZ": gflownet.logZ.item(),
            }
            wandb.log(log_dict, step=(it + 1))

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
        help="Learning rate for the logZ parameter (TB loss only)",
    )
    parser.add_argument(
        "--uniform_pb", action="store_true", help="Use a uniform backward policy"
    )
    parser.add_argument(
        "--tied", action="store_true", help="Tie the parameters of PF, PB, and logF"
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
        default=100000,
        help="Number of validation samples to use to evaluate the probability mass function.",
    )
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument(
        "--hidden_dim", type=int, default=256, help="Hidden dimension of MLPs"
    )
    parser.add_argument(
        "--n_hidden", type=int, default=2, help="Number of hidden layers in MLPs"
    )
    parser.add_argument(
        "--weight_tb", type=float, default=1.0, help="Weight for TB loss"
    )
    parser.add_argument(
        "--weight_db", type=float, default=1.0, help="Weight for DB loss"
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
