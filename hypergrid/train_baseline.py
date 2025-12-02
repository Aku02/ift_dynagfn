#!/usr/bin/env python
r"""
Baseline GFlowNet training on HyperGrid with support for multiple loss types.

Supports TB, DB, SubTB, and ModifiedDB losses for fair comparison.

Example usage:
python train_baseline.py --ndim 2 --height 8 --loss TB --wandb_project gfn-hypergrid
python train_baseline.py --ndim 4 --height 8 --loss DB --wandb_project gfn-hypergrid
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
    FMGFlowNet,
    ModifiedDBGFlowNet,
    SubTBGFlowNet,
    TBGFlowNet,
)
from gfn.gym import HyperGrid
from gfn.preprocessors import KHotPreprocessor
from gfn.states import DiscreteStates
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP, DiscreteUniform
from gfn.utils.training import validate


def get_exact_P_T(env: HyperGrid, gflownet) -> torch.Tensor:
    r"""Evaluates the exact terminating state distribution P_T for HyperGrid."""
    if env.ndim != 2:
        raise ValueError("plotting is only supported for 2D environments")

    grid = env.all_states
    assert grid is not None, "all_states is not implemented in the environment"

    with torch.no_grad():
        policy: Estimator = cast(
            Estimator, gflownet.logF if isinstance(gflownet, FMGFlowNet) else gflownet.pf
        )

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
    
    os.makedirs(f"plots_baseline_{args.loss}_{args.ndim}d_{args.height}", exist_ok=True)
    plt.savefig(f"plots_baseline_{args.loss}_{args.ndim}d_{args.height}/results_baseline_{args.loss}_{args.ndim}d_{args.height}_iteration_{it}.png")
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
        run_name = f"train_baseline_{args.loss}_ndim{args.ndim}_height{args.height}_seed{args.seed}"
        wandb.init(project="gfn-hypergrid-num", name=run_name, entity=args.wandb_entity)
        wandb.config.update(args)
        wandb.config.update({"script": "train_baseline", "loss_type": args.loss})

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

    # Build the GFlowNet based on loss type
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
    
    # Create GFlowNet based on loss type
    if args.loss == "TB":
        gflownet = TBGFlowNet(pf=pf_estimator, pb=pb_estimator, init_logZ=0.0)
    elif args.loss == "ModifiedDB":
        gflownet = ModifiedDBGFlowNet(pf_estimator, pb_estimator)
    elif args.loss in ["DB", "SubTB"]:
        # Need logF estimator
        module_logF = MLP(
            input_dim=input_dim,
            output_dim=1,
            hidden_dim=args.hidden_dim,
            n_hidden_layers=args.n_hidden,
            trunk=module_PF.trunk if args.tied else None,
        )
        logF_estimator = ScalarEstimator(module=module_logF, preprocessor=preprocessor)
        
        if args.loss == "DB":
            gflownet = DBGFlowNet(pf=pf_estimator, pb=pb_estimator, logF=logF_estimator)
        else:  # SubTB
            gflownet = SubTBGFlowNet(
                pf=pf_estimator,
                pb=pb_estimator,
                logF=logF_estimator,
                weighting=args.subTB_weighting,
                lamda=args.subTB_lambda,
            )
    else:
        raise ValueError(f"Unsupported loss type: {args.loss}")

    # Move to device
    gflownet = gflownet.to(device)

    # Optimizer
    if args.loss == "TB":
        optimizer = torch.optim.Adam(gflownet.pf_pb_parameters(), lr=args.lr)
        optimizer.add_param_group({"params": gflownet.logz_parameters(), "lr": args.lr_logz})
    else:
        optimizer = torch.optim.Adam(gflownet.parameters(), lr=args.lr)

    validation_info = {"l1_dist": float("inf")}
    visited_terminating_states = env.states_from_batch_shape((0,))
    l1_distances, validation_steps = [], []
    modes_found = set()
    gradient_updates = 0  # Track total gradient updates for fair comparison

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
            }
            # Add logZ if available (TB loss)
            if hasattr(gflownet, 'logZ'):
                log_dict["train/logZ"] = gflownet.logZ.item()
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
        "--loss",
        type=str,
        choices=["TB", "DB", "SubTB", "ModifiedDB"],
        default="TB",
        help="Loss function to use",
    )
    parser.add_argument(
        "--subTB_weighting",
        type=str,
        default="geometric_within",
        help="Weighting scheme for SubTB loss",
    )
    parser.add_argument(
        "--subTB_lambda",
        type=float,
        default=0.9,
        help="Lambda parameter for SubTB loss",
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
