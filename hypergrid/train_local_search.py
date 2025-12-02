#!/usr/bin/env python
r"""
A version of GFlowNet training that implements local search sampling strategies on the
HyperGrid environment. This demonstrates how to use more sophisticated sampling
approaches like local search and Metropolis-Hastings.

Example usage:
python train_local_search.py --ndim 2 --height 8 --n_local_search_loops 2 \
    --back_ratio 0.5 --use_metropolis_hastings

Key features:
- Implements local search sampling
- Configurable number of local search loops
- Adjustable backward step ratio
- Optional Metropolis-Hastings acceptance criterion
- Tracks modes discovered for evaluation
- Based on TB loss
"""

import argparse
import os
from typing import cast

import matplotlib.pyplot as plt
import torch
from matplotlib.gridspec import GridSpec
from tqdm import tqdm

from gfn.estimators import DiscretePolicyEstimator, Estimator
from gfn.gflownet import FMGFlowNet, TBGFlowNet
from gfn.gym import HyperGrid
from gfn.preprocessors import KHotPreprocessor
from gfn.samplers import LocalSearchSampler
from gfn.states import DiscreteStates
from gfn.utils.common import set_seed
from gfn.utils.modules import MLP, DiscreteUniform
from gfn.utils.training import validate


def get_exact_P_T(env: HyperGrid, gflownet: TBGFlowNet) -> torch.Tensor:
    r"""Evaluates the exact terminating state distribution P_T for HyperGrid.

    For each state s', the terminating state probability is computed as:

    .. math::
        P_T(s') = u(s') P_F(s_f | s')

    where u(s') satisfies the recursion:

    .. math::
        u(s') = \sum_{s \in \text{Par}(s')} u(s) P_F(s' | s)

    with the base case u(s_0) = 1.

    Args:
        env: The HyperGrid environment
        gflownet: The GFlowNet model

    Returns:
        The exact terminating state distribution as a tensor
    """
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
    
    os.makedirs(f"plots_local_search_{args.ndim}d_{args.height}", exist_ok=True)
    plt.savefig(f"plots_local_search_{args.ndim}d_{args.height}/results_local_search_{args.ndim}d_{args.height}_iteration_{it}.png")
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
        run_name = f"train_local_search_ndim{args.ndim}_height{args.height}_seed{args.seed}_loops{args.n_local_search_loops}"
        wandb.init(project="gfn-hypergrid-num", name=run_name, entity=args.wandb_entity)
        wandb.config.update(args)
        wandb.config.update({"script": "train_local_search", "loss_type": "TB"})

    # Setup the Environment.
    env = HyperGrid(
        ndim=args.ndim,
        height=args.height,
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
    sampler = LocalSearchSampler(pf_estimator=pf_estimator, pb_estimator=pb_estimator)

    # Move the gflownet to the GPU.
    gflownet = gflownet.to(device)

    # Policy parameters have their own LR. Log Z gets dedicated learning rate
    # (typically higher).
    optimizer = torch.optim.Adam(gflownet.pf_pb_parameters(), lr=args.lr)
    optimizer.add_param_group({"params": gflownet.logz_parameters(), "lr": args.lr_logz})

    validation_info = {"l1_dist": float("inf")}
    visited_terminating_states = env.states_from_batch_shape((0,))
    l1_distances, validation_steps = [], []
    modes_found = set()
    gradient_updates = 0  # Track total gradient updates for fair comparison

    for it in (pbar := tqdm(range(n_iterations), dynamic_ncols=True)):
        trajectories = sampler.sample_trajectories(
            env,
            n=(args.batch_size // args.n_local_search_loops),
            save_logprobs=False,
            save_estimator_outputs=False,
            epsilon=args.epsilon,
            n_local_search_loops=args.n_local_search_loops,
            back_ratio=args.back_ratio,
            use_metropolis_hastings=args.use_metropolis_hastings,
        )
        visited_terminating_states.extend(
            cast(DiscreteStates, trajectories.terminating_states)
        )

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
        
        pbar.set_postfix({"loss": loss.item(), "modes": len(modes_found)})
        if use_wandb:
            wandb.log({
                "train/loss": loss.item(),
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
        "--ndim", type=int, default=4, help="Number of dimensions in the environment"
    )
    parser.add_argument(
        "--height", type=int, default=16, help="Height of the environment"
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
        default=100000,
        help="Number of validation samples to use to evaluate the probability mass function.",
    )
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size")
    parser.add_argument(
        "--epsilon", type=float, default=0.1, help="Epsilon for the sampler"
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

    # Local search parameters.
    parser.add_argument(
        "--n_local_search_loops",
        type=int,
        default=2,
        help="Number of local search loops",
    )
    parser.add_argument(
        "--back_ratio",
        type=float,
        default=0.5,
        help="The ratio of the number of backward steps to the length of the trajectory",
    )
    parser.add_argument(
        "--use_metropolis_hastings",
        action="store_true",
        help="Use Metropolis-Hastings acceptance criterion",
    )

    args = parser.parse_args()

    main(args)
