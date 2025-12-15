"""
Visualization trainer for comparing World Models A, B, C on small grid
Shows the learned value landscape at different training steps

Usage:
    python trainer_visual.py --n_train_steps 1000 --viz_steps "0,100,500,1000"
    
This script:
1. Trains three world models (A, B, C) on a small grid (n=2, horizon=8)
2. Visualizes the learned value landscape at specified steps
3. Creates comparison plots showing all three models side-by-side
4. Saves visualizations to the 'visualizations' directory

The visualizations show:
- True reward landscape
- Predicted value landscape for each model
- Error maps comparing predictions to true rewards
"""
import gc
import os
import sys
import copy

sys.path.append("..")
# Add path to hypergrid for world models
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "hypergrid"))

from typing import Callable, Dict, Optional, List, Tuple
import itertools

from tqdm import tqdm
import numpy as np
import torch
import matplotlib.pyplot as plt

torch.set_num_threads(1)
from torch.nn.utils.clip_grad import clip_grad_norm_
from torch.optim import Adam
import torch.nn as nn

from grid.buffer import TerminalStateBuffer
from grid.env import DeceptiveGridWorld
from grid.models import TBAgent
from grid.utils import seed_everything

# Import modular world models
from world_models_decep import create_world_model, BaseWorldModel


class DynaAgent:
    """Wrapper agent that adds Dyna-style planning to TB agents with modular world models"""
    def __init__(self, base_agent: TBAgent, world_model: BaseWorldModel):
        self.base_agent = base_agent
        self.world_model = world_model
        self.model = base_agent.model  # For optimizer compatibility
        
    def sample_many(self, batch_size: int, eval: bool = False, **kwargs):
        return self.base_agent.sample_many(batch_size, eval=eval, **kwargs)
    
    def learn_from(self, train_batch, **kwargs):
        return self.base_agent.learn_from(train_batch, **kwargs)
    
    def sample_planning_batch(self, batch_size: int):
        """Sample trajectories for imaginary planning using world model"""
        train_batch, visited = self.base_agent.sample_many(batch_size, eval=False)
        planning_batch = self.world_model.predict_for_planning(train_batch, None)
        return planning_batch, visited


def visualize_world_model_landscape(
    env: DeceptiveGridWorld,
    world_model: BaseWorldModel,
    model_name: str,
    step: int,
    save_dir: str = "visualizations"
):
    """
    Visualize the value landscape learned by a world model.
    For Models A, B, C, evaluate predictions on all terminal states.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Get all terminal states
    _, _, end_states, _ = env.get_true_density()
    
    # Convert states to observations
    all_obs = []
    all_states = []
    for state in end_states:
        obs = env.obs(state)
        all_obs.append(obs)
        all_states.append(tuple(state))
    
    # Batch all observations
    obs_batch = torch.stack([torch.tensor(obs, dtype=torch.float32) for obs in all_obs])
    obs_batch = obs_batch.to(world_model.device)
    
    # Get predictions from world model
    world_model.eval()
    with torch.no_grad():
        if model_name == "A":
            # Model A: R(s_T)
            pred_values = world_model.forward(obs_batch).cpu().numpy()
        elif model_name == "B":
            # Model B: V(s_T) - same as Model A for terminal states
            pred_values = world_model.forward(obs_batch).cpu().numpy()
        elif model_name == "C":
            # Model C: Q(s_T, stop_action)
            batch_size = len(obs_batch)
            stop_actions = torch.full((batch_size,), world_model.n_actions - 1, 
                                     device=world_model.device, dtype=torch.long)
            pred_values = world_model.forward(obs_batch, stop_actions).cpu().numpy()
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Clip values to be greater than 0
        pred_values = np.maximum(pred_values, 1e-8)
    
    world_model.train()
    
    # Get true rewards for comparison
    true_rewards = env.reward_func(end_states)
    
    # Reshape to grid for visualization (n=2, so 2D grid)
    horizon = env.horizon
    pred_map = np.zeros((horizon, horizon))
    true_map = np.zeros((horizon, horizon))
    
    for i, state in enumerate(end_states):
        x, y = state[0], state[1]
        pred_map[x, y] = pred_values[i]
        true_map[x, y] = true_rewards[i]
    
    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # True reward landscape
    im1 = axes[0].imshow(true_map, origin='lower', cmap='viridis', aspect='auto')
    axes[0].set_title('True Reward Landscape', fontsize=14)
    axes[0].set_xlabel('Dimension 1')
    axes[0].set_ylabel('Dimension 0')
    plt.colorbar(im1, ax=axes[0])
    
    # Predicted value landscape
    im2 = axes[1].imshow(pred_map, origin='lower', cmap='viridis', aspect='auto')
    axes[1].set_title(f'Model {model_name} Predicted Landscape (Step {step})', fontsize=14)
    axes[1].set_xlabel('Dimension 1')
    axes[1].set_ylabel('Dimension 0')
    plt.colorbar(im2, ax=axes[1])
    
    # Error map (absolute difference)
    error_map = np.abs(pred_map - true_map)
    im3 = axes[2].imshow(error_map, origin='lower', cmap='hot', aspect='auto')
    axes[2].set_title(f'Model {model_name} Error (|Pred - True|)', fontsize=14)
    axes[2].set_xlabel('Dimension 1')
    axes[2].set_ylabel('Dimension 0')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'model_{model_name}_step_{step:05d}.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Compute and return metrics
    mse = np.mean((pred_values - true_rewards) ** 2)
    mae = np.mean(np.abs(pred_values - true_rewards))
    
    return mse, mae, pred_map, true_map


def train_and_visualize(
    env: DeceptiveGridWorld,
    world_model_type: str,
    model_name: str,
    device: torch.device,
    n_train_steps: int = 1000,
    batch_size: int = 16,
    lr: float = 1e-3,
    viz_steps: List[int] = [0, 100, 500, 1000],
    save_dir: str = "visualizations"
):
    """
    Train a world model and visualize its learned landscape at specified steps.
    Returns the final model and checkpoints at visualization steps.
    """
    print(f"\n{'='*60}")
    print(f"Training Model {model_name} (World Model {world_model_type})")
    print(f"{'='*60}")
    
    # Create world model
    world_model = create_world_model(
        world_model_type,
        horizon=env.horizon,
        ndim=env.ndim,
        hidden_dim=64,
        n_layers=2,
        device=device,
    )
    
    # Create agent (needed for sampling trajectories)
    agent = TBAgent(
        envs=[DeceptiveGridWorld(horizon=env.horizon, ndim=env.ndim, beta=env.beta) for _ in range(batch_size)],
        horizon=env.horizon,
        ndim=env.ndim,
        eps=0.0,
        logit_temp=1.0,
        device=device,
        n_hidden=64,
        n_layers=2,
        learn_pb=False,
    )
    
    # Create Dyna agent
    dyna_agent = DynaAgent(agent, world_model)
    
    # Optimizers
    optimizer_agent = Adam([
        {"params": agent.model.parameters(), "lr": lr},
        {"params": [agent.log_Z], "lr": 1e-1}
    ])
    optimizer_wm = Adam(world_model.parameters(), lr=lr)
    
    # Metrics storage and checkpoints
    metrics_history = []
    checkpoints = {}  # {step: world_model_state_dict}
    
    # Initial visualization
    if 0 in viz_steps:
        mse, mae, _, _ = visualize_world_model_landscape(
            env, world_model, model_name, 0, save_dir
        )
        metrics_history.append({"step": 0, "mse": mse, "mae": mae})
        # Save checkpoint (copy state dict to CPU)
        checkpoints[0] = {k: v.cpu().clone() for k, v in world_model.state_dict().items()}
        print(f"Step 0: MSE={mse:.6f}, MAE={mae:.6f}")
    
    # Training loop
    for step in tqdm(range(1, n_train_steps + 1), desc=f"Training Model {model_name}"):
        # Sample real trajectories
        train_batch, _ = agent.sample_many(batch_size, eval=False)
        
        # Update agent
        loss_agent, _, _ = agent.learn_from(train_batch)
        optimizer_agent.zero_grad()
        loss_agent.backward()
        clip_grad_norm_(agent.parameters(), max_norm=1.0)
        optimizer_agent.step()
        
        # Update world model
        wm_loss = world_model.compute_loss(train_batch, env)
        optimizer_wm.zero_grad()
        wm_loss.backward()
        clip_grad_norm_(world_model.parameters(), max_norm=1.0)
        optimizer_wm.step()
        
        # Planning step (Dyna)
        for _ in range(2):
            planning_batch, _ = dyna_agent.sample_planning_batch(batch_size)
            plan_loss, _, _ = agent.learn_from(planning_batch)
            optimizer_agent.zero_grad()
            plan_loss.backward()
            clip_grad_norm_(agent.parameters(), max_norm=1.0)
            optimizer_agent.step()
        
        # Visualize and save checkpoint at specified steps
        if step in viz_steps:
            mse, mae, pred_map, true_map = visualize_world_model_landscape(
                env, world_model, model_name, step, save_dir
            )
            metrics_history.append({"step": step, "mse": mse, "mae": mae})
            # Save checkpoint (copy state dict to CPU)
            checkpoints[step] = {k: v.cpu().clone() for k, v in world_model.state_dict().items()}
            print(f"Step {step}: MSE={mse:.6f}, MAE={mae:.6f}, WM Loss={wm_loss.item():.6f}")
    
    return world_model, metrics_history, checkpoints


def create_comparison_plot(
    env: DeceptiveGridWorld,
    world_models: Dict[str, BaseWorldModel],
    step: int,
    save_dir: str = "visualizations"
):
    """
    Create a side-by-side comparison of all three models.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Get all terminal states
    _, _, end_states, _ = env.get_true_density()
    
    # Get true rewards
    true_rewards = env.reward_func(end_states)
    horizon = env.horizon
    true_map = np.zeros((horizon, horizon))
    for i, state in enumerate(end_states):
        x, y = state[0], state[1]
        true_map[x, y] = true_rewards[i]
    
    # Get predictions from all models
    pred_maps = {}
    for model_name, world_model in world_models.items():
        # Convert states to observations
        all_obs = [env.obs(state) for state in end_states]
        obs_batch = torch.stack([torch.tensor(obs, dtype=torch.float32) for obs in all_obs])
        obs_batch = obs_batch.to(world_model.device)
        
        world_model.eval()
        with torch.no_grad():
            if model_name == "C":
                batch_size = len(obs_batch)
                stop_actions = torch.full((batch_size,), world_model.n_actions - 1, 
                                         device=world_model.device, dtype=torch.long)
                pred_values = world_model.forward(obs_batch, stop_actions).cpu().numpy()
            else:
                pred_values = world_model.forward(obs_batch).cpu().numpy()
            
            # Clip values to be greater than 0
            pred_values = np.maximum(pred_values, 1e-8)
        
        world_model.train()
        
        # Reshape to grid
        pred_map = np.zeros((horizon, horizon))
        for i, state in enumerate(end_states):
            x, y = state[0], state[1]
            pred_map[x, y] = pred_values[i]
        
        pred_maps[model_name] = pred_map
    
    # Create comparison plot
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # Row 1: Predictions
    vmin = min([pred_maps[m].min() for m in pred_maps.values()])
    vmax = max([pred_maps[m].max() for m in pred_maps.values()])
    
    # True rewards
    im = axes[0, 0].imshow(true_map, origin='lower', cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
    axes[0, 0].set_title('True Rewards', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Dimension 1')
    axes[0, 0].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[0, 0])
    
    # Model A
    im = axes[0, 1].imshow(pred_maps["A"], origin='lower', cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
    axes[0, 1].set_title('Model A: R(s_T)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Dimension 1')
    axes[0, 1].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[0, 1])
    
    # Model B
    im = axes[0, 2].imshow(pred_maps["B"], origin='lower', cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
    axes[0, 2].set_title('Model B: V(s_T)', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Dimension 1')
    axes[0, 2].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[0, 2])
    
    # Model C
    im = axes[0, 3].imshow(pred_maps["C"], origin='lower', cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
    axes[0, 3].set_title('Model C: Q(s_T, stop)', fontsize=12, fontweight='bold')
    axes[0, 3].set_xlabel('Dimension 1')
    axes[0, 3].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[0, 3])
    
    # Row 2: Errors
    error_vmax = max([np.abs(pred_maps[m] - true_map).max() for m in pred_maps.keys()])
    
    # True (for alignment)
    axes[1, 0].axis('off')
    
    # Model A error
    error_A = np.abs(pred_maps["A"] - true_map)
    im = axes[1, 1].imshow(error_A, origin='lower', cmap='hot', aspect='auto', vmax=error_vmax)
    axes[1, 1].set_title(f'Model A Error\nMAE={error_A.mean():.4f}', fontsize=12)
    axes[1, 1].set_xlabel('Dimension 1')
    axes[1, 1].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[1, 1])
    
    # Model B error
    error_B = np.abs(pred_maps["B"] - true_map)
    im = axes[1, 2].imshow(error_B, origin='lower', cmap='hot', aspect='auto', vmax=error_vmax)
    axes[1, 2].set_title(f'Model B Error\nMAE={error_B.mean():.4f}', fontsize=12)
    axes[1, 2].set_xlabel('Dimension 1')
    axes[1, 2].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[1, 2])
    
    # Model C error
    error_C = np.abs(pred_maps["C"] - true_map)
    im = axes[1, 3].imshow(error_C, origin='lower', cmap='hot', aspect='auto', vmax=error_vmax)
    axes[1, 3].set_title(f'Model C Error\nMAE={error_C.mean():.4f}', fontsize=12)
    axes[1, 3].set_xlabel('Dimension 1')
    axes[1, 3].set_ylabel('Dimension 0')
    plt.colorbar(im, ax=axes[1, 3])
    
    plt.suptitle(f'World Model Comparison at Step {step}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'comparison_step_{step:05d}.png'), dpi=150, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualize world model landscapes")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--n_train_steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_dir", type=str, default="visualizations")
    parser.add_argument("--viz_steps", type=str, default="0,100,500,1000", 
                       help="Comma-separated list of steps to visualize")
    
    args = parser.parse_args()
    
    # Set seed
    seed_everything(args.seed)
    
    # Set device
    device = torch.device(args.device)
    
    # Create environment (n=2, horizon=8 for visualization)
    env = DeceptiveGridWorld(horizon=8, ndim=2, beta=1.0)
    env.get_true_density()
    
    # Parse visualization steps
    viz_steps = [int(s) for s in args.viz_steps.split(",")]
    
    print(f"Environment: n={env.ndim}, horizon={env.horizon}")
    print(f"Visualization steps: {viz_steps}")
    print(f"Save directory: {args.save_dir}")
    
    # Train and visualize each model
    world_models = {}
    all_metrics = {}
    all_checkpoints = {}
    
    for model_type, model_name in [("B", "B")]:
        world_model, metrics, checkpoints = train_and_visualize(
            env=env,
            world_model_type=model_type,
            model_name=model_name,
            device=device,
            n_train_steps=args.n_train_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            viz_steps=viz_steps,
            save_dir=args.save_dir,
        )
        world_models[model_name] = world_model
        all_metrics[model_name] = metrics
        all_checkpoints[model_name] = checkpoints
    
    # Create comparison plots at each visualization step
    print("\nCreating comparison plots...")
    for step in viz_steps:
        print(f"  Step {step}: Loading checkpoints and creating comparison...")
        # Load models from checkpoints
        models_at_step = {}
        for model_name in ["A", "B", "C"]:
            # Create a fresh model
            world_model = create_world_model(
                model_name,
                horizon=env.horizon,
                ndim=env.ndim,
                hidden_dim=64,
                n_layers=2,
                device=device,
            )
            # Load checkpoint (move tensors back to device)
            if step in all_checkpoints[model_name]:
                checkpoint = {k: v.to(device) for k, v in all_checkpoints[model_name][step].items()}
                world_model.load_state_dict(checkpoint)
            models_at_step[model_name] = world_model
        
        create_comparison_plot(env, models_at_step, step, args.save_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("Training Summary")
    print("="*60)
    for model_name, metrics in all_metrics.items():
        print(f"\nModel {model_name}:")
        for m in metrics:
            print(f"  Step {m['step']:5d}: MSE={m['mse']:.6f}, MAE={m['mae']:.6f}")
    
    print(f"\nVisualizations saved to: {args.save_dir}/")

