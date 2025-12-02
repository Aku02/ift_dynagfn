#!/usr/bin/env python
"""
Benchmark runner for all Dyna world models on DeceptiveGridWorld.

This script runs all 4 world model types (A, B, C, D) with the same configuration
to enable fair comparison. Uses reward call budget instead of env steps.
"""

import subprocess
import sys
import argparse
from pathlib import Path


def run_experiment(world_model: str, args: argparse.Namespace):
    """Run a single experiment with specified world model"""
    cmd = [
        sys.executable,
        "train_dyna_plus.py",
        "--world_model", world_model,
        "--horizon", str(args.horizon),
        "--ndim", str(args.ndim),
        "--beta", str(args.beta),
        "--seed", str(args.seed),
        "--n_reward_calls", str(args.n_reward_calls),
        "--batch_size", str(args.batch_size),
        "--n_planning_steps", str(args.n_planning_steps),
        "--lr", str(args.lr),
        "--tb_z_lr", str(args.tb_z_lr),
        "--lr_wm", str(args.lr_wm),
        "--wm_hidden", str(args.wm_hidden),
        "--wm_layers", str(args.wm_layers),
        "--n_hidden", str(args.n_hidden),
        "--n_layers", str(args.n_layers),
        "--clip_grad_norm", str(args.clip_grad_norm),
        "--n_logs", str(args.n_logs),
        "--num_empirical_loss", str(args.num_empirical_loss),
        "--eval_num_empirical_loss", str(args.eval_num_empirical_loss),
        "--eval_batch_size", str(args.eval_batch_size),
    ]
    
    if args.logger == "wandb":
        cmd.extend(["--logger", "wandb"])
    if args.learn_pb:
        cmd.append("--learn_pb")
    if args.plot:
        cmd.append("--plot")
    if args.device:
        cmd.extend(["--device", args.device])
    if args.device_num:
        cmd.extend(["--device_num", str(args.device_num)])
    
    print(f"\n{'='*80}")
    model_names = {
        "A": "Terminal Reward",
        "B": "Partial-State Reward",
        "C": "Q-Value",
        "D": "Flow"
    }
    print(f"Running Model {world_model}: {model_names[world_model]}")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*80}\n")
    
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Benchmark all Dyna world models on DeceptiveGridWorld")
    
    # Common arguments
    parser.add_argument("--horizon", type=int, default=8, help="Horizon")
    parser.add_argument("--ndim", type=int, default=2, help="Number of dimensions")
    parser.add_argument("--beta", type=float, default=1.0, help="Beta parameter")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--n_reward_calls", type=int, default=384000, help="Reward call budget")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--n_planning_steps", type=int, default=1, help="Planning steps per real step")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--tb_z_lr", type=float, default=1e-1, help="LogZ learning rate")
    parser.add_argument("--lr_wm", type=float, default=1e-3, help="World model learning rate")
    parser.add_argument("--wm_hidden", type=int, default=128, help="World model hidden dim")
    parser.add_argument("--wm_layers", type=int, default=2, help="World model layers")
    parser.add_argument("--n_hidden", type=int, default=256, help="Agent hidden dim")
    parser.add_argument("--n_layers", type=int, default=2, help="Agent layers")
    parser.add_argument("--clip_grad_norm", type=float, default=1.0, help="Gradient clipping")
    parser.add_argument("--n_logs", type=int, default=25, help="Number of log intervals")
    parser.add_argument("--num_empirical_loss", type=int, default=10000, help="Num empirical for loss")
    parser.add_argument("--eval_num_empirical_loss", type=int, default=100000, help="Num empirical for eval")
    parser.add_argument("--eval_batch_size", type=int, default=1000, help="Eval batch size")
    parser.add_argument("--logger", type=str, default="none", choices=["none", "wandb"], help="Logger")
    parser.add_argument("--learn_pb", action="store_true", help="Learn backward policy")
    parser.add_argument("--plot", action="store_true", help="Generate plots")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--device_num", type=int, default=0, help="Device number")
    
    # Which models to run
    parser.add_argument("--models", type=str, nargs="+", default=["A", "B", "C", "D"],
                       choices=["A", "B", "C", "D"],
                       help="Which models to run (default: all)")
    
    args = parser.parse_args()
    
    print(f"\n{'='*80}")
    print(f"Benchmarking Dyna World Models on DeceptiveGridWorld")
    print(f"{'='*80}")
    print(f"Configuration:")
    print(f"  Horizon: {args.horizon}")
    print(f"  Dimensions: {args.ndim}D")
    print(f"  Beta: {args.beta}")
    print(f"  Reward Call Budget: {args.n_reward_calls}")
    print(f"  Batch Size: {args.batch_size}")
    print(f"  Planning Steps: {args.n_planning_steps}")
    print(f"  Models to run: {', '.join(args.models)}")
    print(f"{'='*80}\n")
    
    results = {}
    for model in args.models:
        success = run_experiment(model, args)
        results[model] = success
        if not success:
            print(f"\n⚠️  Model {model} failed!")
        else:
            print(f"\n✅ Model {model} completed successfully!")
    
    # Summary
    print(f"\n{'='*80}")
    print(f"Benchmark Summary")
    print(f"{'='*80}")
    model_names = {
        "A": "Terminal Reward",
        "B": "Partial-State Reward",
        "C": "Q-Value",
        "D": "Flow"
    }
    for model, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"  Model {model} ({model_names[model]}): {status}")
    print(f"{'='*80}\n")
    
    # Exit with error if any failed
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
