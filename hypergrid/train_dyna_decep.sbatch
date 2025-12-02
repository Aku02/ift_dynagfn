#!/bin/bash
#SBATCH --job-name=dyna_D
#SBATCH --output=sbatch_logs/dyna_D_%j.out
#SBATCH --error=sbatch_logs/dyna_D_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# -------------------------
# Environment Setup
# -------------------------
# Activate your environment
source /home/mila/k/karthika/working/torchgfn/gfn/bin/activate

cd /home/mila/k/karthika/working/gfacs/hypergrid
# Print diagnostic info
echo "=== Job Info ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "GPUs Allocated:"
nvidia-smi
echo "================="

# -------------------------
# Run Training
# -------------------------
echo "Starting training at: $(date)"
echo "python train_dyna_decep_better.py --world_model D --n_reward_calls 400000 --batch_size 2048 --logger wandb --plot"
# python train_dyna_decep.py --seed 0 --ndim 2 --horizon 256 --logger wandb --plot
python train_dyna_decep_better.py --world_model D --n_reward_calls 400000 --batch_size 2048 --logger wandb --plot
echo "Finished at: $(date)"
