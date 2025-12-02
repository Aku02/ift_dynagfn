#!/bin/bash
#SBATCH --job-name=tsp_train_1000
#SBATCH --output=tsp_train_1000_%j.out
#SBATCH --error=tsp_train_1000_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G

# -------------------------
# Environment Setup
# -------------------------
# Activate your environment
source /home/mila/k/karthika/working/gflownet/.env_gflownet

cd /home/mila/k/karthika/working/gfacs/tsp_nls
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
echo "python train_dyna.py 1000"
python train_dyna.py 1000
# python train_dyna.py 500
echo "Finished at: $(date)"
