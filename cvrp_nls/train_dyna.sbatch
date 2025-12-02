#!/bin/bash
#SBATCH --job-name=dyna_train_200
#SBATCH --output=dyna_train_200_%j.out
#SBATCH --error=dyna_train_200_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# -------------------------
# Environment Setup
# -------------------------
# Activate your environment
source /home/mila/k/karthika/working/gflownet/.env_gflownet

cd /home/mila/k/karthika/working/gfacs/cvrp_nls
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
echo "python train_dyna.py 200"
python train_dyna.py 200
# python train_dyna_plus.py 200
echo "Finished at: $(date)"
