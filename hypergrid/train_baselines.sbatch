#!/bin/bash
#SBATCH --job-name=train_baslines_all_losses
#SBATCH --output=sbatch_logs/train_baslines_all_losses_%j.out
#SBATCH --error=sbatch_logs/train_baslines_all_losses_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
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
echo "python train_baselines.py"
python train_baseline.py --ndim 2 --height 64 --loss TB --wandb_project gfn-hypergrid
python train_baseline.py --ndim 2 --height 64 --loss SubTB --wandb_project gfn-hypergrid

python train_baseline.py --ndim 3 --height 64 --loss TB --wandb_project gfn-hypergrid
python train_baseline.py --ndim 3 --height 64 --loss SubTB --wandb_project gfn-hypergrid

python train_baseline.py --ndim 4 --height 32 --loss TB --wandb_project gfn-hypergrid
python train_baseline.py --ndim 4 --height 32 --loss SubTB --wandb_project gfn-hypergrid

python train_baseline.py --ndim 4 --height 64 --loss TB --wandb_project gfn-hypergrid
python train_baseline.py --ndim 4 --height 64 --loss SubTB --wandb_project gfn-hypergrid
echo "Finished at: $(date)"
