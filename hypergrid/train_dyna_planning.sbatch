#!/bin/bash
#SBATCH --job-name=train_dyna_hypergrid_planning
#SBATCH --output=sbatch_logs/train_dyna_hypergrid_planning_%j.out
#SBATCH --error=sbatch_logs/train_dyna_hypergrid_planning_%j.err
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
echo "python train_dyna.py"
python train_dyna.py --ndim 3 --height 64 --wandb_project gfn-hypergrid --n_planning_steps 3
python train_dyna.py --ndim 3 --height 64 --wandb_project gfn-hypergrid --n_planning_steps 5
python train_dyna.py --ndim 3 --height 64 --wandb_project gfn-hypergrid --n_planning_steps 10
echo "Finished at: $(date)"
