#!/bin/bash
#SBATCH --job-name=train_hybrid_tb_db
#SBATCH --output=sbatch_logs/train_hybrid_tb_db_%j.out
#SBATCH --error=sbatch_logs/train_hybrid_tb_db_%j.err
#SBATCH --time=24:00:00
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
echo "python train_hybrid_tb_db.py"
python train_hybrid_tb_db.py --ndim 2 --height 64 --wandb_project gfn-hypergrid
python train_hybrid_tb_db.py --ndim 3 --height 64 --wandb_project gfn-hypergrid
python train_hybrid_tb_db.py --ndim 4 --height 32 --wandb_project gfn-hypergrid
python train_hybrid_tb_db.py --ndim 4 --height 64 --wandb_project gfn-hypergrid
echo "Finished at: $(date)"
