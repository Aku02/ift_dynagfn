#!/bin/bash
#SBATCH --job-name=test_500_aco_og
#SBATCH --output=test_500_aco_og_%j.out
#SBATCH --error=test_500_aco_og_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# -------------------------
# Environment Setup
# -------------------------
source /home/mila/k/karthika/working/gflownet/.env_gflownet

cd /home/mila/k/karthika/working/gfacs/cvrp_nls

echo "=== Job Info ==="
echo "SLURM_JOB_ID: $SLURM_JOB_ID"
echo "GPUs Allocated:"
nvidia-smi
echo "================="

# -------------------------
# Run Test
# -------------------------
echo "Starting test at: $(date)"

# python test_dyna.py 200 \
#     -p "/home/mila/k/karthika/working/gfacs/pretrained/cvrp_dyna/100/cvrp100_sd0_dyna/best.pt"
echo "Testing for 500 nodes trained with ACO OG benchmark"

# python test.py 500 -p "/home/mila/k/karthika/working/gfacs/pretrained/cvrp_nls/500/cvrp500_sd0/best.pt"
python test.py 1000 -p "/home/mila/k/karthika/working/gfacs/pretrained/cvrp_dyna_planning_3/1000/cvrp1000_sd0_dyna/best.pt" --disable_guided_exp
echo "Finished at: $(date)"
