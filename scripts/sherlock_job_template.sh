#!/bin/bash
#SBATCH --job-name=kpms_job
#SBATCH --account=your_account_name  # Replace with your Stanford account
#SBATCH --partition=normal  # or gpu for GPU jobs
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1  # Only if using GPU partition
#SBATCH --mail-type=ALL
#SBATCH --mail-user=your_email@stanford.edu  # Replace with your email
#SBATCH --output=logs/kpms_%j.out
#SBATCH --error=logs/kpms_%j.err

# Load modules
module load python/3.9.0
module load cuda/11.8  # Only if using GPU

# Activate conda environment
source activate kpms_env

# Set up paths
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export OAK_PATH="/oak/stanford/groups/your_group/your_username"  # Replace with your Oak path

# Create necessary directories
mkdir -p logs
mkdir -p outputs
mkdir -p data/processed

# Run your key point motion sequencing script
python src/main.py --config config/sherlock_config.yaml --data_path $OAK_PATH/data --output_path outputs/

# Optional: sync results back to Oak
# rsync -av outputs/ $OAK_PATH/results/
