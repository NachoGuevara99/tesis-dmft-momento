#!/bin/bash
#SBATCH --job-name=tesis-pytorch
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

cd "${SLURM_SUBMIT_DIR}" || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate tesis-pytorch
date
python -u "$@"
echo "exit code $?"
date
