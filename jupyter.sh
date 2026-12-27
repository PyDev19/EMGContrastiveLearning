#!/bin/bash
#SBATCH --job-name=jupyter
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=jupyter-%j.log

module load miniconda

conda init bash
source activate base
conda activate /groups/emeyers/.conda/envs/research/

jupyter server --no-browser --ip=$(hostname -f) --port=$((8000 + RANDOM % 1000))
