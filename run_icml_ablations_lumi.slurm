#!/bin/bash
#SBATCH --job-name=icml_ru_abla
#SBATCH --account=project_465003516
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --mem=480G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/icml_ru_abla_%A_%a.out
#SBATCH --error=slurm_logs/icml_ru_abla_%A_%a.err

# Unified LUMI-G worker for ICML Comprehensive Ablation Campaigns
# (tau conservation gauge, DNSO NB beta under fixed & learned alpha, misspecified fixed alpha, scale & PCC loss)
# across balanced, mixed_depth, and replica_imbalance designs.
# Delegates execution identically to run_icml_coherent_main_lumi.slurm.

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
exec bash "${PROJECT_DIR}/run_icml_coherent_main_lumi.slurm"
