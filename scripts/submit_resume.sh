#!/bin/bash
#SBATCH --partition=normal
#SBATCH --nodes=30
#SBATCH --ntasks=30
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32

echo Activating environment
source /home/way/miniconda3/etc/profile.d/conda.sh
conda activate ae_mdwarf

echo Determining CPU allocation
CPUS_ON_NODE="${SLURM_CPUS_ON_NODE%%(*}"
if [ -z "$CPUS_ON_NODE" ]; then
    CPUS_ON_NODE=$(nproc)
fi

echo "Setting up OpenMP / thread pools for ${CPUS_ON_NODE} CPUs on node"
export OMP_NUM_THREADS="$CPUS_ON_NODE"
export MKL_NUM_THREADS="$CPUS_ON_NODE"
export OPENBLAS_NUM_THREADS="$CPUS_ON_NODE"
export VECLIB_MAXIMUM_THREADS="$CPUS_ON_NODE"
export NUMEXPR_NUM_THREADS="$CPUS_ON_NODE"
export TORCH_NUM_THREADS="$CPUS_ON_NODE"
export OMP_PLACES=threads

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=29500

# Find the latest checkpoint automatically
CHECKPOINT_BASE="../models/BOSS_MODEL_v2/checkpoints"
LATEST_CHECKPOINT=$(ls -d ${CHECKPOINT_BASE}/epoch_* 2>/dev/null | sort -V | tail -n1)

if [ -z "$LATEST_CHECKPOINT" ]; then
    echo "ERROR: No checkpoints found in ${CHECKPOINT_BASE}"
    exit 1
fi

echo "Resuming from checkpoint: ${LATEST_CHECKPOINT}"

echo Running python
srun python -u -W ignore train_normed_BOSS.py --resume "$LATEST_CHECKPOINT"
