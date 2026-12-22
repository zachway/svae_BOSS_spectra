#!/bin/bash
#SBATCH --partition=longjobs
#SBATCH --nodes=5
#SBATCH --ntasks=5
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=30:00:00
#SBATCH --array=0-11%6
#SBATCH --job-name=boss_sweep
#SBATCH --output=slurm-sweep-%A_%a.out

# ── Experiment configs (12 total: 3 architectures × 4 latent dims) ──────────
# Each index maps to one (arch, latent_dim) pair.
LATENT_DIMS=(  4   8  16  32   4   8  16  32   4   8  16  32 )
LAYER_CONFIGS=(
    "1024,256,64"   # arch_A d4
    "1024,256,64"   # arch_A d8
    "1024,256,64"   # arch_A d16
    "1024,256,64"   # arch_A d32
    "2048,512,64"   # arch_B d4
    "2048,512,64"   # arch_B d8
    "2048,512,64"   # arch_B d16
    "2048,512,64"   # arch_B d32
    "512,64"        # arch_C d4
    "512,64"        # arch_C d8
    "512,64"        # arch_C d16
    "512,64"        # arch_C d32
)
ARCH_NAMES=(
    arch_A arch_A arch_A arch_A
    arch_B arch_B arch_B arch_B
    arch_C arch_C arch_C arch_C
)

LATENT=${LATENT_DIMS[$SLURM_ARRAY_TASK_ID]}
LAYERS=${LAYER_CONFIGS[$SLURM_ARRAY_TASK_ID]}
ARCH=${ARCH_NAMES[$SLURM_ARRAY_TASK_ID]}
OUTPUT_DIREC="../models/BOSS_SWEEP_${ARCH}_d${LATENT}"

echo "Array task ${SLURM_ARRAY_TASK_ID}: arch=${ARCH}, latent_dim=${LATENT}, layers=${LAYERS}"
echo "Output: ${OUTPUT_DIREC}"

# ── Environment ──────────────────────────────────────────────────────────────
source /home/way/miniconda3/etc/profile.d/conda.sh
conda activate ae_mdwarf

CPUS_ON_NODE="${SLURM_CPUS_ON_NODE%%(*}"
if [ -z "$CPUS_ON_NODE" ]; then
    CPUS_ON_NODE=$(nproc)
fi

export OMP_NUM_THREADS="$CPUS_ON_NODE"
export MKL_NUM_THREADS="$CPUS_ON_NODE"
export OPENBLAS_NUM_THREADS="$CPUS_ON_NODE"
export VECLIB_MAXIMUM_THREADS="$CPUS_ON_NODE"
export NUMEXPR_NUM_THREADS="$CPUS_ON_NODE"
export TORCH_NUM_THREADS="$CPUS_ON_NODE"
export OMP_PLACES=threads

# Each array task gets its own master address/port so tasks don't collide
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((29500 + SLURM_ARRAY_TASK_ID))

echo "MASTER_ADDR=${MASTER_ADDR}  MASTER_PORT=${MASTER_PORT}"

# ── Launch ───────────────────────────────────────────────────────────────────
srun python -u -W ignore train_sweep.py \
    --latent_dim "$LATENT" \
    --layers "$LAYERS" \
    --output_direc "$OUTPUT_DIREC"
