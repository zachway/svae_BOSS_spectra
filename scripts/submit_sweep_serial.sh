#!/bin/bash
#SBATCH --partition=longjobs
#SBATCH --nodes=30
#SBATCH --ntasks=30
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=3-00:00:00
#SBATCH --job-name=boss_sweep_serial
#SBATCH --output=slurm-sweep-serial-%j.out

# ── Experiment configs (12 total: 3 architectures × 4 latent dims) ──────────
LATENT_DIMS=(  4   8  16  32   4   8  16  32   4   8  16  32 )
LAYER_CONFIGS=(
    "1024,256,64"
    "1024,256,64"
    "1024,256,64"
    "1024,256,64"
    "2048,512,64"
    "2048,512,64"
    "2048,512,64"
    "2048,512,64"
    "512,64"
    "512,64"
    "512,64"
    "512,64"
)
ARCH_NAMES=(
    arch_A arch_A arch_A arch_A
    arch_B arch_B arch_B arch_B
    arch_C arch_C arch_C arch_C
)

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

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)

# ── Output base: NFS has space, root filesystem is full ──────────────────────
MODELS_BASE="../models"

# ── Run experiments in series ────────────────────────────────────────────────
for i in "${!LATENT_DIMS[@]}"; do
    LATENT=${LATENT_DIMS[$i]}
    LAYERS=${LAYER_CONFIGS[$i]}
    ARCH=${ARCH_NAMES[$i]}
    OUTPUT_DIREC="${MODELS_BASE}/BOSS_SWEEP_${ARCH}_d${LATENT}"

    # increment port per experiment to avoid TIME_WAIT conflicts
    export MASTER_PORT=$((29500 + i))

    echo "========================================"
    echo "Experiment $((i+1))/12: arch=${ARCH}, latent_dim=${LATENT}, layers=${LAYERS}"
    echo "Output: ${OUTPUT_DIREC}"
    echo "========================================"

    srun python -u -W ignore train_sweep.py \
        --latent_dim "$LATENT" \
        --layers "$LAYERS" \
        --output_direc "$OUTPUT_DIREC" \
        --epochs 2000

    echo "Experiment $((i+1)) finished with exit code $?"
done

echo "All experiments complete."
