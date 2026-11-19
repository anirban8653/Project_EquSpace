#!/bin/bash
# Profile one LOBPCG run at 12 cells: Pardiso solves vs everything else.
# Usage: sbatch -w x9 job_profile.sh      (needs profile_lobpcg.py alongside)

#SBATCH -J lobpcg-prof
#SBATCH -o prof.%j.out
#SBATCH -e prof.%j.err
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --exclusive
#SBATCH -t 02:00:00

export OMP_NUM_THREADS=20
export MKL_NUM_THREADS=20
export OPENBLAS_NUM_THREADS=20
export OMP_PLACES=cores
export OMP_PROC_BIND=close

unset PYTHONPATH                  # a cluster module points it at another Python's packages
source /u0/anirban/miniconda3/etc/profile.d/conda.sh
conda activate base

# BLAS sanity check: library, threads, and a 4000x4000 matmul (expect ~0.2-0.4 s on 20 cores)
python3 - <<'PY'
import time, numpy as np
try:
    from threadpoolctl import threadpool_info
    for p in threadpool_info():
        print(f"BLAS pool: {p.get('internal_api')} {p.get('version')}, threads={p.get('num_threads')}")
except ImportError:
    print("threadpoolctl not installed")
a = np.random.rand(4000, 4000); a @ a
t = time.time(); a @ a; print(f"4000x4000 matmul: {time.time()-t:.2f} s")
PY
echo "Job $SLURM_JOB_ID on $(hostname): LOBPCG profile, $OMP_NUM_THREADS threads"

python3 -u profile_lobpcg.py
