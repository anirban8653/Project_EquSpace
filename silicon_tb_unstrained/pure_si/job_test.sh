#!/bin/bash
# Pardiso threading test at 12 cells: factorization + 28-RHS solve with
# parallel_factorization / parallel_solve on and off.
# Usage: sbatch -w x9 job_test.sh      (needs pardiso_threads_test.py alongside)

#SBATCH -J pardiso-test
#SBATCH -o test.%j.out
#SBATCH -e test.%j.err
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
echo "Job $SLURM_JOB_ID on $(hostname): Pardiso threading test, $OMP_NUM_THREADS threads"

python3 -u pardiso_threads_test.py
