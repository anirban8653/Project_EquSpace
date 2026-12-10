#!/bin/bash
# Bi donor in a periodic Si box: 1s manifold via shift-invert LOBPCG (Path B).
# Usage: sbatch -w x9 job_donor.sh <ncells> [extra silicon_bi_donor.py flags]
#
# Memory: x8/x9 report RealMemory=1 MB to Slurm, so any --mem request is
# rejected and Slurm does not track memory. --exclusive reserves the whole
# node instead, so no other job shares its ~62 GB.

#SBATCH -J bi-donor
#SBATCH -o donor.%j.out
#SBATCH -e donor.%j.err
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40        # x8/x9: 20 physical cores x 2 hyperthreads
#SBATCH --exclusive               # whole node (memory is not tracked by Slurm)
#SBATCH -t 24:00:00

N=${1:?usage: sbatch -w <node> job_donor.sh <ncells> [flags]}; shift

# One Python process; MKL Pardiso and BLAS use one thread per physical core.
export OMP_NUM_THREADS=20
export MKL_NUM_THREADS=20
export OPENBLAS_NUM_THREADS=20
export OMP_PLACES=cores           # pin threads: one per physical core,
export OMP_PROC_BIND=close        # never two on the same core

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

echo "=========================================="
echo "Job      : $SLURM_JOB_ID on $(hostname)"
echo "Run      : ncells=$N, $OMP_NUM_THREADS threads (pinned to cores)"
echo "Free RAM : $(free -g | awk '/Mem:/{print $7}') GB available"
echo "=========================================="

python3 -u silicon_bi_donor.py --ncells "$N" "$@"

# Peak memory of this job (needs Slurm accounting; harmless if unavailable)
sacct -j "$SLURM_JOB_ID" --format=JobID,Elapsed,MaxRSS,State 2>/dev/null || true
