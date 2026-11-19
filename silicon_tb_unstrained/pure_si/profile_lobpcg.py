"""Where does an LOBPCG iteration spend its time? Pardiso solves vs everything else.
Runs solve_edge (conduction edge, 12 states) on a 12-cell box and times every
call into the shift-inverted operator."""
import time
import numpy as np
from scipy.sparse.linalg import LinearOperator
import silicon_unstrained as su
import silicon_pure_box as spb

# Which BLAS NumPy uses, and how many threads it gets
try:
    from threadpoolctl import threadpool_info
    for p in threadpool_info():
        print(f"BLAS/OpenMP pool: {p.get('internal_api')} {p.get('version')}, "
              f"threads={p.get('num_threads')}, lib={p.get('filepath')}", flush=True)
except ImportError:
    print('threadpoolctl not installed; numpy config:', flush=True)
    np.show_config()

stats = {'t': 0.0, 'calls': 0, 'cols': 0}
orig = su.shift_invert_op

def timed_op(H, sigma, **kw):
    op = orig(H, sigma, **kw)
    def mm(B):
        t = time.perf_counter(); Y = op.matmat(B)
        stats['t'] += time.perf_counter() - t; stats['calls'] += 1; stats['cols'] += B.shape[1]
        return Y
    def mv(b):
        t = time.perf_counter(); y = op.matvec(b)
        stats['t'] += time.perf_counter() - t; stats['calls'] += 1; stats['cols'] += 1
        return y
    return LinearOperator(op.shape, matvec=mv, matmat=mm, dtype=op.dtype)

spb.shift_invert_op = timed_op

N = 12
h, _ = su.make_real_space(N, True, True)
vbm, cbm, _ = spb.bulk_edges()
print(f'{N} cells, dim {h.shape[0]}', flush=True)
t = time.perf_counter()
e, v, r = spb.solve_edge(h, cbm - 0.01, 12, 'above')   # prints factorization + iteration times
total = time.perf_counter() - t
print(f'\nsolve_edge total {total:.0f} s')
print(f'time inside Pardiso solves: {stats["t"]:.0f} s over {stats["calls"]} calls '
      f'({stats["cols"]} columns)')
print('=> everything else in the iterations = iteration time printed above minus this')
