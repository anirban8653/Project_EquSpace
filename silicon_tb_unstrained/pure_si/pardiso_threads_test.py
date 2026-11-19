"""Time MKL Pardiso (pydiso) factorization and a 28-RHS solve at 12 cells,
with parallel_factorization / parallel_solve switched on and off."""
import time
import numpy as np
import scipy.sparse as sp
from pydiso.mkl_solver import MKLPardisoSolver
from silicon_unstrained import make_real_space

H, _ = make_real_space(12, True, True)
n = H.shape[0]
M = sp.triu((H - 1.16*sp.identity(n, format='csr')).tocsr(), format='csr')
B = np.random.rand(n, 28) + 1j*np.random.rand(n, 28)
print(f'dim {n}', flush=True)

for pf, ps in [(False, False), (False, True), (True, True)]:
    t = time.perf_counter()
    s = MKLPardisoSolver(M, matrix_type='complex_hermitian_indefinite',
                         parallel_factorization=pf, parallel_solve=ps)
    tf = time.perf_counter() - t
    t = time.perf_counter()
    X = s.solve(B)
    ts = time.perf_counter() - t
    res = np.linalg.norm((H - 1.16*sp.identity(n)) @ X - B) / np.linalg.norm(B)
    print(f'parallel_factorization={pf!s:5} parallel_solve={ps!s:5}: '
          f'factor {tf:6.0f} s, 28-RHS solve {ts:6.1f} s, residual {res:.1e}', flush=True)
    del s, X
