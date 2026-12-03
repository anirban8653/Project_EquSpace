"""Unstrained substitutional Bi: Mansir et al. PRL 120, 167701, SM S1-S3.
Requires only the accompanying silicon_unstrained.py (self-contained otherwise).
Energies eV; lengths Angstrom.
Periodic minimum-image impurity potential, NOT an Ewald Coulomb sum.
No strain or hyperfine Hamiltonian yet.

Solver: shift-invert LOBPCG (solve_edge below, MKL Pardiso LDL^H).
sigma sits in the gap BELOW the donor levels and the solver looks upward, so
the donor 1s manifold (A1 x2, T2 x6, E x4 with spin) comes back complete,
followed by the next states. Binding energies are measured from the BULK CBM
(E_B = CBM - E) for every box size and boundary condition, so the series varies
smoothly with N. E_c^box, the conduction edge of the SAME periodic box (exact,
from the folded spectrum), wiggles with k-grid commensurability; it is still
computed and saved (E_B_box = E_c^box - E) as a diagnostic.
"""
import argparse
import itertools
import resource
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants, elementary_charge, epsilon_0
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lobpcg
from silicon_unstrained import (A, BONDS, LAMBDA_SO, onsite, hopping, bloch_hamiltonian,
                                make_real_space, shift_invert_op)

# ----------------------------------------------------------------------------
# PARAMETER BLOCK: edit here (command-line flags override these defaults)
# ----------------------------------------------------------------------------
NCELLS = 4             # conventional cells per axis: int, or (Nx, Ny, Nz); box = NCELLS*A
PERIODIC = True        # periodic boundaries: bool, or (px, py, pz) per axis
SPIN = True            # include spin-orbit / spin degrees of freedom
NSTATES = 16           # states returned: the 12-state 1s manifold + a few above it
SIGMA_BELOW = 0.35     # eV: shift-invert target = bulk CBM - SIGMA_BELOW. Must lie BELOW 1s(A1):
                       # ~71 meV below CBM when converged, ~166 meV in a 4-cell box.
DEGEN_TOL = 1e-4       # eV: levels closer than this are grouped as one degenerate level
OUT = None             # default: results/bi_donor_<Nx>x<Ny>x<Nz>[_open][_spinless]
# ----------------------------------------------------------------------------

BOHR = physical_constants['Bohr radius'][0] * 1e10 #the Bohr radius in ångströms
COULOMB = elementary_charge / (4 * np.pi * epsilon_0) * 1e10  # the coulomb prefactor eV Angstrom
KAPPA = 11.7 # screening by silicon or dimensionless relative dielectric constant k = eps_si/eps_0
U_BI = np.array([5.862] + [3.690]*3 + [0.0]*5 + [5.862]) # orbital-dependent corrections at the Bi atom
LAMBDA_BI = 0.350 # Bi onsite spin-orbit parameter
R_SSTAR = 0.058   # s*(0)/s(0) for the contact-density proxy (Mansir SM S3)
BOX_DEGEN_TOL = 1e-6  # eV: degeneracy count of the pure-box conduction edge


def donor_tail(r):
    """S1 at r>0. Rates in inverse Bohr are converted using r/BOHR."""
    r = np.asarray(r, dtype=float)
    if np.any(~np.isfinite(r)) or np.any(r <= 0):
        raise ValueError('Coulomb tail requires finite positive radii')
    x = r / BOHR
    screening = (1 + 1.175*KAPPA*np.exp(-0.757*x)
                 + (1-1.175)*KAPPA*np.exp(-0.312*x) - np.exp(-2.044*x))
    return -COULOMB * screening / (KAPPA*r)


def bi_onsite(spin=True, lambda_bi=LAMBDA_BI):
    """S2 shifts REPLACE the singular tail at the donor site.

    Preserve the host convention Hsoc=lambda L.sigma. The appendix uses
    L.S notation but quotes the same host parameter ~0.0185 eV. Here 0.350
    is interpreted in that host convention; donor fine structure must be
    checked against experiment before claiming quantitative reproduction.
    """
    if not np.isfinite(lambda_bi) or lambda_bi < 0:
        raise ValueError('lambda_bi must be finite and nonnegative')
    if not spin:
        return onsite(False) - np.diag(U_BI)
    atomic = np.kron(onsite(False), np.eye(2))
    soc = onsite(True) - atomic
    return atomic - np.diag(np.repeat(U_BI, 2)) + soc*(lambda_bi/LAMBDA_SO)


def box_geometry(ncells, periodic):
    """Return (shape, lengths, pbc): cells per axis, box lengths (A), periodic flags."""
    shape = np.broadcast_to(np.asarray(ncells, dtype=float), (3,))
    if np.any(shape < 1) or np.any(shape != shape.astype(int)):
        raise ValueError('ncells must contain positive integers')
    shape = shape.astype(int)
    pbc = np.broadcast_to(np.asarray(periodic, dtype=bool), (3,))
    return shape, shape*A, pbc


def min_image(displacement, lengths, pbc):
    """Shortest equivalent displacement, applied only along periodic axes."""
    return displacement - np.where(pbc, lengths*np.rint(displacement/lengths), 0.0)


def make_donor(ncells=NCELLS, spin=SPIN, donor_index=None, lambda_bi=LAMBDA_BI,
               periodic=PERIODIC):
    """Box of ncells conventional cells; radial tail, unmodified host bonds.

    periodic: bool or (px, py, pz). Periodic axes use the nearest-image distance;
    open axes use the plain distance (open surfaces are unpassivated).
    Returns H, positions, donor_index, distances, scalar_tail.
    scalar_tail[donor_index]=0; the full Bi onsite block is inserted separately.
    """
    shape, lengths, pbc = box_geometry(ncells, periodic)
    h, positions = make_real_space(shape, periodic=pbc, spin=spin)

    if donor_index is None:
        # this finds the existing atom closest to the box center.
        donor_index = int(np.argmin(np.sum((positions-lengths/2)**2, axis=1)))
    if not isinstance(donor_index, (int, np.integer)) or not 0 <= donor_index < len(positions):
        raise ValueError('invalid donor atom index')

    #calculate displacements from the donor
    displacement = positions - positions[donor_index]
    displacement = min_image(displacement, lengths, pbc) # shortest equivalent displacement along periodic axes only
    radius = np.linalg.norm(displacement, axis=1) # calculates one distance per atom
    potential = np.zeros(len(positions))  # Initially, every atom has zero additional scalar potential

    # Boolean mask of all atoms except the donor; the tail is evaluated only there.
    away = np.arange(len(positions)) != donor_index
    potential[away] = donor_tail(radius[away])

    norb = 20 if spin else 10 # Add those scalar potentials to the Hamiltonian
    h.setdiag(h.diagonal() + np.repeat(potential, norb)) # This modifies the diagonal entries of the full Hamiltonian.
    correction = bi_onsite(spin, lambda_bi) - onsite(spin) # Calculate the correction needed at the donor site
    row, col = np.nonzero(correction) # Locate the correction inside the full matrix
    offset = donor_index*norb # finds the starting global basis index of the donor atom.

    # Insert the correction as a sparse matrix whose only nonzeros lie in the donor's onsite block.
    h = h + coo_matrix((correction[row, col], (offset+row, offset+col)), shape=h.shape).tocsr()
    h.eliminate_zeros()  # removes any explicitly stored zeros from the sparse matrix.
    return h, positions, donor_index, radius, potential



# ============================================================================
# PURE-Si BOX REFERENCE: E_c^box from the folded spectrum
# (copied from silicon_pure_box.py; used ONLY to get E_c^box as a diagnostic)
# A periodic box of Nx*Ny*Nz conventional cells contains exactly the bulk
# Bloch states at k = 2pi/a (n1/Nx, n2/Ny, n3/Nz). Diagonalising the 40x40
# Bloch Hamiltonian at those 4*Nx*Ny*Nz k-points gives the exact pure-box
# spectrum in seconds; its lowest conduction energy is E_c^box. Binding
# energies use the bulk CBM; E_c^box - E is saved alongside for comparison.
# Validated against the real-space sparse solve to <= 2e-13 eV (5-16 cells).
# ============================================================================

def bloch_batch(frac, spin=True):
    """Eigenvalues of the primitive-cell Bloch H for many k (units 2pi/a).
    Same gauge and matrices as silicon_unstrained.bloch_hamiltonian, vectorised."""
    h0 = onsite(spin)
    t = np.array([hopping(d, spin) for d in BONDS])               # (4, n, n)
    phase = np.exp(1j*(2*np.pi*np.asarray(frac)) @ (BONDS.T/4))   # (nk, 4)
    hab = np.einsum('kd,dij->kij', phase, t)
    nk, n = len(frac), len(h0)
    h = np.zeros((nk, 2*n, 2*n), complex)
    h[:, :n, :n] = h0
    h[:, n:, n:] = h0
    h[:, :n, n:] = hab
    h[:, n:, :n] = hab.conj().transpose(0, 2, 1)
    return np.linalg.eigvalsh(h)


def box_kpoints(shape):
    """One k per primitive cell of the box: 4*Nx*Ny*Nz points (units 2pi/a).

    k = (n1/Nx, n2/Ny, n3/Nz). fcc reciprocal vectors (2,0,0) and (1,1,1)
    make n_i ~ n_i + 2N_i and (n1,n2,n3) ~ (n1+Nx, n2+Ny, n3+Nz), so
    n1 < 2Nx, n2 < 2Ny, n3 < Nz lists each distinct k exactly once.
    """
    nx, ny, nz = shape
    n = np.array(list(itertools.product(range(2*nx), range(2*ny), range(nz))))
    return n/np.asarray(shape, float)


def folded_spectrum(shape, spin=True, chunk=20000):
    """Exact periodic-box spectrum: (k-points, eigenvalues[nk, nbands])."""
    frac = box_kpoints(shape)
    energy = np.concatenate([bloch_batch(frac[i:i+chunk], spin)
                             for i in range(0, len(frac), chunk)])
    return frac, energy


def box_edges(shape, spin=True):
    """Fast E_v^box, E_c^box, and lowest conduction k-star for a periodic box."""
    occupied = 8 if spin else 4
    frac, energy = folded_spectrum(shape, spin)
    ev, ec = energy[:, occupied-1].max(), energy[:, occupied].min()
    kc = frac[np.argmin(energy[:, occupied])]
    ndeg = int(np.sum(np.abs(energy[:, occupied:] - ec) < BOX_DEGEN_TOL))
    return ev, ec, kc, ndeg


# ============================================================================
# SOLVER: shift-invert LOBPCG (copied from silicon_pure_box.py)
# Finds the nlevels states just above (side='above') or below sigma using
# (H - sigma)^-1 from silicon_unstrained.shift_invert_op (MKL Pardiso).
# Block method, so degenerate multiplets come back complete.
# ============================================================================

def solve_edge(h, sigma, nlevels, side, seed=0, tol=1e-8, maxiter=500,
               res_tol=1e-8, chunk=10):
    """The nlevels eigenstates just above (side='above') or below sigma.

    Block solver (LOBPCG) on the shift-inverted operator (H-sigma)^-1 (MKL Pardiso), so exact
    multiplets are returned complete. ARPACK eigsh, as in solve_near, is a
    single-vector Krylov method and can drop members of degenerate multiplets
    (seen here: a 12-fold box level came back as 9). sigma must lie in a gap
    so that all wanted states are on one side of it.

    LOBPCG's own stopping test requires EVERY block vector to converge,
    including the guard vectors; when the guards cut a large degenerate shell
    they never converge and LOBPCG runs to maxiter. So LOBPCG is run in short
    chunks, restarted from its last block, and stopped as soon as the wanted
    nlevels states have ||H v - E v|| < res_tol (eV).
    """
    n = h.shape[0]
    t0 = time.perf_counter()
    op = shift_invert_op(h, sigma)   # MKL Pardiso (SuperLU fallback), block-capable
    print(f'  [{side}] factorization: {time.perf_counter() - t0:.1f} s', flush=True)
    # Guard vectors: enough to cover the next 12-fold box shell, so the block edge
    # does not cut it (a cut shell roughly doubles the iteration count).
    block = nlevels + max(16, nlevels//2)
    x = np.random.default_rng(seed).normal(size=(n, block)) + 0j
    done = 0
    t0 = time.perf_counter()
    while True:
        with warnings.catch_warnings():  # convergence is checked by the residuals below
            warnings.simplefilter('ignore', UserWarning)
            _, x = lobpcg(op, x, largest=(side == 'above'), tol=tol,
                          maxiter=min(chunk, maxiter - done))
        done += chunk
        energy = np.real(np.einsum('ij,ij->j', x.conj(), h @ x))
        order = np.argsort(energy) if side == 'above' else np.argsort(energy)[::-1]
        e, vec = energy[order][:nlevels], x[:, order][:, :nlevels]
        residual = np.linalg.norm(h @ vec - vec*e, axis=0)
        print(f'  [{side}] {done:4d} it, {time.perf_counter() - t0:7.1f} s, '
              f'max residual {residual.max():.1e} eV', flush=True)
        if residual.max() < res_tol or done >= maxiter:
            break
    if residual.max() >= res_tol:
        warnings.warn(f'solve_edge({side}): max residual {residual.max():.1e} eV '
                      f'after {done} iterations')
    return e, vec, residual


def bulk_edges(spin=True):
    """Find the Delta-valley minimum along Gamma-X for this unstrained host.
    Assumes known silicon valley location; not a global Brillouin-zone search.
    fraction tells what percentage away the CBM from the gamma point.
    """
    occupied = 8 if spin else 4
    def conduction(t):
        return np.linalg.eigvalsh(bloch_hamiltonian([t*2*np.pi/A, 0, 0], spin))[occupied]
    grid = np.linspace(0, 1, 101)
    j = int(np.argmin([conduction(t) for t in grid]))
    result = minimize_scalar(conduction, bounds=(grid[max(0,j-1)], grid[min(100,j+1)]),
                             method='bounded', options={'xatol':1e-12})
    candidates = [(result.fun, result.x), (conduction(0), 0.), (conduction(1), 1.)]
    cbm, fraction = min(candidates)
    vbm = np.linalg.eigvalsh(bloch_hamiltonian([0,0,0], spin))[occupied-1]
    return float(vbm), float(cbm), float(fraction)


def group_levels(energy, tol=DEGEN_TOL):
    """Indices of sorted energies grouped into degenerate levels (gap < tol)."""
    order = np.argsort(energy)
    groups = [[order[0]]]
    for i in order[1:]:
        if energy[i] - energy[groups[-1][-1]] < tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def main():
    t_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ncells', type=int, nargs='+', default=None,
                        help='cells per axis: one value or three (Nx Ny Nz); default NCELLS')
    parser.add_argument('--periodic', choices=['true', 'false'], nargs='+', default=None,
                        help='boundary condition: one value or three (x y z); default PERIODIC')
    parser.add_argument('--spinless', action='store_true')
    parser.add_argument('--nstates', type=int, default=NSTATES)
    parser.add_argument('--sigma', type=float, default=None,
                        help='absolute shift-invert target in eV; default CBM - SIGMA_BELOW')
    parser.add_argument('--sigma-below', type=float, default=SIGMA_BELOW,
                        help='target = bulk CBM - this (eV), used when --sigma is not given')
    parser.add_argument('--degen-tol', type=float, default=DEGEN_TOL)
    parser.add_argument('--lambda-bi', type=float, default=LAMBDA_BI)
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--save-vectors', action='store_true')
    parser.add_argument('--out', default=OUT)
    args = parser.parse_args()
    spin = SPIN and not args.spinless
    ncells = NCELLS if args.ncells is None else args.ncells
    periodic = PERIODIC if args.periodic is None else [p == 'true' for p in args.periodic]
    if len(np.atleast_1d(ncells)) not in (1, 3) or len(np.atleast_1d(periodic)) not in (1, 3):
        parser.error('--ncells and --periodic take 1 or 3 values')
    shape, lengths, pbc = box_geometry(ncells, periodic)
    norb = 20 if spin else 10

    # ---- reference energies ----
    vbm, cbm, valley = bulk_edges(spin)
    print(f'bulk VBM={vbm:.9f}, CBM={cbm:.9f} eV; valley k/(2pi/a)={valley:.7f}', flush=True)
    print(f'Box {shape} cells = {lengths} Angstrom; periodic (x,y,z) = {tuple(bool(p) for p in pbc)}', flush=True)
    if np.all(pbc):
        # ---- PURE-Si BOX REFERENCE (folded spectrum; see box_edges above) ----
        _, ec_box, kc, ndeg = box_edges(shape, spin)    # exact E_c^box of the same box
        print(f'E_c^box = {ec_box:.9f} eV (E_c^box - CBM = {1000*(ec_box-cbm):.3f} meV, '
              f'{ndeg}-fold); diagnostic only', flush=True)
    else:
        ec_box = np.nan
        print('Open axes: no folded box edge. '
              'Open faces are unpassivated (dangling-bond gap states possible).', flush=True)
    ref, ref_label = cbm, 'CBM_bulk'
    print('Binding energies E_B = CBM_bulk - E (bulk reference for all box sizes)', flush=True)

    # ---- Hamiltonian ----
    t0 = time.perf_counter()
    h, positions, donor, radius, potential = make_donor(shape, spin, lambda_bi=args.lambda_bi,
                                                        periodic=pbc)
    storage = (h.data.nbytes+h.indices.nbytes+h.indptr.nbytes)/2**20
    print(f'{len(positions)} atoms; H={h.shape}; CSR={storage:.2f} MiB; built in '
          f'{time.perf_counter()-t0:.1f} s', flush=True)
    print(f'Bi site {donor}, position {positions[donor]} Angstrom; '
          f'distance to nearest image {lengths[pbc].min() if np.any(pbc) else float("inf"):.1f} Angstrom',
          flush=True)
    if args.build_only:
        return

    # ---- solve: shift-invert LOBPCG, looking upward from below the donor levels ----
    sigma = ref - args.sigma_below if args.sigma is None else args.sigma
    print(f'\nShift-invert target sigma = {sigma:.6f} eV ({1000*(ref-sigma):.1f} meV below '
          f'{ref_label}); {args.nstates} states above it', flush=True)
    t0 = time.perf_counter()
    energy, vectors, residual = solve_edge(h, sigma, args.nstates, 'above')
    t_solve = time.perf_counter() - t0
    if np.any(energy < sigma):
        print('WARNING: states below sigma returned; check sigma placement', flush=True)
    if energy.min() - sigma < 0.3*(ref - sigma):
        print(f'WARNING: lowest state is only {1000*(energy.min()-sigma):.1f} meV above sigma; '
              'deeper states may lie BELOW sigma and be missed. Lower sigma (--sigma-below) '
              'and rerun.', flush=True)

    # ---- per-state diagnostics ----
    amp = vectors.reshape(len(positions), norb, -1)
    probability = np.sum(np.abs(amp)**2, axis=1)              # (atoms, states)
    delta = min_image(positions-positions[donor], lengths, pbc)
    outer = np.any(np.abs(delta) >= 0.4*lengths, axis=1)      # outer 20% of the box, any axis
    outer_weight = probability[outer].sum(axis=0)
    rms_radius = np.sqrt((radius**2) @ probability)
    donor_amp = amp[donor]
    if spin:   # orbital-major: s up/down = 0,1; s* up/down = 18,19
        contact = np.sum(np.abs(donor_amp[0:2] + R_SSTAR*donor_amp[18:20])**2, axis=0)
    else:
        contact = np.abs(donor_amp[0] + R_SSTAR*donor_amp[9])**2
    binding = 1000*(ref - energy)                             # meV below bulk CBM, positive = bound
    binding_box = 1000*(ec_box - energy)                      # meV below E_c^box (NaN if open)
    del amp

    # ---- per-level summary ----
    groups = group_levels(energy, args.degen_tol)
    print(f'\nLevels (grouped within {1000*args.degen_tol:.2f} meV). E_B = {ref_label} - E. '
          f'Contact = |c_s + {R_SSTAR} c_s*|^2 at Bi, summed over the level.')
    print('   E (eV)      E_B (meV)  E_B box    deg   P(Bi)    contact    rms r (A)  outer wt   max resid')
    for g in groups:
        g = np.array(g)
        print(f'{energy[g].mean(): .8f} {binding[g].mean():10.3f} {binding_box[g].mean():9.3f} {len(g):4d} '
              f'{probability[donor, g].mean():8.5f} {contact[g].sum():10.3e} '
              f'{rms_radius[g].mean():10.2f} {outer_weight[g].mean():9.5f} {residual[g].max():10.1e}')
    print('Expect 1s(A1) as the deepest 2-fold level with the largest P(Bi) and contact; '
          '1s(T2) (split 2+4 by Bi SOC) and 1s(E) (4) above it.')
    print(f'outer wt = weight in the outer 20% of the box along any axis '
          f'({outer.mean():.3f} of all atoms; a uniform state gives ~{outer.mean():.2f}). '
          'Converged, well-contained states should have outer wt << that.')
    if len(groups[-1]) < 2 and spin:
        print('Note: the topmost level may be cut by --nstates; raise it to see that level complete.')

    # ---- save ----
    stem = args.out or ('results/bi_donor_' + 'x'.join(map(str, shape))
                        + ('' if np.all(pbc) else '_open') + ('' if spin else '_spinless'))
    out = Path(stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = np.column_stack([energy, binding, binding_box, residual, probability[donor],
                             rms_radius, outer_weight, contact])
    np.savetxt(str(out)+'.dat', table,
               header=f'E_eV E_B_meV(from {ref_label}) E_B_box_meV(from E_c^box) residual_eV P_Bi '
                      'rms_radius_A outer_weight contact_proxy')
    data = dict(energy_eV=energy, binding_meV=binding, binding_box_meV=binding_box,
                Ec_box_eV=ec_box, reference=ref_label,
                positions_A=positions, donor_index=donor, probability=probability,
                radius_A=radius, tail_eV=potential, residual_eV=residual,
                vbm_eV=vbm, cbm_eV=cbm, valley_fraction=valley, ncells=shape, periodic=pbc,
                spin=spin, sigma_eV=sigma, lambda_bi=args.lambda_bi, central_cell_U_eV=U_BI,
                boundary_model='minimum_image_on_periodic_axes',
                contact_proxy=contact, outer_weight=outer_weight, rms_radius_A=rms_radius,
                level_groups=np.array([len(g) for g in groups]))
    if args.save_vectors:
        data['eigenvectors'] = vectors
    np.savez_compressed(str(out)+'.npz', **data)
    print(f'\nSaved {out}.dat and {out}.npz')
    print(f'Solve time {t_solve:.1f} s; peak memory (RSS) '
          f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2:.1f} GB; '
          f'total {time.perf_counter()-t_start:.1f} s')


if __name__ == '__main__':
    main()
