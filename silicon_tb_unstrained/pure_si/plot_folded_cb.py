"""Band edges of a periodic pure-Si box, from the folded spectrum.

A periodic box of N x N x N conventional cells (supercell Gamma) holds exactly
the bulk Bloch states at the 4*N^3 allowed k = 2pi/a (n1/N, n2/N, n3/N).
This script diagonalises the 40x40 primitive-cell Bloch Hamiltonian at every
allowed k (silicon_pure_box.box_kpoints / bloch_batch) and keeps the two bands
that set the (indirect) gap: the TOP valence band (index 7) and the LOWEST
conduction band (index 8); with spin each has an identical Kramers partner.
Saved to results/folded_cb_<N>.npz together with the continuous bulk bands
along X-Gamma-X (conduction, meV above CBM) and Gamma-X (valence + conduction,
eV above the bulk VBM). Plotting is done in plot_silicon_bands.ipynb.

Energies are stored in eV (absolute), in meV above the bulk CBM, and in eV
above the bulk VBM (the *_rel_VBM keys used for the gap plot).
Usage:  python plot_folded_cb.py [--ncells 16]
        python plot_folded_cb.py --ncells 4 8 12 16 20
        python plot_folded_cb.py --scan            (CBM convergence only)

--scan stores only the box band edges for every N in SCAN_NCELLS (edit the list
below) in results/folded_cbm_scan.npz, with no per-k arrays: E_c^box, E_v^box,
E_c^box - CBM_bulk, the degeneracy of E_c^box, and the allowed k nearest to the
valley minimum. Used for the CBM-convergence plot in plot_silicon_bands.ipynb.
"""
import argparse
from pathlib import Path
import numpy as np
from silicon_pure_box import bulk_edges, bloch_batch, box_kpoints, _G

OCC = 8  # occupied bands with spin (2 atoms x 4 valence electrons)

# Box sizes for the CBM-convergence scan (--scan); edit freely.
SCAN_NCELLS = np.arange(4, 41, 1)  # 4,6,8,...,40


def reduce_to_bz(frac):
    """First-BZ image of every k (units 2pi/a): subtract the nearest fcc reciprocal vector."""
    cand = frac[:, None, :] + _G[None, :, :]                  # (nk, nG, 3)
    best = np.argmin(np.einsum('kgi,kgi->kg', cand, cand), axis=1)
    return cand[np.arange(len(frac)), best]


def folded_cb(n, cbm):
    """Allowed k of an n^3 periodic box: top valence and lowest conduction energy at each k.

    Returns k (as listed), k in the first BZ, Ev (eV), Ec (eV), Ec - CBM (meV)."""
    frac = box_kpoints((n, n, n))                             # 4 n^3 allowed k, units 2pi/a
    e = np.concatenate([bloch_batch(frac[i:i+20000])[:, OCC-1:OCC+1]
                        for i in range(0, len(frac), 20000)])
    ev, ec = e[:, 0], e[:, 1]
    return frac, reduce_to_bz(frac), ev, ec, 1000*(ec - cbm)


def summary(n, frac, kred, de, k0):
    order = np.argsort(de)
    print(f'\n{n}x{n}x{n} box: {len(frac)} allowed k = 4 x {n}^3 '
          f'({len(frac)*40} states = {8*n**3} atoms x 20 orbitals)')
    print(f'E_c^box - CBM = {de.min():.3f} meV; nearest grid point to the valley: '
          f'round(N k0)/N = {round(n*k0)}/{n} = {round(n*k0)/n:.4f}')
    print('   E-CBM (meV)   #k   example k in 1st BZ (2pi/a)   [each k once; spin doubles]')
    vals, first, counts = np.unique(np.round(de[order], 6), return_index=True, return_counts=True)
    for v, f, c in list(zip(vals, first, counts))[:6]:
        k = kred[order[f]]
        print(f'   {v:10.3f}  {c:4d}   ({k[0]:+.4f}, {k[1]:+.4f}, {k[2]:+.4f})')


def bulk_line(cbm):
    """Continuous bulk lowest conduction band along X-Gamma-X (k_x from -1 to 1, units 2pi/a)."""
    t = np.linspace(-1, 1, 801)
    line = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    return t, 1000*(bloch_batch(line)[:, OCC] - cbm)


def bulk_gamma_x(vbm):
    """Continuous bulk top valence and lowest conduction band from Gamma to X (eV above VBM)."""
    t = np.linspace(0, 1, 401)
    line = np.column_stack([t, np.zeros_like(t), np.zeros_like(t)])
    e = bloch_batch(line)
    return t, e[:, OCC-1] - vbm, e[:, OCC] - vbm


def box_edges_only(n, vbm, cbm, k0, chunk=20000):
    """E_v^box, E_c^box (eV) and the E_c^box degeneracy (states, with spin) of an n^3 box."""
    frac = box_kpoints((n, n, n))
    ev, ec = -np.inf, np.inf
    for i in range(0, len(frac), chunk):
        e = bloch_batch(frac[i:i+chunk])
        ev, ec = max(ev, e[:, OCC-1].max()), min(ec, e[:, OCC].min())
    deg = 0
    for i in range(0, len(frac), chunk):                       # second pass: count the edge shell
        e = bloch_batch(frac[i:i+chunk])[:, OCC:]
        deg += int(np.sum(np.abs(e - ec) < 1e-6))
    return ev, ec, deg


def scan(ncells, vbm, cbm, k0):
    """CBM convergence: E_c^box - CBM_bulk for every N in ncells (cubic, periodic, supercell Gamma)."""
    ns = np.array(sorted(ncells), dtype=int)
    print(f'\n N   L(nm)    #k       Ec_box-CBM(meV)  deg   nearest n/N to k0   |n/N-k0|')
    rows = []
    for n in ns:
        ev, ec, deg = box_edges_only(int(n), vbm, cbm, k0)
        near = round(n*k0)/n
        rows.append((ev, ec, deg, near))
        print(f'{n:3d} {n*5.431/10:6.2f} {4*n**3:8d} {1000*(ec-cbm):14.3f} {deg:6d}   '
              f'{round(n*k0):3d}/{n:<3d} = {near:.4f}   {abs(near-k0):.4f}', flush=True)
    ev, ec, deg, near = map(np.array, zip(*rows))
    np.savez('results/folded_cbm_scan.npz', ncells=ns, Ec_box_eV=ec, Ev_box_eV=ev,
             dEc_meV=1000*(ec - cbm), dEv_meV=1000*(ev - vbm), Ec_deg=deg,
             nearest_k=near, mismatch=np.abs(near - k0),
             cbm_eV=cbm, vbm_eV=vbm, valley_fraction=k0)
    print('\nSaved results/folded_cbm_scan.npz')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ncells', type=int, nargs='+', default=[16],
                   help='conventional cells per axis (cubic box)')
    p.add_argument('--scan', action='store_true',
                   help='only store the box band edges for every N in SCAN_NCELLS')
    args = p.parse_args()

    vbm, cbm, k0 = bulk_edges(True)
    print(f'bulk CBM = {cbm:.6f} eV at k0 = {k0:.4f} (2pi/a) along Gamma-X')
    Path('results').mkdir(exist_ok=True)
    if args.scan:
        scan(SCAN_NCELLS, vbm, cbm, k0)
        return
    t, e_line = bulk_line(cbm)
    tg, vb_gx, cb_gx = bulk_gamma_x(vbm)
    print(f'bulk VBM = {vbm:.6f} eV at Gamma; indirect gap = {cbm - vbm:.6f} eV')
    Path('results').mkdir(exist_ok=True)
    for n in args.ncells:
        frac, kred, ev, ec, de = folded_cb(n, cbm)
        summary(n, frac, kred, de, k0)
        print(f'E_v^box - VBM = {1000*(ev.max() - vbm):.3f} meV; '
              f'box gap = {ec.min() - ev.max():.6f} eV (bulk {cbm - vbm:.6f} eV)')
        np.savez(f'results/folded_cb_{n}.npz', k_frac=frac, k_bz=kred, Ec_eV=ec, dE_meV=de,
                 Ev_eV=ev, Ev_rel_VBM_eV=ev - vbm, Ec_rel_VBM_eV=ec - vbm,
                 cbm_eV=cbm, vbm_eV=vbm, valley_fraction=k0, ncells=n,
                 bulk_k=t, bulk_dE_meV=e_line,
                 bulk_gx_k=tg, bulk_gx_Ev_rel_VBM_eV=vb_gx, bulk_gx_Ec_rel_VBM_eV=cb_gx)
    print('\nSaved results/folded_cb_<N>.npz')


if __name__ == '__main__':
    main()
