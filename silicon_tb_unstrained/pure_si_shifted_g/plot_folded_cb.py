"""Band edges of a periodic pure-Si box at a SHIFTED supercell point, from the folded spectrum.

A periodic box of N x N x N conventional cells sampled at supercell wavevector
K = KSHIFT * (2pi/L, 2pi/L, 2pi/L), L = N a (twisted boundary conditions
psi(r + L) = exp(iK.L) psi(r)), holds exactly the bulk Bloch states at the
4*N^3 allowed
        k = 2pi/a ((n1 + s)/N, (n2 + s)/N, (n3 + s)/N),   s = KSHIFT.
s = 0 is supercell Gamma (the unshifted grid of ../pure_si); s = 0.25 is the
simple-cubic mean-value (Baldereschi-type) point used in DFT supercells.

This script diagonalises the 40x40 primitive-cell Bloch Hamiltonian at every
allowed k (silicon_pure_box.box_kpoints + shift, bloch_batch) and keeps the two
bands that set the (indirect) gap: the TOP valence band (index 7) and the
LOWEST conduction band (index 8); with spin each has an identical Kramers partner.

With s != 0 no allowed k lies on a cubic axis: the grid points closest to the
Gamma-X line sit at a transverse offset of min(s, 1-s)/N along BOTH other axes.
For the band plots the script therefore stores, for every N, the bulk bands
along that OFFSET line, k = (t, d, d) with d = min(s, 1-s)/N, which passes
exactly through those points, as well as the bulk bands on the axis itself.

Saved to results/folded_cb_<N>.npz. Plotting is done in plot_shifted_bands.ipynb.
Energies are stored in eV (absolute), in meV above the bulk CBM, and in eV
above the bulk VBM (the *_rel_VBM keys used for the gap plot).

Usage:  python plot_folded_cb.py [--ncells 16]
        python plot_folded_cb.py --ncells 4 8 12 16 20
        python plot_folded_cb.py --scan            (CBM convergence only)

--scan stores only the box band edges for every N in SCAN_NCELLS (edit the list
below) in results/folded_cbm_scan.npz, with no per-k arrays: E_c^box, E_v^box,
their offsets from the bulk edges, the degeneracy of E_c^box, and the allowed k
of E_c^box. Used for the CBM-convergence plot in plot_shifted_bands.ipynb.
"""
import argparse
from pathlib import Path
import numpy as np
from silicon_pure_box import bulk_edges, bloch_batch, box_kpoints, _G

OCC = 8  # occupied bands with spin (2 atoms x 4 valence electrons)

# Supercell point, in units of the box reciprocal vector 2pi/L (same on all three axes).
# 0 = supercell Gamma; 0.25 = shifted mean-value point.
KSHIFT = 0.25

# Box sizes for the CBM-convergence scan (--scan); edit freely.
SCAN_NCELLS = np.arange(4, 41, 1)  # 4,5,6,...,40


def shifted_kpoints(n, s=KSHIFT):
    """The 4 n^3 allowed k of an n^3 box at supercell point s (units 2pi/a)."""
    return box_kpoints((n, n, n)) + s/n


def transverse_offset(n, s=KSHIFT):
    """Smallest |k_y| (= |k_z|) on the shifted grid: distance of the nearest grid line to the axis."""
    f = s % 1.0
    return min(f, 1.0 - f)/n


def reduce_to_bz(frac):
    """First-BZ image of every k (units 2pi/a): subtract the nearest fcc reciprocal vector."""
    cand = frac[:, None, :] + _G[None, :, :]                  # (nk, nG, 3)
    best = np.argmin(np.einsum('kgi,kgi->kg', cand, cand), axis=1)
    return cand[np.arange(len(frac)), best]


def folded_cb(n, cbm):
    """Allowed k of an n^3 box at KSHIFT: top valence and lowest conduction energy at each k.

    Returns k (as listed), k in the first BZ, Ev (eV), Ec (eV), Ec - CBM (meV)."""
    frac = shifted_kpoints(n)
    e = np.concatenate([bloch_batch(frac[i:i+20000])[:, OCC-1:OCC+1]
                        for i in range(0, len(frac), 20000)])
    ev, ec = e[:, 0], e[:, 1]
    return frac, reduce_to_bz(frac), ev, ec, 1000*(ec - cbm)


def summary(n, frac, kred, de, k0):
    order = np.argsort(de)
    d = transverse_offset(n)
    print(f'\n{n}x{n}x{n} box at K = {KSHIFT:g} x 2pi/L: {len(frac)} allowed k = 4 x {n}^3 '
          f'({len(frac)*40} states = {8*n**3} atoms x 20 orbitals)')
    kc = kred[order[0]]
    print(f'E_c^box - CBM = {de.min():.3f} meV at k = ({kc[0]:+.4f}, {kc[1]:+.4f}, {kc[2]:+.4f}); '
          f'grid lines nearest the axes are {d:.4f} off them (2pi/a)')
    print('   E-CBM (meV)   #k   example k in 1st BZ (2pi/a)   [each k once; spin doubles]')
    vals, first, counts = np.unique(np.round(de[order], 6), return_index=True, return_counts=True)
    for v, f, c in list(zip(vals, first, counts))[:6]:
        k = kred[order[f]]
        print(f'   {v:10.3f}  {c:4d}   ({k[0]:+.4f}, {k[1]:+.4f}, {k[2]:+.4f})')


def bulk_line(cbm, d=0.0):
    """Bulk lowest conduction band along k = (t, d, d), t from -1 to 1 (meV above CBM).
    d = 0 is the X-Gamma-X axis; d = transverse_offset(N) is the line through the grid points."""
    t = np.linspace(-1, 1, 801)
    line = np.column_stack([t, np.full_like(t, d), np.full_like(t, d)])
    return t, 1000*(bloch_batch(line)[:, OCC] - cbm)


def bulk_gamma_x(vbm, d=0.0):
    """Bulk top valence and lowest conduction band along k = (t, d, d), t from 0 to 1 (eV above VBM)."""
    t = np.linspace(0, 1, 401)
    line = np.column_stack([t, np.full_like(t, d), np.full_like(t, d)])
    e = bloch_batch(line)
    return t, e[:, OCC-1] - vbm, e[:, OCC] - vbm


def box_edges_only(n, chunk=20000):
    """E_v^box, E_c^box (eV), E_c^box degeneracy (states, with spin) and k of E_c^box, at KSHIFT."""
    frac = shifted_kpoints(n)
    ev, ec, kc = -np.inf, np.inf, None
    low = []                                                    # conduction bands 8..11, kept for the count
    for i in range(0, len(frac), chunk):
        e = bloch_batch(frac[i:i+chunk])
        ev = max(ev, e[:, OCC-1].max())
        j = int(np.argmin(e[:, OCC]))
        if e[j, OCC] < ec:
            ec, kc = e[j, OCC], frac[i+j]
        low.append(e[:, OCC:OCC+4])
    deg = int(np.sum(np.abs(np.concatenate(low) - ec) < 1e-6))
    return ev, ec, deg, reduce_to_bz(kc[None, :])[0]


def scan(ncells, vbm, cbm, k0):
    """CBM convergence: E_c^box - CBM_bulk for every N in ncells (cubic box, supercell point KSHIFT)."""
    ns = np.array(sorted(ncells), dtype=int)
    print(f'\nsupercell point K = {KSHIFT:g} x 2pi/L')
    print(' N   L(nm)    #k       Ec_box-CBM(meV)  deg  Ev_box-VBM(meV)   k of E_c^box (2pi/a)')
    rows = []
    for n in ns:
        ev, ec, deg, kc = box_edges_only(int(n))
        rows.append((ev, ec, deg, kc))
        print(f'{n:3d} {n*5.431/10:6.2f} {4*n**3:8d} {1000*(ec-cbm):14.3f} {deg:5d} '
              f'{1000*(ev-vbm):14.3f}    ({kc[0]:+.4f}, {kc[1]:+.4f}, {kc[2]:+.4f})', flush=True)
    ev, ec, deg, kc = (np.array(x) for x in zip(*rows))
    np.savez('results/folded_cbm_scan.npz', ncells=ns, Ec_box_eV=ec, Ev_box_eV=ev,
             dEc_meV=1000*(ec - cbm), dEv_meV=1000*(ev - vbm), Ec_deg=deg, k_cbm_box=kc,
             transverse_offset=np.array([transverse_offset(n) for n in ns]),
             kshift=KSHIFT, cbm_eV=cbm, vbm_eV=vbm, valley_fraction=k0)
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
    print(f'bulk VBM = {vbm:.6f} eV at Gamma; indirect gap = {cbm - vbm:.6f} eV')
    Path('results').mkdir(exist_ok=True)
    if args.scan:
        scan(SCAN_NCELLS, vbm, cbm, k0)
        return
    t, e_line = bulk_line(cbm)                                  # on the axis
    tg, vb_gx, cb_gx = bulk_gamma_x(vbm)
    for n in args.ncells:
        d = transverse_offset(n)
        frac, kred, ev, ec, de = folded_cb(n, cbm)
        summary(n, frac, kred, de, k0)
        print(f'E_v^box - VBM = {1000*(ev.max() - vbm):.3f} meV; '
              f'box gap = {ec.min() - ev.max():.6f} eV (bulk {cbm - vbm:.6f} eV)')
        _, e_off = bulk_line(cbm, d)                            # through the grid points
        _, vb_off, cb_off = bulk_gamma_x(vbm, d)
        np.savez(f'results/folded_cb_{n}.npz', k_frac=frac, k_bz=kred, Ec_eV=ec, dE_meV=de,
                 Ev_eV=ev, Ev_rel_VBM_eV=ev - vbm, Ec_rel_VBM_eV=ec - vbm,
                 cbm_eV=cbm, vbm_eV=vbm, valley_fraction=k0, ncells=n,
                 kshift=KSHIFT, transverse_offset=d,
                 bulk_k=t, bulk_dE_meV=e_line, bulk_off_dE_meV=e_off,
                 bulk_gx_k=tg, bulk_gx_Ev_rel_VBM_eV=vb_gx, bulk_gx_Ec_rel_VBM_eV=cb_gx,
                 bulk_gx_off_Ev_rel_VBM_eV=vb_off, bulk_gx_off_Ec_rel_VBM_eV=cb_off)
    print('\nSaved results/folded_cb_<N>.npz')


if __name__ == '__main__':
    main()
