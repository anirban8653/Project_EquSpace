"""Pure periodic Si box: supercell Gamma vs shifted supercell point.

Runs the exact folded spectrum (silicon_pure_box.scan) for cubic boxes at
K = 0 and K = (1/4,1/4,1/4) 2pi/L, saves both tables and plots
E_c^box - CBM_bulk, E_v^box - VBM_bulk and the edge degeneracy versus N.
Usage: python compare_kshift.py [--cells 2 3 ... 24] [--shift 0.25]
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from silicon_unstrained import A
from silicon_pure_box import scan

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--cells', type=int, nargs='+', default=list(range(2, 25)))
p.add_argument('--shift', type=float, default=0.25)
args = p.parse_args()

print('=== supercell Gamma ===')
g = scan(args.cells, True, (0, 0, 0))
print(f'\n=== shifted K = ({args.shift},{args.shift},{args.shift}) x 2pi/L ===')
s = scan(args.cells, True, (args.shift,)*3)
Path('results').mkdir(exist_ok=True)
hdr = 'N Ec_box-CBM_meV cond_deg Ev_box-VBM_meV val_deg'
np.savetxt('results/kshift_scan_gamma.dat', g, header=hdr, fmt='%d %.6f %d %.6f %d')
np.savetxt(f'results/kshift_scan_K{args.shift:g}.dat', s, header=hdr, fmt='%d %.6f %d %.6f %d')

N = g[:, 0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
lab = ['supercell Γ', f'shifted K = ({args.shift:g},{args.shift:g},{args.shift:g})·2π/L']
for d, c, m, l in [(g, '#2a78d6', 'o', lab[0]), (s, '#eb6834', 's', lab[1])]:
    ax[0].plot(N, d[:, 1], color=c, marker=m, ms=5, lw=1.8, label=l)
    ax[1].plot(N, -d[:, 3], color=c, marker=m, ms=5, lw=1.8, label=l)
    ax[2].plot(N, d[:, 2], color=c, marker=m, ms=5, lw=1.8, label=l)
ax[0].set_yscale('symlog', linthresh=1); ax[0].set_ylabel('E$_c^{box}$ − CBM$_{bulk}$ (meV)')
ax[1].set_yscale('symlog', linthresh=1); ax[1].set_ylabel('VBM$_{bulk}$ − E$_v^{box}$ (meV)')
ax[2].set_ylabel('degeneracy of the lowest conduction level'); ax[2].set_yticks([2, 4, 6, 8, 10, 12])
for a, t in zip(ax, ['(a) conduction edge of the box', '(b) valence edge of the box',
                     '(c) conduction-edge degeneracy']):
    a.set_xlabel('N (conventional cells per axis)'); a.set_title(t, loc='left')
    a.grid(alpha=0.3); a.legend(fontsize=9)
    sec = a.secondary_xaxis('top', functions=(lambda x: x*A/10, lambda l: l*10/A))
    sec.set_xlabel('box length L (nm)')
fig.tight_layout()
fig.savefig('kshift_box_edges.png', dpi=150); fig.savefig('kshift_box_edges.svg')
print('\nSaved results/kshift_scan_*.dat and kshift_box_edges.png/.svg')
