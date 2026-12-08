"""Check one or more MuPE(ML) simulations: temperature, density and g(r) of water around one atom of the ligand.
Also writes <folder>/prod_whole.dcd, with the ligand made whole, to be visualized with <folder>/topo.pdb.

Usage: python analyze.py sim/rep1 sim/rep2 sim/rep3 [--atom 8]
--atom: position of the atom in the ligand, counting from 0 in the order of final.xyz (pNA: 8 and 9 = nitro O; 10 and
11 = H of NH2).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('folders', nargs='+')
ap.add_argument('--atom', type=int, default=8)
ap.add_argument('--out', default='analysis.png')
args = ap.parse_args()

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for folder in map(Path, args.folders):
    e = np.atleast_1d(np.genfromtxt(folder / 'energies.csv', delimiter=',', names=True))
    print(f'{folder}: {len(e)} frames, T = {e["T_K"].mean():.1f} K, density = {e["density_gcm3"].mean():.3f} g/cm3')
    ax[0].plot(e['t_ps'], e['T_K'], label=folder.name)
    ax[1].plot(e['t_ps'], e['density_gcm3'])

    t = md.load(str(folder / 'prod.dcd'), top=str(folder / 'topo.pdb'))
    # prod.dcd has each ML atom wrapped into the box, so the ligand can look broken: make it whole and save it for VMD
    t.make_molecules_whole(inplace=True)
    t.save_dcd(str(folder / 'prod_whole.dcd'))
    ligand = np.loadtxt(folder / 'ml_atoms.txt', dtype=int)
    water_o = [r.atom(0).index for r in t.topology.residues
               if sorted(a.element.symbol for a in r.atoms) == ['H', 'H', 'O']]
    pairs = [(ligand[args.atom], o) for o in water_o]
    r, g = md.compute_rdf(t, pairs, r_range=(0.1, 0.8), bin_width=0.01)
    ax[2].plot(r * 10, g)

ax[0].set(xlabel='time (ps)', ylabel='temperature (K)')
ax[1].set(xlabel='time (ps)', ylabel='density (g/cm³)')
ax[2].set(xlabel=f'r, ligand atom {args.atom} – water O (Å)', ylabel='g(r)')
ax[0].legend()
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print('figure:', args.out)
