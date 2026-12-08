"""Confere uma ou mais simulações MuPE(ML): temperatura, densidade e g(r) da água em torno de um átomo do ligante.
Também salva <pasta>/prod_inteiro.dcd, com o ligante remontado, para visualizar com <pasta>/topo.pdb.

Uso: python analisar.py sim/rep1 sim/rep2 sim/rep3 [--atomo 8]
--atomo: posição do átomo no ligante, contando de 0 na ordem do final.xyz (pNA: 8 e 9 = O do nitro; 10 e 11 = H do NH2).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('pastas', nargs='+')
ap.add_argument('--atomo', type=int, default=8)
ap.add_argument('--saida', default='analise.png')
args = ap.parse_args()

fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for pasta in map(Path, args.pastas):
    e = np.atleast_1d(np.genfromtxt(pasta / 'energies.csv', delimiter=',', names=True))
    print(f'{pasta}: {len(e)} frames, T = {e["T_K"].mean():.1f} K, densidade = {e["density_gcm3"].mean():.3f} g/cm3')
    ax[0].plot(e['t_ps'], e['T_K'], label=pasta.name)
    ax[1].plot(e['t_ps'], e['density_gcm3'])

    t = md.load(str(pasta / 'prod.dcd'), top=str(pasta / 'topo.pdb'))
    # o prod.dcd traz cada átomo ML dentro da caixa, então o ligante pode aparecer partido: remonta e salva para o VMD
    t.make_molecules_whole(inplace=True)
    t.save_dcd(str(pasta / 'prod_inteiro.dcd'))
    ligante = np.loadtxt(pasta / 'ml_atoms.txt', dtype=int)
    agua_o = [r.atom(0).index for r in t.topology.residues
              if sorted(a.element.symbol for a in r.atoms) == ['H', 'H', 'O']]
    pares = [(ligante[args.atomo], o) for o in agua_o]
    r, g = md.compute_rdf(t, pares, r_range=(0.1, 0.8), bin_width=0.01)
    ax[2].plot(r * 10, g)

ax[0].set(xlabel='tempo (ps)', ylabel='temperatura (K)')
ax[1].set(xlabel='tempo (ps)', ylabel='densidade (g/cm³)')
ax[2].set(xlabel=f'r átomo {args.atomo} do ligante – O da água (Å)', ylabel='g(r)')
ax[0].legend()
fig.tight_layout()
fig.savefig(args.saida, dpi=150)
print('figura:', args.saida)
