# Tutorial: MuPE(FF) from Amber frames

In this tutorial you take frames of a classical Amber simulation (`.rst`) and start an ML/MM simulation with POLEN from
each of them. The system is p-nitroaniline (pNA) in water, small enough to test in minutes.

**What MuPE(FF) is:** the ligand is described by a machine-learning potential (MACE), and the water, ions and protein by
the polarizable AMOEBA force field. The ligand interacts with its environment through its own AMOEBA multipoles and
polarizabilities, and the two polarize each other. In [MuPE(ML)](../tutorial_mupe_ml/README.md), a neural network
predicts these multipoles at every step instead.

```
Amber frame (.rst) ──► conversion to AMOEBA ──► minimization ──► equilibration ──► production
                       └───────────────── all done by a single command ─────────────────┘
```

## Before you start: what your ligand needs

MuPE(FF) needs no trained network for the ligand, so it is not limited to the molecules of the paper. The ligand needs:

- **AMOEBA parameters** from Poltype 2 (`final.xyz` and `final.key`), with the atoms in the same order as in the prmtop;
- **a MACE model that covers it**:

| Ligand | `--model` | `--charge` |
|---|---|---|
| neutral organic molecule | `mace-off23-small` | `0` |
| ion | `mace-omol-0-extra-large` | total charge of the ligand |

The ML region must be made of whole molecules. Highly charged, flexible ligands (such as Mg²⁺·ATP) can become unstable
with MuPE(FF): see the [limitations](../../docs/limitations.md).

## 1. Set up the terminal

With POLEN installed ([docs/installation.md](../../docs/installation.md)), do this in every new terminal:

```bash
conda activate mlmm-pol
export POLEN_DIR=/path/to/polen                      # folder that contains mlmmpol/ and examples/
export PYTHONPATH=$POLEN_DIR:$PYTHONPATH
export MLMMPOL_BIO18=/path/to/poltype2/ParameterFiles/amoebabio18.prm
export MLMMPOL_PDBXYZ=/path/to/tinker/bin/pdbxyz     # only for systems with a protein
```

Test it:

```bash
python -c "import mlmmpol as p; p.load_plugin(); print('plugin OK')"
nvidia-smi                      # is there a free GPU?
```

Copy this folder to your own area and work on the copy:

```bash
cp -r $POLEN_DIR/examples/tutorial_mupe_ff ~/tutorial_mupe_ff
cd ~/tutorial_mupe_ff
```

## 2. The input files

| File | What it is | Where it is |
|---|---|---|
| `pna.prmtop` | Amber topology | `$POLEN_DIR/examples/data/pna/` |
| `rep1.rst`, `rep2.rst`, `rep3.rst` | last frame of three 100 ns Amber replicas | `frames/` |
| `final.xyz`, `final.key` | AMOEBA parameters of the ligand, made with Poltype 2 | `$POLEN_DIR/examples/data/pna/` |

The `.rst` that `pmemd` writes at the end of a run can be used directly, without conversion. Only the positions and the
box are used: the velocities are drawn again.

**To take frames from the middle of a trajectory**, use `cpptraj`. This example takes frames 2000, 6000 and 10000:

```
parm pna.prmtop
trajin prod.nc 2000 last 4000
autoimage
trajout frame.rst restartnc
run
```

Save it as `extract.in`, run `cpptraj -i extract.in` and rename `frame.rst.1`, `frame.rst.2`, ... to `rep1.rst`,
`rep2.rst`, ...

## 3. Run one frame

```bash
D=$POLEN_DIR/examples/data/pna
python -m mlmmpol run --embedding mupe-ff \
    --prmtop $D/pna.prmtop --coords frames/rep1.rst \
    --ml-residues PNA --solute PNA $D/final.xyz $D/final.key \
    --charge 0 --model mace-off23-small \
    --equil-ps 2 --ns 0.01 --seed 1 --device 0 \
    --out test/rep1
```

| Option | Meaning |
|---|---|
| `--prmtop`, `--coords` | Amber topology and frame |
| `--ml-residues PNA` | name, in the prmtop, of the residue that becomes the ML region |
| `--solute PNA final.xyz final.key` | AMOEBA parameters of that residue |
| `--charge`, `--model` | total charge of the ligand and MACE model (table above) |
| `--equil-ps 2` | equilibration in ps (not saved) |
| `--ns 0.01` | production in ns (here, 10 ps) |
| `--seed 1` | seed of the velocities: use a different one for each replica |
| `--device 0` | GPU number |
| `--out` | output folder: use one per simulation |

The default is NPT at 300 K and 1 bar, with a 1 fs time step. PyTorch prints several `Warning` messages, which you can
ignore. These are the lines that matter:

```
mupe-ff: 16 ML atoms, 6196 particles
bounded L-BFGS (±0.3 Å): E 2557.3 -> -111558.2 kJ/mol, ...
finished: ... ns/day
```

Check that the number of ML atoms is that of your ligand (pNA has 16). The total is smaller than in the prmtop (8252)
because the fourth point of OPC water does not exist in AMOEBA.

On a free RTX 5070, pNA runs at about 15 ns/day and this test takes some 1 to 2 minutes. If the GPU is shared with
another job, expect twice as long or more.

## 4. Run all the replicas

The script `run_replicas.sh` repeats the command of step 3 for each `frames/rep<N>.rst`:

```bash
bash run_replicas.sh                 # test: 2 ps of equilibration + 10 ps per replica
```

When the test looks right, delete its `sim/` folder and run the production, with the protocol of the paper:

```bash
NS=5 EQUIL=200 GPU=0 nohup bash run_replicas.sh > run_replicas.log 2>&1 &
```

This takes about 8 hours per replica on a free GPU. To follow it: `tail -n 2 sim/rep1/energies.csv`.

**If the simulation is interrupted**, run the same command, with the same `NS` and `EQUIL`. The replica continues from
the last checkpoint, written every 50 ps of production. If it stopped before the first one, it starts over.

> **Careful:** the command of step 3 **overwrites** a finished simulation if you repeat the same `--out`.
> `run_replicas.sh` avoids this by skipping the folders that contain the file `done`.

## 5. Check the results

Each `sim/rep<N>/` folder has:

| File | Contents |
|---|---|
| `energies.csv` | time, energies, temperature, volume and density, every 1 ps |
| `prod.dcd`, `topo.pdb` | trajectory (1 frame per ps) and the topology to open it |
| `ml_atoms.txt` | indices of the ligand atoms, counting from 0 |
| `final.xml` | final state |
| `done` | only exists if the run finished; contains the speed |
| `run.log` | program messages (created by `run_replicas.sh`) |

```bash
python analyze.py sim/rep1 sim/rep2 sim/rep3
```

The script prints the averages and makes `analysis.png`, with the temperature, the density and the g(r) of the water
oxygen around one nitro oxygen. For another atom, use `--atom` (for example, `--atom 10` is an H of the NH₂).

What to expect:

- **Temperature** around 300 K. In the short test it starts below 300 K, because the system comes out of the
  minimization and 2 ps are not enough to heat it. In production, with 200 ps of equilibration, this should not appear.
- **Density** close to 1.0 g/cm³, with no upward or downward trend.
- **g(r)** very noisy in the test: 10 frames only show that the script works.

**To visualize**, use `prod_whole.dcd`, which `analyze.py` creates: `vmd topo.pdb prod_whole.dcd`. In the original
`prod.dcd` the ligand can look broken across two sides of the box. This only comes from how the coordinates are written;
the simulation is right.

**Use the atom order of `topo.pdb`, not that of the prmtop.** The conversion to AMOEBA changes the indices, and the
ligand appears as `UNK`. To select it, use `ml_atoms.txt`.

## 6. With a protein

The command is the same. The files, the charge and the MACE model change, and `MLMMPOL_PDBXYZ` becomes necessary.
Example with trypsin–benzamidinium:

```bash
D=$POLEN_DIR/examples/data/trypsin_ben
python -m mlmmpol run --embedding mupe-ff \
    --prmtop $D/trypsin_ben.prmtop --coords $D/trypsin_ben.rst7 \
    --ml-residues BEN --solute BEN $D/final.xyz $D/final.key \
    --charge 1 --model mace-omol-0-extra-large \
    --equil-ps 2 --ns 0.005 --seed 1 --out test/trypsin
```

Expect about 3 ns/day on a free RTX 5070. `analyze.py` also works here, but choose `--atom` by looking at the
`final.xyz` of the ligand.

## 7. With your own system

1. Build the system with tleap and equilibrate it in Amber, as usual. Water and Na⁺, Cl⁻, Mg²⁺ and Ca²⁺ are converted
   automatically.
2. Run Poltype 2 on the ligand, starting from the same mol2/sdf used for the prmtop, so that the atom order is the same.
3. Put your frames in `frames/` as `rep1.rst`, `rep2.rst`, ...
4. In `run_replicas.sh`, change the files (`--prmtop`, `--solute`), the residue name (`PNA`, in `--ml-residues` and
   `--solute`), `--charge` and `--model`.
5. Run the short test and check it (step 5) before starting the production.

## Common problems

| Message or symptom | What to do |
|---|---|
| `No module named mlmmpol` | `PYTHONPATH` is missing (step 1) |
| `set MLMMPOL_BIO18 ...` | use the `amoebabio18.prm` that comes with Poltype 2; other copies number the ions differently |
| `Tinker's pdbxyz not found` | set `MLMMPOL_PDBXYZ` |
| `MLPol plugin not found` | the plugin was not built in this copy of POLEN; see the installation page or set `MLPOL_PLUGIN_DIR` |
| `AssertionError: ('PNA', ...)` | the ligand in the prmtop and `final.xyz` have different numbers of atoms |
| `ValueError: cannot call ... on size 0 inputs` | the name in `--ml-residues` does not exist in the prmtop |
| very positive energy or `NaN` right at the start | check that the **order** of the ligand atoms is the same in the prmtop and in `final.xyz` (the program only checks the number), and that the frame comes from an equilibrated simulation |
| `out of memory` | another simulation is using the GPU; check with `nvidia-smi` and change `--device` |

## Learn more

[Concepts](../../docs/concepts.md), [user guide](../../docs/user_guide.md), [limitations](../../docs/limitations.md) and
the [MuPE(ML) tutorial](../tutorial_mupe_ml/README.md).
