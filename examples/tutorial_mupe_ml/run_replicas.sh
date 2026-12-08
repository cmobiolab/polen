#!/bin/bash
# MuPE(ML) of pNA from Amber frames: one simulation per frames/rep<N>.rst file, one after the other.
# Usage: bash run_replicas.sh                        (short test)
#        NS=5 EQUIL=200 bash run_replicas.sh         (production: 200 ps of equilibration + 5 ns)
# If interrupted, run the same command again: finished replicas are skipped and the interrupted one continues.
set -e
cd "$(dirname "$0")"
: "${POLEN_DIR:?set POLEN_DIR (step 1 of the README)}"
DATA=$POLEN_DIR/examples/data/pna
NS=${NS:-0.01}          # production, in ns
EQUIL=${EQUIL:-2}       # equilibration, in ps (not saved)
GPU=${GPU:-0}

for rst in frames/rep*.rst; do
    name=$(basename "$rst" .rst)          # rep1, rep2, ...
    out=sim/$name
    if [ -f "$out/done" ]; then echo "$name: already finished, skipping"; continue; fi
    mkdir -p "$out"
    echo "$name: running (log in $out/run.log)"
    python -m mlmmpol run --embedding mupe-ml \
        --prmtop "$DATA/pna.prmtop" --coords "$rst" \
        --ml-residues PNA --solute PNA "$DATA/final.xyz" "$DATA/final.key" \
        --ligand pna --charge 0 --model mace-off23-small \
        --equil-ps "$EQUIL" --ns "$NS" --seed "${name#rep}" --device "$GPU" \
        --out "$out" >> "$out/run.log" 2>&1
    echo "$name: $(cat "$out/done")"
done
