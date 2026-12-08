#!/bin/bash
# MuPE(ML) da pNA a partir de frames do Amber: uma simulação por arquivo frames/rep<N>.rst, uma depois da outra.
# Uso: bash rodar.sh            (teste curto)
#      NS=5 EQUIL=200 bash rodar.sh     (produção: 200 ps de equilíbrio + 5 ns)
# Se for interrompido, rode o mesmo comando de novo: as réplicas prontas são puladas e a interrompida continua.
set -e
cd "$(dirname "$0")"
: "${POLEN_DIR:?defina POLEN_DIR (passo 1 do README)}"
DADOS=$POLEN_DIR/examples/data/pna
NS=${NS:-0.01}          # produção, em ns
EQUIL=${EQUIL:-2}       # equilíbrio, em ps (não é salvo)
GPU=${GPU:-0}

for rst in frames/rep*.rst; do
    nome=$(basename "$rst" .rst)          # rep1, rep2, ...
    saida=sim/$nome
    if [ -f "$saida/done" ]; then echo "$nome: já terminou, pulando"; continue; fi
    mkdir -p "$saida"
    echo "$nome: rodando (log em $saida/run.log)"
    python -m mlmmpol run --embedding mupe-ml \
        --prmtop "$DADOS/pna.prmtop" --coords "$rst" \
        --ml-residues PNA --solute PNA "$DADOS/final.xyz" "$DADOS/final.key" \
        --ligand pna --charge 0 --model mace-off23-small \
        --equil-ps "$EQUIL" --ns "$NS" --seed "${nome#rep}" --device "$GPU" \
        --out "$saida" >> "$saida/run.log" 2>&1
    echo "$nome: $(cat "$saida/done")"
done
