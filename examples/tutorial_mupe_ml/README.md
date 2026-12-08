# Tutorial: MuPE(ML) a partir de frames do Amber

Neste tutorial você pega frames de uma dinâmica clássica do Amber (`.rst`) e roda, a partir de cada um, uma simulação
ML/MM com o POLEN. O sistema é a p-nitroanilina (pNA) em água, pequeno o bastante para testar em minutos.

**O que é MuPE(ML):** o ligante é descrito por um potencial de machine learning (MACE), e a água, os íons e a proteína
pelo campo de força polarizável AMOEBA. A cada passo, uma rede neural (a "cabeça") prevê os multipolos e a
polarizabilidade do ligante, e o ligante e o ambiente se polarizam mutuamente.

```
frame do Amber (.rst) ──► conversão para AMOEBA ──► minimização ──► equilíbrio ──► produção
                          └──────────── tudo feito por um único comando ────────────┘
```

## Antes de começar: o seu ligante é suportado?

A cabeça só vale para as moléculas em que foi treinada:

| Ligante | `--ligand` | `--charge` | `--model` |
|---|---|---|---|
| p-nitroanilina (pNA) | `pna` | `0` | `mace-off23-small` |
| benzamidínio | `ben` | `1` | `mace-omol-0-extra-large` |
| TBB⁻ (tetrabromobenzotriazolato) | `tbb` | `-1` | `mace-omol-0-extra-large` |

**Para outra molécula, pare aqui e fale com o responsável pelo POLEN.** É preciso treinar uma cabeça nova. Usar o
`--ligand` de outra molécula, ou `--no-ml-vdw` para contornar o erro, pode rodar e dar um resultado sem sentido.

## 1. Preparar o terminal

Com o POLEN instalado ([docs/installation.md](../../docs/installation.md)), faça isto em cada terminal novo:

```bash
conda activate mlmm-pol
export POLEN_DIR=/caminho/para/polen                 # pasta que contém mlmmpol/ e examples/
export PYTHONPATH=$POLEN_DIR:$PYTHONPATH
export MLMMPOL_BIO18=/caminho/para/poltype2/ParameterFiles/amoebabio18.prm
export MLMMPOL_PDBXYZ=/caminho/para/tinker/bin/pdbxyz    # só para sistemas com proteína
```

Teste:

```bash
python -c "import mlmmpol as p; p.load_plugin(); print(p.available_ligands())"    # ['ben', 'pna', 'tbb']
nvidia-smi                                                                        # há uma GPU livre?
```

Copie esta pasta para a sua área e trabalhe na cópia:

```bash
cp -r $POLEN_DIR/examples/tutorial_mupe_ml ~/tutorial_mupe_ml
cd ~/tutorial_mupe_ml
```

## 2. Os arquivos de entrada

| Arquivo | O que é | Onde está |
|---|---|---|
| `pna.prmtop` | topologia do Amber | `$POLEN_DIR/examples/data/pna/` |
| `rep1.rst`, `rep2.rst`, `rep3.rst` | último frame de três réplicas de 100 ns no Amber | `frames/` |
| `final.xyz`, `final.key` | parâmetros AMOEBA do ligante, feitos com o Poltype 2 | `$POLEN_DIR/examples/data/pna/` |

O `.rst` que o `pmemd` escreve no fim da dinâmica pode ser usado direto, sem converter. Só as posições e a caixa são
aproveitadas: as velocidades são sorteadas de novo.

**Para tirar frames do meio de uma trajetória**, use o `cpptraj`. Este exemplo pega os frames 2000, 6000 e 10000:

```
parm pna.prmtop
trajin prod.nc 2000 last 4000
autoimage
trajout frame.rst restartnc
run
```

Salve como `extrair.in`, rode `cpptraj -i extrair.in` e renomeie `frame.rst.1`, `frame.rst.2`, ... para `rep1.rst`,
`rep2.rst`, ...

## 3. Rodar um frame

```bash
D=$POLEN_DIR/examples/data/pna
python -m mlmmpol run --embedding mupe-ml \
    --prmtop $D/pna.prmtop --coords frames/rep1.rst \
    --ml-residues PNA --solute PNA $D/final.xyz $D/final.key \
    --ligand pna --charge 0 --model mace-off23-small \
    --equil-ps 2 --ns 0.01 --seed 1 --device 0 \
    --out teste/rep1
```

| Opção | Significado |
|---|---|
| `--prmtop`, `--coords` | topologia e frame do Amber |
| `--ml-residues PNA` | nome do resíduo, no prmtop, que vira a região ML |
| `--solute PNA final.xyz final.key` | parâmetros AMOEBA desse resíduo |
| `--ligand`, `--charge`, `--model` | os valores da tabela de ligantes |
| `--equil-ps 2` | equilíbrio em ps (não é salvo) |
| `--ns 0.01` | produção em ns (aqui, 10 ps) |
| `--seed 1` | semente das velocidades: use uma diferente por réplica |
| `--device 0` | número da GPU |
| `--out` | pasta de saída: use uma por simulação |

O padrão é NPT a 300 K e 1 bar, com passo de 1 fs. Aparecem vários `Warning` do PyTorch, que podem ser ignorados. As
linhas que importam são estas:

```
mupe-ml: 16 ML atoms, 6196 particles
bounded L-BFGS (±0.3 Å): E 2392.8 -> -111459.9 kJ/mol, ...
finished: ... ns/day
```

Confira se o número de átomos ML é o do seu ligante (a pNA tem 16). O total é menor que o do prmtop (8252) porque o
quarto ponto da água OPC não existe no AMOEBA.

Numa RTX 5070 livre, a pNA faz cerca de 9 ns/dia e este teste leva uns 2 a 3 minutos. Com a GPU dividida com outro
cálculo, espere o dobro ou mais.

## 4. Rodar todas as réplicas

O script `rodar.sh` repete o comando do passo 3 para cada `frames/rep<N>.rst`:

```bash
bash rodar.sh                        # teste: 2 ps de equilíbrio + 10 ps por réplica
```

Quando o teste estiver certo, apague a pasta `sim/` do teste e rode a produção, com o protocolo do artigo:

```bash
NS=5 EQUIL=200 GPU=0 nohup bash rodar.sh > rodar.log 2>&1 &
```

São cerca de 14 horas por réplica numa GPU livre. Para acompanhar: `tail -n 2 sim/rep1/energies.csv`.

**Se a simulação for interrompida**, rode o mesmo comando, com os mesmos `NS` e `EQUIL`. A réplica continua do último
checkpoint, gravado a cada 50 ps de produção. Se parou antes do primeiro, ela recomeça do início.

> **Cuidado:** o comando do passo 3 **sobrescreve** uma simulação que já terminou se você repetir o mesmo `--out`. O
> `rodar.sh` evita isso pulando as pastas que têm o arquivo `done`.

## 5. Conferir o resultado

Cada pasta `sim/rep<N>/` tem:

| Arquivo | Conteúdo |
|---|---|
| `energies.csv` | tempo, energias, temperatura, volume e densidade, a cada 1 ps |
| `prod.dcd`, `topo.pdb` | trajetória (1 frame por ps) e a topologia para abri-la |
| `ml_atoms.txt` | índices dos átomos do ligante, contando de 0 |
| `final.xml` | estado final |
| `done` | só existe se terminou; contém a velocidade |
| `run.log` | mensagens do programa (criado pelo `rodar.sh`) |

```bash
python analisar.py sim/rep1 sim/rep2 sim/rep3
```

O script imprime as médias e gera `analise.png`, com a temperatura, a densidade e a g(r) do oxigênio da água em torno
de um oxigênio do nitro. Para outro átomo, use `--atomo` (por exemplo, `--atomo 10` é um H do NH₂).

O que esperar:

- **Temperatura** em torno de 300 K. No teste curto ela fica em 285–295 K, porque o sistema sai da minimização e 2 ps
  não bastam para aquecer. Na produção, com 200 ps de equilíbrio, isso não deve aparecer.
- **Densidade** perto de 1,0 g/cm³, sem tendência de subir ou descer.
- **g(r)** muito ruidosa no teste: 10 frames só servem para ver se o script funciona.

**Para visualizar**, use o `prod_inteiro.dcd`, que o `analisar.py` cria: `vmd topo.pdb prod_inteiro.dcd`. No `prod.dcd`
original o ligante pode aparecer partido entre dois lados da caixa. É só efeito de como as coordenadas são gravadas; a
simulação está certa.

**Use a ordem de átomos do `topo.pdb`, não a do prmtop.** A conversão para AMOEBA muda os índices, e o ligante aparece
como `UNK`. Para selecioná-lo, use o `ml_atoms.txt`.

## 6. Com proteína

O comando é o mesmo. Mudam os arquivos e os valores da tabela de ligantes, e o `MLMMPOL_PDBXYZ` passa a ser necessário.
Exemplo com tripsina–benzamidínio:

```bash
D=$POLEN_DIR/examples/data/trypsin_ben
python -m mlmmpol run --embedding mupe-ml \
    --prmtop $D/trypsin_ben.prmtop --coords $D/trypsin_ben.rst7 \
    --ml-residues BEN --solute BEN $D/final.xyz $D/final.key \
    --ligand ben --charge 1 --model mace-omol-0-extra-large \
    --equil-ps 2 --ns 0.005 --seed 1 --out teste/tripsina
```

Conte com cerca de 3 ns/dia numa RTX 5070 livre. O `analisar.py` também funciona aqui, mas escolha o `--atomo` olhando o
`final.xyz` do ligante.

## Problemas comuns

| Mensagem ou sintoma | O que fazer |
|---|---|
| `No module named mlmmpol` | faltou o `PYTHONPATH` (passo 1) |
| `set MLMMPOL_BIO18 ...` | use o `amoebabio18.prm` que vem com o Poltype 2; outras cópias numeram os íons de outro jeito |
| `Tinker's pdbxyz not found` | defina `MLMMPOL_PDBXYZ` |
| `MLPol plugin not found` | o plugin não foi compilado nessa cópia do POLEN; veja a instalação ou defina `MLPOL_PLUGIN_DIR` |
| `preset ... has an ML–MM vdW refit for [...]` | `--ligand` ausente ou errado; veja a tabela de ligantes |
| `AssertionError: ('PNA', ...)` | o ligante do prmtop e o `final.xyz` têm números de átomos diferentes |
| `ValueError: cannot call ... on size 0 inputs` | o nome em `--ml-residues` não existe no prmtop |
| energia muito positiva ou `NaN` logo no início | confira se a **ordem** dos átomos do ligante é a mesma no prmtop e no `final.xyz` (o programa só confere o número), e se o frame veio de uma dinâmica equilibrada |
| `out of memory` | outra simulação está usando a GPU; veja com `nvidia-smi` e troque o `--device` |

## Exercícios

1. Rode o teste com as três réplicas e compare a temperatura e a densidade.
2. Repita o passo 3 com `--embedding mupe-ff` e outro `--out`. Nesse modo os multipolos do ligante vêm do campo de força,
   não da rede. Compare as velocidades nos arquivos `done`.
3. Com as produções de 5 ns prontas, compare a g(r) dos átomos 8 (O do nitro) e 10 (H do NH₂). Onde está o primeiro
   pico de cada uma, e qual ligação de hidrogênio é mais curta?

Para saber mais: [conceitos](../../docs/concepts.md), [guia do usuário](../../docs/user_guide.md) e
[limitações](../../docs/limitations.md).
