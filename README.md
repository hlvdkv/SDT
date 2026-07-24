# SDT

SDT predicts RNA base-pair classes, with a lightweight `SDT-Core` model and a RiNALMo-backed `SDT-RiNALMo` model.

## Install

For `SDT-Core`:

```bash
python -m pip install -e .
```

For `SDT-RiNALMo`, use a Python environment with a recent PyTorch build. 

```bash
pip install -e ".[rinalmo]"
```

## Quick Start

Evaluate with `SDT-Core`:

```bash
sdt evaluate \
  --model SDT-Core \
  --checkpoint checkpoints/SDT-Core.pt \
  --evaluation-dir examples/evaluation/sarcin \
  --output outputs/evaluations/SDT-Core-sarcin
```

Evaluate with `SDT-RiNALMo`:

```bash
/opt/anaconda3/bin/python -m sdt evaluate \
  --model SDT-RiNALMo \
  --checkpoint checkpoints/SDT-RiNALMo.pt \
  --evaluation-dir examples/evaluation/sarcin \
  --output outputs/evaluations/SDT-RiNALMo-sarcin \
  --device cpu
```

## Inputs

Prediction accepts a FASTA file, a single `.idx`, or a directory containing `idxs/*.idx`.
Evaluation requires a directory containing both `idxs/*.idx` and `matrices/*.amt`.

Class convention:

- `0` no pair
- `1` canonical pair
- `2..13` noncanonical Leontis-Westhof classes

Noncanonical mapping:

```text
2  tWW
3  tHH
4  tSS
5  tWS/tSW
6  tWH/tHW
7  tHS/tSH
8  cWW
9  cHH
10 cSS
11 cWS/cSW
12 cWH/cHW
13 cHS/cSH
```

## Outputs

Each run writes one output directory with:

- `summary.json`
- `skipped.json`
- `per_molecule.jsonl` for evaluation
- `pairwise_predictions/*.csv`
- `noncanonical_predictions/*.csv`
- `dbseq_predictions/*.dbseq`
- `helix_outputs/*.helix`

The RiNALMo backbone cache is kept under `.cache/sdt/` by default. Override with `SDT_CACHE_DIR` if needed.

