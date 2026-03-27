# QSANN PennyLane Reimplementation

This repository contains a PennyLane + PyTorch reimplementation of the paper `Quantum Self-Attention Neural Networks for Text Classification`.

## Status

- `MC`: supported and reproduced successfully.
- `RP`: supported, but still under tuning to match the paper more closely.
- `Amazon`: supported through deterministic sampling from the provided fastText review files.
- `Yelp`: supported through a derived binary sentiment task from star ratings.
- `IMDb`: currently blocked because the provided files are IMDb metadata tables, not sentiment review data.

Important note:
- The provided `Amazon` and `Yelp` sources are not the exact packaged 1000-sentence datasets used in the paper, so those experiments should be treated as reimplementation-plus-adaptation unless the exact paper datasets are supplied.

## Layout

```text
src/qsann_repro/
  config.py
  data.py
  models.py
  run_experiments.py
  train.py
requirements.txt
pyproject.toml
```

## Setup

Create a virtual environment, activate it, and install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -e .
```

After the editable install, all commands below work with plain `python`.

## Single Runs

Run `MC` with `QSANN`:

```bash
python -m qsann_repro.train --dataset mc --model qsann --epochs 40 --device cpu
```

Run `MC` with `CSANN`:

```bash
python -m qsann_repro.train --dataset mc --model csann --epochs 40 --device cpu
```

Run `Amazon` with `QSANN`:

```bash
python -m qsann_repro.train --dataset amazon --model qsann --device cpu --sample-size 1000
```

## Multi-Seed Experiments

The experiment runner executes repeated runs, parses the `final_test` line, prints aggregate summaries, and writes CSV output.

Example:

```bash
python -m qsann_repro.run_experiments --datasets mc rp --models csann qsann --seeds 1 2 3 4 5 6 7 8 9 --device cpu --output results/table2_mc_rp.csv
```

Smaller smoke run:

```bash
python -m qsann_repro.run_experiments --datasets amazon --models naive csann qsann --seeds 1 2 3 --device cpu --sample-size 1000 --output results/amazon_smoke.csv
```

## Parameter Counting

The paper does not count encoder or embedding-style input representation parameters when reporting model size.

This project tracks two useful counts:

- `paper_style_params`: excludes embedding parameters and is the number to compare against the paper tables.
- `total_params`: counts all trainable parameters in the actual implementation.

For `MC` with `QSANN`:

- `paper_style_params = 25`
- `total_params = vocab_size * 6 + 25`

## Notes On Faithfulness

This implementation is close to the paper in the following ways:

- same core `MC`/`RP` hyperparameters from Table I
- shallow variational circuits with the same encoder/query/key/value structure
- GPQSA attention based on measured query/key outputs
- paper-style small random initialization

Remaining differences from the original Paddle Quantum implementation:

- PennyLane is used instead of Paddle Quantum
- the observable bank for the value vector is a practical reconstruction
- `Amazon` and `Yelp` currently use adapted data pipelines from the files available in this repository
- `IMDb` is not runnable until sentiment-review data is supplied
