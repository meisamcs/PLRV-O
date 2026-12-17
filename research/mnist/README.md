# MNIST: reproduce the procedure

The user’s earlier corrected ZIP is not mounted in this session. This directory contains the recovered source and verified numerical template plus a new, readable teaching runner. It does **not** claim bit-for-bit equivalence with the unavailable ZIP.

## 1. Check the source and accountant

From the repository root:

```bash
python -m pip install -r research/requirements.txt
python -m research.mnist.replay verify
python -m research.mnist.replay smoke
```

`verify` checks the archived training-function hash and recalibrates the ε = 0.05 anchor. `smoke` makes two noisy optimizer steps on synthetic data and reports only a synthetic accuracy. It is not a MNIST result.

## 2. Get the official MNIST IDX files

Place the four standard `train` and `t10k` image/label IDX files (plain or `.gz`) under a local data directory. The archived loader checks IDX headers and payload lengths, makes a fixed public 55,000/5,000 train/validation split, and hashes the exact files and split. It never downloads data automatically.

```bash
python -m research.mnist.replay data-check --data /path/to/mnist/raw
```

## 3. Calibrate a target

```bash
python -m research.mnist.replay prepare --eps 0.2 --out research/mnist/runs/eps_0p2.json
```

The ε = 0.05 anchor has three phases with expected batches `1600, 512, 1600`, update counts `345, 2150, 345`, `m=3`, `k=8`, and `δ=1e-5`. A target above the anchor keeps per-phase clipping, θ, noise shape and update counts fixed. The largest certified proportional batch is selected. At ε = 0.2, the expected batches are `5768, 1845, 5768`. The plan also calibrates a Gaussian baseline on the same phase schedule. A plan is *not* training or accuracy.

## 4. Select LR on validation, then evaluate

The initial plan uses the archived base phase LRs. For SGD, make separate plans with the six candidate multipliers `0.25, 0.5, 0.75, 1, 1.5, 2` using `--lr-multiplier`. Run at least two independent fits for each candidate, then select the strongest *validation* mean. For the final report, make new fits with the selected LR on the same training cohort and evaluate the held-out 10,000-image test set.

```bash
python -m research.mnist.replay run \
  --plan research/mnist/runs/eps_0p2.json \
  --data /path/to/mnist/raw \
  --mechanism plrvo --split validation \
  --device cuda --public-init-seed 731005631 \
  --out research/mnist/results/plrvo_val_1.json

python -m research.mnist.replay run \
  --plan research/mnist/runs/eps_0p2.json \
  --data /path/to/mnist/raw \
  --mechanism gaussian --split validation \
  --device cuda --public-init-seed 731005631 \
  --out research/mnist/results/gaussian_val_1.json
```

Results are written only after a run finishes. Distinct result paths are required. The private sampling/noise seed and RNG state are never saved. The public initialization seed is merely a replicate identifier, not a published private randomness key.

Once at least two distinct seeds are complete for **every** LR candidate, select the LR from validation results only:

```bash
python -m research.select --mechanism plrvo \
  --out research/mnist/results/plrvo_selection.json \
  research/mnist/results/plrvo_val_*.json
```

Repeat independently for Gaussian. The selector checks that all rows have one privacy schedule, mechanism and optimizer and that candidate seeds are distinct. It writes the chosen LR and supporting run IDs; it does not claim the selection itself is privately accounted.

## Caveats

The ideal accountant uses independent Poisson inclusion, add/remove adjacency, global L2 clipping, fresh independent symmetric coordinate noise and a fixed expected-batch normalizer. It describes one run, not the adaptive LR search. The Torch loop is a practical finite-precision implementation and has not been audited as an implementation-level DP guarantee. There is no GPU reproduction in this branch. The historical accuracy table is reference data only.
