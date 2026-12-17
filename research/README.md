# PLRV-O Research Studio

This extension teaches the *procedure* behind the archived finite-median MNIST result and provides a task-specific SST-2 pilot. It sits alongside, and does not replace, the CCS 2025 implementation in the repository root.

## Start the dashboard

```bash
python -m pip install -r research/requirements.txt
python -m research.server
```

Open `http://127.0.0.1:8765`. The server binds only to loopback. The dashboard runs the accountant when **Run privacy calibration** or **Calculate transfer** is clicked. The chart is a separate historical table from the earlier conversation, clearly marked unverified in this branch. The browser sends the entered numerical parameters to the local process; it does not send training data or read result directories.

## The four ideas

1. **Clip:** each training record contributes a full gradient vector with global L2 norm at most `C`.
2. **Add noise:** the PLRV-O pilot adds independent coordinatewise median-of-three Gamma–Laplace draws (`m=3`, `k=8`) to the clipped *sum*. The SGD update uses `sign(sum + noise)/(12 B θ)`.
3. **Account:** independent Poisson inclusion has probability `q=B/N` per record per logical step. The accountant composes all phases at one Rényi order and converts once to `(ε, δ)`. It replay-checks selected parameters with interval arithmetic.
4. **Optimize:** calibrate a low-ε anchor, freeze `C`, `θ`, `m`, `k`, and steps, then find a larger batch at each new ε. SGD learning-rate candidates scale with `B/B_anchor`; Adam candidates tune their actual LR directly. Choose hyperparameters on validation data and reserve held-out evaluation for final runs.

## Quick commands

```bash
PYTHONPATH=. python -m research.mnist.replay verify
PYTHONPATH=. python -m research.mnist.replay smoke
PYTHONPATH=. python -m research.mnist.replay prepare --eps 0.2 --out research/mnist/runs/eps_0p2.json
PYTHONPATH=. python -m research.sst2.experiment plan
```

The MNIST replay commands and data checks are in [`mnist/README.md`](mnist/README.md). The SST-2 tutorial and optional dependencies are in [`sst2/README.md`](sst2/README.md). Validation evidence is in [`VALIDATION.md`](VALIDATION.md).

After two distinct validation runs per LR candidate, import their result JSON files in the dashboard and choose **Select replicated validation LR**, or use `python -m research.select --mechanism plrvo --out selection.json result1.json result2.json ...`. Selection rejects mixed privacy schedules, mechanisms and optimizers. Its privacy cost is not included in the per-run certificates.

## What a certificate means

The numerical certificate describes **one ideal continuous training run** under the assumptions printed by the dashboard. It does not cover an entire adaptive tuning campaign, private validation or selection, a finite-precision Torch sampler, or a changed training cohort. A fresh run must retain its plan digest, data hashes, privacy upper bound, split, seed count, software versions, and accuracy. Do not publish private sampling/noise RNG state or checkpoints.

## Historical versus fresh evidence

The historical table in `stored/historical_mnist.json` contains accuracy figures reported in the earlier conversation, not newly executed measurements. It says so in the data file and interface. Fresh result JSON is written only after a `run` command finishes. The SST-2 plan lists candidates with `status: unrun`; no superiority claim follows from a plan or calibration alone.
