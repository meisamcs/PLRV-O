# Verification record

## Completed locally

- GitHub source and owner verified as `datasec-lab/plrvo`; the repository was read only.
- Recovered MNIST training function SHA-256 checked against the prior December 13 verification record.
- Preserved finite accountant SHA-256 checked before copying.
- MNIST anchor recalibrated at `N=55,000`, `ε=0.05`, `δ=1e-5`: outward interval certificate verified.
- Fixed-noise transfer at target `ε=0.2` selected batches `[5768,1845,5768]` and passed outward interval replay.
- A two-step synthetic MNIST CPU private-training smoke run completed.
- SST-2 dry-run planner generated 18 unrun low-budget candidate configurations.
- Six focused protocol checks passed (archived hashes, anchor/transfer certificate and frozen fields, SGD/Adam LR rules, historical labeling, private RNG material rejection, and replicated validation LR selection with mixed-schedule rejection).
- Python source compilation and dashboard JavaScript syntax checks passed.
- The dashboard served locally, rendered the historical table, and its MNIST controls returned the verified ε = 0.05 anchor and ε = 0.2 transfer. The SST-2 accountant endpoint returned a verified ε upper bound of approximately 0.0499995 for the default 67,349-record, 256-batch, 527-step warm-up.

## Still required for a scientific result

- Download/check the exact earlier `PLRVO_MNIST_Final_Replay.zip` if byte-identical package comparison is required.
- Execute independent MNIST validation and held-out test runs on a GPU, record all seeds and failures, and compare with Gaussian under the same protocol.
- Install optional transformer/dataset dependencies and run SST-2 pilots. The model, data, accelerator path, cost, and accuracy have not been verified on this machine.
- Treat per-run privacy accounting separately from any privacy cost of private hyperparameter selection or private validation.

No GPU reproduction, SST-2 accuracy, or new superiority result is claimed here.
