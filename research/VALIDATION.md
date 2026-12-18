# Verification record

## Completed locally

- GitHub source and owner verified as `datasec-lab/plrvo`; the repository was read only.
- Recovered MNIST training function SHA-256 checked against the prior December 13 verification record.
- Preserved finite accountant SHA-256 checked before copying.
- MNIST anchor recalibrated at `N=55,000`, `ε=0.05`, `δ=1e-5`: outward interval certificate verified.
- Fixed-noise transfer at target `ε=0.2` selected batches `[5768,1845,5768]` and passed outward interval replay.
- A two-step synthetic MNIST CPU private-training smoke run completed.
- SST-2 dry-run planner generated 18 unrun low-budget candidate configurations.
- Twelve focused active-platform checks passed: the prior six protocol checks, four task-declaration/source checks, and two synthetic CIFAR result-import checks.
- The recovered CIFAR package's 21 files matched its original `PACKAGE_SHA256.json` locally. Twenty-five recovered calibration, controller, and CPU runner tests passed. The package is withheld from the public branch because it contains private cluster details. The full environment gate cannot run here because pinned optional dependencies and public ViT/data artifacts are absent.
- The shared finite accountant SHA-256 `3b46924c5344313aa4454cf73286cd8b776b80198897c55bf278571dca9115e5` was used by all three dashboard task paths. The CIFAR three-phase `N=45,000`, `ε=0.05` declaration reproduced upper bound `0.04999968884999635`; its `ε=0.2` fixed-noise transfer was interval verified at upper bound `0.199992621` (rounded display).
- Python source compilation and dashboard JavaScript syntax checks passed.
- The dashboard served locally, rendered the historical MNIST table, and its CIFAR-10 controls returned the interval-verified anchor and transfer above. MNIST controls returned the verified ε = 0.05 anchor and ε = 0.2 transfer. The SST-2 accountant endpoint returned a verified ε upper bound of approximately 0.0499995 for the default 67,349-record, 256-batch, 527-step warm-up.
- Final local HTTP checks passed: `/api/catalog` listed all three tasks, `/api/calibrate` returned the CIFAR three-phase certificate, and a synthetic in-memory CIFAR result passed `/api/normalize-cifar` then `/api/validate-result`. The synthetic accuracy was test data and is not stored or shown as a scientific result. The public import bridge replays the interval bound but cannot verify the withheld calibration-source checksum.

## Still required for a scientific result

- Download/check the exact earlier `PLRVO_MNIST_Final_Replay.zip` if byte-identical package comparison is required.
- Execute independent MNIST validation and held-out test runs on a GPU, record all seeds and failures, and compare with Gaussian under the same protocol.
- Supply completed CIFAR runner `result.json` and model artifacts for source/data verification and matched final-test analysis. The December capture contains source and calibration manifests, not the full GPU result series.
- Install optional transformer/dataset dependencies and run SST-2 pilots. The model, data, accelerator path, cost, and accuracy have not been verified on this machine.
- Treat per-run privacy accounting separately from any privacy cost of private hyperparameter selection or private validation.

No GPU reproduction, SST-2 accuracy, or new superiority result is claimed here.
