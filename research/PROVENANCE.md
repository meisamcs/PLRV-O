# Source provenance and attribution

## Upstream

- Verified public source: [`datasec-lab/plrvo`](https://github.com/datasec-lab/plrvo), default branch `main`, observed tree/commit `9090390ec6339bf00db80c1b17e2ff1e66a22650` on 2026-12-17.
- The original repository describes the CCS 2025 paper, retains its original README acknowledgements, and contains an MIT license under `Auditing/LICENSE` for that component. There is no root `LICENSE` at the observed revision; this extension does not imply that the Auditing license covers every upstream file.
- The original `Computer_Vision`, `NLP`, `Parameter_Finder`, `Auditing`, `Heterogeneous_Setting`, `Assets`, and `.github` paths are not changed by this extension.

## Recovered MNIST sources

The referenced `PLRVO_MNIST_Final_Replay.zip` was **not mounted at `/mnt/data`** in this workspace and could not be compared byte-for-byte. The source below was recovered from the user's local December 13 archive and its hashes were checked again before packaging:

| File in this extension | SHA-256 before extension edits | Role |
|---|---|---|
| `mnist/archived_training_function.py` | `e556e089f817aeaf5e9663573dfd7ce034ec9ac1a6f7f89b51637dc448eae1bb` | Executed historical training function text |
| `mnist/sgn.py` | `883bc50f745f5bbb289d97f4e06e20256187a2bf02737ae9ae02f8e4a57e6146` | Archived MNIST trainer source |
| `mnist/lap2.py` | `b13bfeb6cb80d9efeb0d5eb729d7655314313124e04a9e94ef50484f1bc732d1` | Archived comparison source |
| `mnist/curve.py` | `a22c49837713eaa707a0562e0933e088dfe50bf03d1918d9b59da55bc9377b06` | Archived curve source |
| `engine/finite_accounting.py` | `3b46924c5344313aa4454cf73286cd8b776b80198897c55bf278571dca9115e5` | Preserved finite-median accountant |

`mnist/source_template.json` records the archived `N=55,000`, three phase `B/C/T/θ/LR` template. `mnist/calibration.py` was adapted only to load the unchanged accountant from this extension's folder; the file verifies its own current digest at runtime. The new `mnist/replay.py` and `mnist/private_step.py` are a readable teaching implementation, **not a byte-identical replay of the unavailable ZIP**. Original source files are kept separately for audit and comparison.

The earlier conversation reported the historical MNIST accuracy table. Those numbers are shown as *historical reported values*, not as independent reproduction. The conversation also reported a CPU smoke check for its ZIP. This branch's own checks are recorded separately in `VALIDATION.md`.

## Recovered December CIFAR method

The referenced conversation attached `mnist_cifar_method_20261213T031759Z.zip` (SHA-256 `312c92a4f9d42682e68b931c35e5d4e2f78e3ae1e669d5f68f2a26917b169e6f`). Its source capture lists 232 text entries from MNIST and CIFAR work trees. The active CIFAR three-phase controller was recovered separately from the local December 13 package. Its 21 source checksums and 25 data-free tests passed locally. The archive is **not committed**: its cluster scripts and metadata include private operational details. The public branch includes the task geometry, shared accountant, and a result-import bridge that independently replays the stated interval bound. This bridge cannot verify the withheld calibration-source checksum. Raw data, trained tensors, private checkpoints and RNG state are not committed.

The December CIFAR configuration cites [arXiv:2510.20616](https://arxiv.org/abs/2510.20616), identified as an ICLR 2026 study of clipping and batch selection. That study informed task-specific experimental design; it is not the source of the PLRV-O mechanism or its privacy certificate.
