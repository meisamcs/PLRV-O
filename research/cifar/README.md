# CIFAR-10: verified source, live privacy plans, pending GPU replay

The dashboard's CIFAR-10 preset uses the recovered **three-phase MNIST-method transfer**: expected batches `1600 / 512 / 1600`, clipping `2.2361871823796178 / 4.090359054436051 / 2.2361871823796178`, and `345 / 2150 / 345` logical steps. It recalibrates the noise for the CIFAR training cohort of `N=45,000`; the MNIST certificate is never reused. The preserved finite accountant is shared with the MNIST and SST-2 dashboard paths.

The December CIFAR package is **not published in this repository** because its cluster scripts and metadata contain private operational details. Its source capture ZIP was `mnist_cifar_method_20261213T031759Z.zip`, SHA-256 `312c92a4f9d42682e68b931c35e5d4e2f78e3ae1e669d5f68f2a26917b169e6f`. The public dashboard contains only the task geometry and generic accounting/import code. The archive remains local with its owner for a controlled reproduction.

The dashboard runs calibration, not the ViT trainer. To reproduce a research result, prepare the public dataset/model and run the original local package's validation and final stages with separate seeds. Keep checkpoints and RNG state outside Git.

The supplied December notes include exploratory CIFAR validation accuracies, but this branch has no corresponding completed GPU result files or matched final test series. The dashboard therefore does not plot those values as verified outcomes.

When a completed `cifar_mnist_method/results/<run_id>/result.json` is available, paste it into the dashboard's **Import a completed run** box. The import bridge checks the row digest, fixed cohort/splits/steps, optimizer, and replays the stated outward interval certificate with the published accountant. It cannot verify the withheld calibration-source checksum, training execution, or model artifacts, and labels the imported row accordingly. The same conversion is available from the command line:

```bash
python -m research.cifar.result_bridge path/to/result.json --out path/to/public_summary.json
```

## Research relationship

The [CCS 2025 PLRV-O paper](https://github.com/datasec-lab/plrvo) supplies the noise mechanism. [On Optimal Hyperparameters for Differentially Private Deep Transfer Learning (ICLR 2026)](https://arxiv.org/abs/2510.20616) motivates task-specific clipping and batch choices in the recovered CIFAR project. It does not replace the PLRV-O privacy accountant or certify the new experiment.
