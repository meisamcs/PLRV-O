# SST-2: a small budget before a full experiment

This is a tutorial and pilot scaffold, **not a completed SST-2 result**. The privacy unit is one training sentence. The model is a public pretrained DistilBERT or DistilRoBERTa checkpoint; only LayerNorm and classification-head parameters are trainable. Maximum sequence length defaults to 128. The official GLUE validation split is used for this exploratory pilot. Keep a genuinely held-out final evaluation source for a publication-quality claim.

## Warm-up grid

```bash
python -m pip install -r research/sst2/requirements.txt
python -m research.sst2.experiment plan
```

The plan prints 18 **unrun** Adam candidates: expected batch `256` or `1024`, clip `0.03`, `0.1` or `1.0`, and LR `0.00025`, `0.001` or `0.0025`. At ε = 0.05 and δ = 1e-5, each batch/clip/update schedule needs its own noise calibration; changing only LR does not. Start with one candidate and one run to check memory and throughput, then replicate leading candidates. The default step count is two expected passes through the training cohort.

```bash
python -m research.sst2.experiment run \
  --model distilbert-base-uncased --mechanism plrvo --optimizer adam \
  --epsilon 0.05 --batch 256 --clip 0.1 --lr 0.001 \
  --device cuda --run-id sst2-anchor-001 \
  --out research/sst2/results/anchor_001.json
```

The command downloads the public model and GLUE/SST-2 through their standard Python libraries, calibrates the per-run noise, trains, and then writes a result and a separate `.calibration.json` file. No result appears until training completes. The simple per-example gradient loop may be slow; record GPU type, peak memory and wall time before expanding the grid. It disables dropout while obtaining per-example gradients, so its optimization protocol must be compared consistently across mechanisms.

## Fixed-noise transfer

Pass the selected anchor’s `.calibration.json` file to the next PLRV-O run. The tool holds C, θ, m, k and logical steps fixed, searches a larger expected batch and verifies the new ε bound. For SGD, the supplied LR is the anchor LR and is scaled by `B_new/B_anchor`. For Adam, the supplied LR is tuned directly on validation; its scale is not inherited from the SGD rule.

```bash
python -m research.sst2.experiment run \
  --model distilbert-base-uncased --mechanism plrvo --optimizer adam \
  --epsilon 0.2 --lr 0.001 \
  --anchor-file research/sst2/results/anchor_001.calibration.json \
  --device cuda --run-id sst2-transfer-001 \
  --out research/sst2/results/transfer_001.json
```

Run a Gaussian baseline with the same model, data split, batch schedule, clipping, update count and target `(ε,δ)`, then tune its LR on validation too. The baseline recalibrates its own Gaussian noise. Compare completed run groups with uncertainty and compute cost, not a single best seed.

## Scientific limits

The accountant certifies one ideal continuous run. It excludes privacy cost from private validation/model selection, and does not prove finite-precision sampler security. The standard Torch PRNG is seeded from OS entropy, and the private seed/state is not written to results or committed. The entire transformer path has not been executed in this workspace because `transformers` and `datasets` are absent, and no SST-2 or GPU metric is claimed.
