"""Lightweight SST-2 head/LayerNorm pilot. No experiment runs on import."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
import importlib.metadata

from research.engine import finite_accounting as accountant
from research.engine import protocol
from research.mnist.private_step import private_train

MODELS = ("distilbert-base-uncased", "distilroberta-base")


def candidates(n=67349, expected_passes=2):
    return [{"batch": b, "clip": c, "adam_lr": lr,
             "steps": math.ceil(expected_passes * n / b), "status": "unrun"}
            for b in (256, 1024) for c in (.03, .1, 1.0)
            for lr in (.00025, .001, .0025)]


def data(model_name, length=128):
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        import torch
    except ImportError as exc:
        raise RuntimeError("Install research/sst2/requirements.txt first") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dataset = load_dataset("glue", "sst2")
    def encode(part):
        token = tokenizer(part["sentence"], max_length=length, truncation=True,
                          padding="max_length", return_tensors="pt")
        x = torch.stack((token["input_ids"], token["attention_mask"]), dim=1)
        y = torch.tensor(part["label"], dtype=torch.long)
        return x, y
    return encode(dataset["train"]), encode(dataset["validation"])


def model(name):
    try:
        import torch
        from transformers import AutoModelForSequenceClassification
    except ImportError as exc:
        raise RuntimeError("Install research/sst2/requirements.txt first") from exc
    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
            for key, value in self.base.named_parameters():
                value.requires_grad_(any(term in key for term in
                                         ("LayerNorm", "layer_norm", "classifier", "pre_classifier")))
            if not any(p.requires_grad for p in self.base.parameters()):
                raise ValueError("No head or LayerNorm weights selected")
        def forward(self, packed):
            return self.base(input_ids=packed[:, 0, :].long(),
                             attention_mask=packed[:, 1, :].long()).logits
    return Wrapper()


def run(args):
    import torch
    (x, y), (vx, vy) = data(args.model, args.length)
    n = len(x)
    if args.anchor_file:
        envelope = json.loads(Path(args.anchor_file).read_text())
        if envelope["model"] != args.model or envelope["length"] != args.length or envelope["n"] != n:
            raise ValueError("Anchor model, tokenizer length or cohort changed")
        anchor = envelope["calibration"]
        if anchor["input"]["N"] != n:
            raise ValueError("SST-2 cohort changed; recalibrate the anchor")
        if str(args.delta) != str(anchor["input"]["delta"]):
            raise ValueError("Anchor delta changed")
        moved = protocol.transfer(anchor, args.epsilon)
        if moved["status"] != "calibrated":
            raise ValueError("The fixed-noise path ended before this target")
        batch, theta = moved["batch"], moved["phase"]["theta"]
        clip, steps = moved["phase"]["C"], moved["phase"]["T"]
        plrvo = moved["phase"]
        plrvo_certificate = moved["certificate"]
        anchor_batch = anchor["arms"]["plrvo_sgn"]["phases"][0]["B"]
    else:
        batch, clip = args.batch, args.clip
        steps = args.steps or math.ceil(2 * n / batch)
        anchor = protocol.warmup(n=n, batch=batch, clip=clip, steps=steps,
                                 epsilon=args.epsilon, delta=args.delta)
        plrvo = anchor["arms"]["plrvo_sgn"]["phases"][0]
        plrvo_certificate = anchor["arms"]["plrvo_sgn"]["privacy_certificate"]
        anchor_batch = batch
    if args.mechanism == "plrvo":
        phase = dict(plrvo)
        certificate = plrvo_certificate
    else:
        spec = {"name": "sst2-gaussian-matched-schedule", "N": n,
                "epsilon": str(args.epsilon), "delta": str(args.delta),
                "phases": [{"B": batch, "C": str(clip), "T": steps}]}
        gaussian = accountant.calibrate_plan(spec)["arms"]["gaussian_std"]
        phase = dict(gaussian["phases"][0])
        certificate = gaussian["privacy_certificate"]
    if not certificate["verified"]:
        raise ArithmeticError("Privacy certificate failed")
    # LR is tuned on validation, not selected by the accountant.
    phase["lr"] = (args.lr * batch / anchor_batch if args.optimizer == "sgd" else args.lr)
    torch.manual_seed(args.public_init_seed)
    net = model(args.model)
    net.eval()  # Disable dropout for stable per-example gradients.
    start = time.monotonic()
    measurements = private_train(net, x, y, vx, vy, [phase],
                                 mechanism=args.mechanism, optimizer=args.optimizer,
                                 microbatch=args.microbatch, device=args.device)
    config = {"model": args.model, "dataset": "GLUE/SST-2", "n": n,
              "mechanism": args.mechanism, "optimizer": args.optimizer,
              "epsilon": str(args.epsilon), "delta": str(args.delta),
              "phase": phase, "length": args.length,
              "accounted_epsilon_upper": certificate["epsilon_upper_float_rounded_up"]}
    output = {"status": "completed", "split": "validation", "run_id": args.run_id,
              "config_sha256": protocol.digest(config), "configuration": config,
              "mechanism": args.mechanism, "optimizer": args.optimizer, "lr": phase["lr"],
              "public_init_seed": args.public_init_seed,
              "privacy_key": protocol.privacy_key(dataset="GLUE/SST-2", epsilon=args.epsilon,
                                                  delta=args.delta, mechanism=args.mechanism,
                                                  phases=[phase], model=args.model, length=args.length),
              "seconds": time.monotonic() - start, **measurements,
              "versions": {name: importlib.metadata.version(name) for name in
                           ("torch", "transformers", "datasets", "numpy", "scipy", "mpmath")},
              "privacy_scope": "One ideal continuous training run. Validation-based tuning is not included."}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError("Result path exists")
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    # Calibration metadata has no private PRNG seed or state.
    if not args.anchor_file:
        envelope = {"model": args.model, "length": args.length, "n": n,
                    "calibration": anchor}
        path.with_suffix(".calibration.json").write_text(json.dumps(envelope, indent=2, allow_nan=False) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--n", type=int, default=67349)
    launch = commands.add_parser("run")
    launch.add_argument("--model", choices=MODELS, default=MODELS[0])
    launch.add_argument("--mechanism", choices=("plrvo", "gaussian"), required=True)
    launch.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    launch.add_argument("--epsilon", default="0.05")
    launch.add_argument("--delta", default="0.00001")
    launch.add_argument("--batch", type=int, default=256)
    launch.add_argument("--clip", type=float, default=.1)
    launch.add_argument("--steps", type=int)
    launch.add_argument("--lr", type=float, default=.001)
    launch.add_argument("--length", type=int, default=128)
    launch.add_argument("--microbatch", type=int, default=1)
    launch.add_argument("--device", default="cuda")
    launch.add_argument("--public-init-seed", type=int, default=1234)
    launch.add_argument("--anchor-file")
    launch.add_argument("--run-id", required=True)
    launch.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(candidates(args.n), indent=2))
    else:
        print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
