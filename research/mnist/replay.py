"""MNIST replay commands. Fresh accuracy exists only after `run` completes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

from research.engine import finite_accounting as accountant
from research.engine.protocol import digest, privacy_key
from research.mnist import calibration, sgn
from research.mnist.private_step import private_train

HERE = Path(__file__).resolve().parent


def source():
    return json.loads((HERE / "source_template.json").read_text())["source_config"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(epsilon, out, multiplier=1.0):
    anchor = calibration.calibrate_anchor(55000, source())
    cal = anchor if math.isclose(float(epsilon), .05) else calibration.transfer(anchor, epsilon)
    if cal["status"] == "skipped":
        raise ValueError("Target exceeds the fixed-noise proportional batch path endpoint")
    phases = []
    for p, base in zip(cal["phases"], anchor["phases"]):
        phase = dict(p)
        phase["lr"] = base["base_lr"] * phase["B"] / base["B"] * multiplier
        phases.append(phase)
    spec = {"name": "mnist-gaussian-matched-schedule", "N": 55000,
            "epsilon": str(epsilon), "delta": anchor["delta"],
            "phases": [{"B": p["B"], "T": p["T"], "C": repr(p["C"])} for p in phases]}
    gaussian = accountant.calibrate_plan(spec)["arms"]["gaussian_std"]
    if not gaussian["privacy_certificate"]["verified"]:
        raise ArithmeticError("Gaussian privacy replay failed")
    gp = [dict(p, lr=phases[i]["lr"]) for i, p in enumerate(gaussian["phases"])]
    result = {"schema": "plrvo-mnist-teaching-replay-v1", "N": 55000,
              "epsilon": str(epsilon), "delta": anchor["delta"],
              "lr_multiplier": multiplier,
              "split_policy": "public fixed 55k/5k train/validation split; official 10k test for held-out evaluation",
              "plrvo_phases": phases, "gaussian_phases": gp,
              "plrvo_certificate": cal["certificate"],
              "gaussian_certificate": gaussian["privacy_certificate"],
              "source_hashes": {name: sha(HERE / name) for name in
                                ("sgn.py", "lap2.py", "curve.py", "archived_training_function.py",
                                 "source_template.json", "calibration.py")},
              "accountant_sha256": sha(HERE.parent / "engine/finite_accounting.py"),
              "note": "No accuracy is included. Validation LR selection and final test fits are separate runs."}
    result["config_sha256"] = digest(result)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def run(plan_path, data_path, *, mechanism, split, device, microbatch, public_init_seed, out):
    plan = json.loads(Path(plan_path).read_text())
    expected = dict(plan)
    claimed = expected.pop("config_sha256", None)
    if claimed != digest(expected) or plan.get("schema") != "plrvo-mnist-teaching-replay-v1":
        raise ValueError("Plan identity changed")
    for name, source_hash in plan["source_hashes"].items():
        if sha(HERE / name) != source_hash:
            raise ValueError("Recovered source changed after plan preparation: " + name)
    if sha(HERE.parent / "engine/finite_accounting.py") != plan["accountant_sha256"]:
        raise ValueError("Accountant changed after plan preparation")
    phases = plan["plrvo_phases" if mechanism == "plrvo" else "gaussian_phases"]
    cert = plan["plrvo_certificate" if mechanism == "plrvo" else "gaussian_certificate"]
    if not cert["verified"] or cert["epsilon_upper_float_rounded_up"] > float(plan["epsilon"]):
        raise ValueError("Plan has no valid per-run certificate")
    train, labels, evaluation, target, hashes = sgn.dataset(Path(data_path),
                                                            "final" if split == "test" else "screen")
    import torch
    torch.manual_seed(public_init_seed)
    start = time.monotonic()
    metrics = private_train(sgn.model(), train, labels, evaluation, target, phases,
                            mechanism=mechanism, optimizer="sgd", microbatch=microbatch,
                            device=device)
    result = {"status": "completed", "dataset": "MNIST", "split": split,
              "run_id": f"mnist-{mechanism}-{split}-{plan['config_sha256'][:10]}-{public_init_seed}",
              "mechanism": mechanism, "optimizer": "sgd", "epsilon": plan["epsilon"],
              "delta": plan["delta"], "config_sha256": plan["config_sha256"],
              "privacy_key": privacy_key(dataset="MNIST", epsilon=plan["epsilon"],
                                         delta=plan["delta"], mechanism=mechanism, phases=phases),
              "lr": phases[0]["lr"], "lr_multiplier": plan["lr_multiplier"],
              "public_init_seed": public_init_seed,
              "data_sha256": hashes, "accounted_epsilon_upper": cert["epsilon_upper_float_rounded_up"],
              "seconds": time.monotonic() - start, **metrics,
              "privacy_scope": "one ideal continuous training run; tuning campaign excluded"}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError("Result path already exists; choose a new run ID/path")
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def smoke():
    import torch
    torch.manual_seed(1)
    x = torch.rand(8, 1, 28, 28)
    y = torch.arange(8) % 10
    p = {"B": 3, "C": 1.0, "T": 2, "theta": .02, "k": 8, "lr": .001}
    torch.manual_seed(2)
    result = private_train(sgn.model(), x, y, x, y, [p], microbatch=2)
    assert result["steps"] == 2 and 0 <= result["accuracy_percent"] <= 100
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("verify")
    sub.add_parser("smoke")
    check = sub.add_parser("data-check"); check.add_argument("--data", required=True)
    prep = sub.add_parser("prepare"); prep.add_argument("--eps", required=True)
    prep.add_argument("--out", required=True); prep.add_argument("--lr-multiplier", type=float, default=1.0)
    launch = sub.add_parser("run"); launch.add_argument("--plan", required=True)
    launch.add_argument("--data", required=True); launch.add_argument("--out", required=True)
    launch.add_argument("--mechanism", choices=("plrvo", "gaussian"), required=True)
    launch.add_argument("--split", choices=("validation", "test"), default="validation")
    launch.add_argument("--device", default="cuda"); launch.add_argument("--microbatch", type=int, default=16)
    launch.add_argument("--public-init-seed", type=int, default=1234)
    a = ap.parse_args()
    if a.action == "verify":
        result = calibration.calibrate_anchor(55000, source())
        assert result["certificate"]["verified"]
        assert sha(HERE / "archived_training_function.py") == "e556e089f817aeaf5e9663573dfd7ce034ec9ac1a6f7f89b51637dc448eae1bb"
        print("Source hash and MNIST anchor certificate verified:", result["certificate"]["epsilon_upper_float_rounded_up"])
    elif a.action == "smoke":
        print(json.dumps(smoke()))
    elif a.action == "data-check":
        print(json.dumps(sgn.dataset(Path(a.data), "final")[-1], indent=2))
    elif a.action == "prepare":
        print("Prepared plan:", prepare(a.eps, a.out, a.lr_multiplier)["config_sha256"])
    else:
        print(json.dumps(run(a.plan, a.data, mechanism=a.mechanism, split=a.split,
                             device=a.device, microbatch=a.microbatch,
                             public_init_seed=a.public_init_seed, out=a.out), indent=2))


if __name__ == "__main__":
    main()
