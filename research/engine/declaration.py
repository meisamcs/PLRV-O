"""One dashboard entry point for task-specific PLRV-O privacy declarations.

The same preserved finite accountant certifies all tasks. MNIST keeps its
archived three-phase calibration policy; CIFAR-10 and SST-2 use a one-phase
warm-up policy. A declaration is a numerical plan, never a training result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import protocol
from ..mnist import calibration as mnist

ROOT = Path(__file__).resolve().parent.parent
ACCOUNTANT = ROOT / "engine/finite_accounting.py"
PRESETS = json.loads((ROOT / "engine/task_presets.json").read_text())["tasks"]


def catalog():
    return {"tasks": PRESETS, "default_epsilon": "0.05", "default_delta": "0.00001",
            "accountant_sha256": hashlib.sha256(ACCOUNTANT.read_bytes()).hexdigest(),
            "scope": "One ideal continuous record-level training run per certificate."}


def declare(task, epsilon="0.05", delta="0.00001", *, n=None, batch=None,
            clip=None, steps=None):
    """Calibrate a declared task and budget; return its plan and mechanism arms."""
    if task not in PRESETS:
        raise ValueError("Unknown task")
    preset = PRESETS[task]
    n = int(n if n is not None else preset["n"])
    if task in ("mnist", "cifar10"):
        if any(value is not None for value in (batch, clip, steps)):
            raise ValueError("The archived three-phase anchor geometry is fixed")
        source = json.loads((ROOT / "mnist/source_template.json").read_text())["source_config"]
        cal = mnist.calibrate_anchor(n, source, str(epsilon), str(delta))
        phases, cert, order = cal["phases"], cal["certificate"], cal["order"]
        arms = [{"name": "PLRV-O · three-phase policy", "mechanism": "plrvo_sgn",
                 "order": order, "epsilon_upper": cert["epsilon_upper_float_rounded_up"],
                 "raw_sum_noise_sd": phases[0]["raw_sum_noise_sd"]}]
    else:
        b = int(batch if batch is not None else preset["batch"])
        t = int(steps if steps is not None else preset["steps"])
        c = str(clip if clip is not None else preset["clip"])
        cal = protocol.warmup(n=n, batch=b, clip=c, steps=t, epsilon=str(epsilon),
                              delta=str(delta), name=f"{task}-declared-budget")
        selected = cal["arms"]["plrvo_sgn"]
        phases, cert, order = (selected["phases"], selected["privacy_certificate"],
                               selected["order"])
        arms = [{"name": {"plrvo_sgn": "PLRV-O · normalized sign",
                          "lap2_sgn": "Lap2 · normalized sign",
                          "gaussian_std": "Gaussian · standard"}[key],
                 "mechanism": key, "order": value["order"],
                 "epsilon_upper": value["privacy_certificate"]["epsilon_upper_float_rounded_up"],
                 "raw_sum_noise_sd": value["phases"][0]["raw_sum_noise_sd"]}
                for key, value in cal["arms"].items()]
    if not cert["verified"]:
        raise ArithmeticError("The selected numerical privacy replay did not verify")
    return {"task": task, "preset": preset, "calibration": cal, "phases": phases,
            "certificate": cert, "order": order, "arms": arms,
            "accountant_sha256": hashlib.sha256(ACCOUNTANT.read_bytes()).hexdigest(),
            "evidence": "calibration_only_no_training_run"}
