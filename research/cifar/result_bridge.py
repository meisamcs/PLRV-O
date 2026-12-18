"""Convert completed recovered CIFAR result JSON to the dashboard's public schema.

This checks structural and numerical consistency. It cannot independently prove
that training executed or that referenced model artifacts are present.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path

from ..engine import finite_accounting, protocol
from ..mnist import calibration as mnist_calibration

SCHEMA = "plrvo-cifar-mnist-method-result-v1"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
OPTIMIZER = {"name": "SGD", "momentum": 0.9, "dampening": 0.0,
             "weight_decay": 0.0, "nesterov": False,
             "momentum_across_phases": "preserved"}


def _verify_imported_calibration(calibration, phases):
    """Independently replay the interval certificate without bundled cluster files.

    This checks the stated runtime schedule and accountant. The original
    calibration-source checksum cannot be checked without the private archive.
    """
    if not isinstance(calibration, dict) or calibration.get("schema") != mnist_calibration.SCHEMA:
        raise ValueError("Unknown CIFAR calibration schema")
    body = copy.deepcopy(calibration)
    digest = body.pop("calibration_digest", None)
    if digest != protocol.digest(body):
        raise ValueError("Calibration content digest mismatch")
    accountant_sha = hashlib.sha256(Path(finite_accounting.__file__).read_bytes()).hexdigest()
    if (accountant_sha != mnist_calibration.ACCOUNTANT_SHA256
            or calibration.get("accountant_sha256") != accountant_sha):
        raise ValueError("Finite accountant source identity changed")
    if (calibration.get("status") != "calibrated" or calibration.get("N") != 45000
            or not isinstance(calibration.get("phases"), list)
            or len(calibration["phases"]) != 3):
        raise ValueError("Invalid completed calibration")
    for supplied, expected in zip(phases, calibration["phases"]):
        runtime = dict(supplied)
        runtime.pop("lr", None)
        if runtime != expected:
            raise ValueError("Runtime phases differ from calibration")
    spec = calibration.get("spec")
    order = calibration.get("order")
    if (not isinstance(spec, dict) or spec.get("N") != 45000
            or spec.get("epsilon") != calibration.get("epsilon")
            or spec.get("delta") != calibration.get("delta")
            or spec.get("phases") != [{"B": p["B"], "T": p["T"],
                                       "C": p["C_decimal"]} for p in calibration["phases"]]
            or not isinstance(order, int) or order not in spec.get("orders", [])):
        raise ValueError("Calibration specification differs from phases")
    certificate = finite_accounting.verify_arm(spec, "plrvo_sgn", order,
                                                calibration["phases"])
    if not certificate["verified"] or calibration.get("certificate") != certificate:
        raise ValueError("Outward interval certificate failed replay")
    return certificate["epsilon_upper_float_rounded_up"]


def _finite(value, name):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(name + " must be finite")
    return result


def normalize(raw):
    """Produce a public summary from one completed CIFAR method result."""
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        raise ValueError("Expected a recovered CIFAR MNIST-method result")
    row = raw.get("run")
    if not isinstance(row, dict) or not HEX64.fullmatch(str(raw.get("row_sha256", ""))):
        raise ValueError("Missing run row or row digest")
    if protocol.digest(row) != raw["row_sha256"]:
        raise ValueError("Run row digest mismatch")
    if not HEX64.fullmatch(str(raw.get("protocol_id", ""))):
        raise ValueError("Missing protocol identity")
    if not HEX64.fullmatch(str(raw.get("data_manifest_sha256", ""))):
        raise ValueError("Missing data-manifest digest")
    if row.get("stage") not in ("validation", "final"):
        raise ValueError("Expected a validation or final stage")
    split = "validation" if row["stage"] == "validation" else "test"
    expected_eval = "selection" if split == "validation" else "evaluation"
    if raw.get("evaluation_split") != expected_eval:
        raise ValueError("Evaluation split differs from stage")
    phases = row.get("phases")
    if not isinstance(phases, list) or len(phases) != 3 or raw.get("phases") != phases:
        raise ValueError("Expected the completed three-phase schedule")
    if any(p.get("N") != 45000 or p.get("m") != 3 or p.get("k") != 8
           or p.get("B", 0) < 1 or p.get("T", 0) < 1 or p.get("C", 0) <= 0
           or p.get("theta", 0) <= 0 for p in phases):
        raise ValueError("Invalid CIFAR phase geometry")
    if raw.get("optimizer_steps") != sum(p["T"] for p in phases):
        raise ValueError("Completed step count differs from schedule")
    if raw.get("evaluation_records") != (5000 if split == "validation" else 10000):
        raise ValueError("Unexpected evaluation cohort size")
    if raw.get("training_records") != 45000 or raw.get("optimizer") != OPTIMIZER:
        raise ValueError("Unexpected training cohort or optimizer")
    calibration = row.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("N") != 45000:
        raise ValueError("Missing CIFAR calibration")
    certified_upper = _verify_imported_calibration(calibration, phases)
    target = _finite(row.get("epsilon"), "Target epsilon")
    upper = _finite(raw.get("epsilon_upper"), "Accounted epsilon")
    accuracy = _finite(raw.get("accuracy_percent"), "Accuracy")
    if (not (0 < upper <= target and 0 <= accuracy <= 100)
            or not math.isclose(upper, certified_upper, rel_tol=1e-12, abs_tol=1e-12)):
        raise ValueError("Invalid privacy bound or accuracy")
    if str(row["epsilon"]) != calibration["epsilon"] or float(raw.get("delta")) != float(calibration["delta"]):
        raise ValueError("Result budget differs from calibration")
    if not isinstance(row.get("seed"), int) or not isinstance(row.get("run_id"), str):
        raise ValueError("Missing public replicate identity")
    if raw.get("replicate_seed") != row["seed"]:
        raise ValueError("Replicate seed mismatch")
    out = {"status": "completed", "dataset": "CIFAR-10", "split": split,
           "run_id": row["run_id"], "mechanism": "plrvo", "optimizer": "sgd",
           "epsilon": row["epsilon"], "delta": raw.get("delta"),
           "accounted_epsilon_upper": upper, "accuracy_percent": accuracy,
           "steps": raw["optimizer_steps"], "evaluation_count": raw["evaluation_records"],
           "lr": phases[0]["lr"], "public_init_seed": row["seed"],
           "config_sha256": raw["row_sha256"],
           "privacy_key": protocol.privacy_key(dataset="CIFAR-10", epsilon=row["epsilon"],
                                                delta=raw.get("delta"), mechanism="plrvo",
                                                phases=phases, model="ViT-Tiny/16"),
           "source_protocol_id": raw["protocol_id"],
           "data_manifest_sha256": raw["data_manifest_sha256"],
           "import_scope": "Run schema and interval bound checked; original calibration source, execution and artifacts not independently verified."}
    protocol.validate_public_result(out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = normalize(json.loads(args.result.read_text()))
    if args.out.exists():
        raise FileExistsError("Output path exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Schema-checked CIFAR result:", out["run_id"])


if __name__ == "__main__":
    main()
