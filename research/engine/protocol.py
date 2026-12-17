"""Data-free experiment plans. Certificates apply to one ideal training run."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from . import finite_accounting as accountant

ORDERS = tuple(range(2, 129)) + (160, 192, 256, 384, 512)
MULTIPLIERS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def warmup(*, n, batch, clip, steps, epsilon="0.05", delta="0.00001", name="sst2-anchor"):
    """Calibrate PLRV-O and Gaussian using the same adjacency and schedule."""
    spec = {"name": name, "N": n, "epsilon": str(epsilon), "delta": str(delta),
            "orders": ORDERS, "phases": [{"B": batch, "C": str(clip), "T": steps}]}
    result = accountant.calibrate_plan(spec)
    if not all(x["privacy_certificate"]["verified"] for x in result["arms"].values()):
        raise ArithmeticError("A numerical privacy replay did not verify")
    return result


def transfer(anchor, epsilon):
    """Maximize expected batch on a one-phase path, freezing C, T, k, m, theta."""
    arm = anchor["arms"]["plrvo_sgn"]
    source = arm["phases"]
    if len(source) != 1 or not arm["privacy_certificate"]["verified"]:
        raise ValueError("Expected a verified one-phase PLRV-O anchor")
    source = source[0]
    spec0 = anchor["input"]
    n, t, c = spec0["N"], source["T"], source["C"]
    delta = spec0["delta"]
    target = float(epsilon)
    if not math.isfinite(target) or target <= float(spec0["epsilon"]):
        raise ValueError("Transfer epsilon must exceed anchor epsilon")
    if n <= source["B"] + 1:
        raise ValueError("No larger expected batch remains")
    a = c * source["theta"] * accountant.L8

    def best(batch):
        return min((max(0.0, accountant.phase_rdp_float(batch, n, t, order, a, "plrvo_sgn")
                         + accountant.conversion(order, float(delta))), order) for order in ORDERS)

    margin = target * (1 - 5e-6)
    cap, _ = best(n - 1)
    if cap < margin:
        return {"status": "path-endpoint", "target_epsilon": str(epsilon),
                "endpoint_batch": n - 1, "endpoint_float_bound": cap,
                "meaning": "Path endpoint is below the requested budget; no budget-matched point was selected."}
    left, right = source["B"], n - 1
    if best(left)[0] > margin:
        raise ArithmeticError("Anchor exceeds transfer target")
    while left < right:
        mid = (left + right + 1) // 2
        if best(mid)[0] <= margin:
            left = mid
        else:
            right = mid - 1
    for batch in range(left, max(source["B"] - 1, left - 32), -1):
        bound, order = best(batch)
        phase = copy.deepcopy(source)
        phase.update(B=batch, q=batch / n, sG=1 / (12 * batch * source["theta"]),
                     average_noise_sd=source["raw_sum_noise_sd"] / batch)
        spec = {"name": "fixed-noise-transfer", "N": n, "epsilon": str(epsilon),
                "delta": delta, "orders": list(ORDERS),
                "phases": [{"B": batch, "C": source["C_decimal"], "T": t}]}
        cert = accountant.verify_arm(spec, "plrvo_sgn", order, [phase])
        if cert["verified"]:
            return {"status": "calibrated", "target_epsilon": str(epsilon), "order": order,
                    "batch": batch, "phase": phase, "certificate": cert,
                    "float_epsilon_bound": bound, "anchor_digest": digest(anchor),
                    "frozen": ["C", "T", "m", "k", "theta"],
                    "method": "largest integer B on fixed-noise path, then interval replay"}
    raise ArithmeticError("No interval-verified transfer batch in search window")


def learning_rates(anchor_lr, anchor_batch, target_batch, optimizer, multipliers=MULTIPLIERS):
    if optimizer not in ("sgd", "adam"):
        raise ValueError("optimizer must be sgd or adam")
    if min(anchor_lr, anchor_batch, target_batch) <= 0:
        raise ValueError("Learning rate and batches must be positive")
    scale = target_batch / anchor_batch if optimizer == "sgd" else 1.0
    return [{"multiplier": float(m), "lr": float(anchor_lr * scale * m)} for m in multipliers]


def privacy_key(*, dataset, epsilon, delta, mechanism, phases, model=None, length=None):
    """Bind a validation sweep to one dataset, mechanism and privacy schedule."""
    names = ("B", "C", "T", "theta", "m", "k", "noise_multiplier")
    return digest({"dataset": dataset, "epsilon": str(epsilon), "delta": str(delta),
                   "mechanism": mechanism, "model": model, "length": length,
                   "phases": [{name: p[name] for name in names if name in p} for p in phases]})


def select_validation(rows):
    """Choose LR on validation only, requiring two independent runs per candidate."""
    if not rows:
        raise ValueError("No validation results")
    for row in rows:
        validate_public_result(row)
    groups = {}
    identity = {(r["privacy_key"], r["mechanism"], r["optimizer"]) for r in rows}
    if len(identity) != 1:
        raise ValueError("Selection rows must share a privacy schedule, mechanism and optimizer")
    for row in rows:
        if row.get("split") != "validation" or row.get("status") != "completed":
            raise ValueError("Selection requires completed validation rows")
        key = float(row["lr"])
        groups.setdefault(key, []).append(row)
    candidates = []
    for key, group in groups.items():
        if (len(group) < 2 or len({r["run_id"] for r in group}) != len(group)
                or len({r["public_init_seed"] for r in group}) != len(group)):
            raise ValueError("Each candidate needs at least two distinct completed run seeds")
        values = [float(r["accuracy_percent"]) for r in group]
        if any(not 0 <= v <= 100 or not math.isfinite(v) for v in values):
            raise ValueError("Invalid validation accuracy")
        candidates.append({"lr": key,
                           "mean_validation_accuracy": sum(values) / len(values),
                           "run_ids": [r["run_id"] for r in group]})
    winner = max(candidates, key=lambda x: (x["mean_validation_accuracy"], -x["lr"]))
    return {"status": "validation_selected", "privacy_key": rows[0]["privacy_key"],
            "mechanism": rows[0]["mechanism"], "optimizer": rows[0]["optimizer"],
            "selected_lr": winner["lr"], "mean_validation_accuracy": winner["mean_validation_accuracy"],
            "run_ids": winner["run_ids"], "candidate_count": len(candidates),
            "policy": "highest replicated mean validation accuracy; lower LR breaks ties",
            "privacy_scope": "Selection privacy cost is not included in per-run certificates."}


def validate_public_result(row):
    forbidden = {"rng_state", "noise_seed", "sampling_seed", "private_checkpoint", "token"}
    def keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(keys(v) for v in value.values()))
        if isinstance(value, list):
            return set().union(*(keys(v) for v in value))
        return set()
    if forbidden.intersection(keys(row)):
        raise ValueError("Result contains private or credential material")
    if row.get("status") != "completed" or row.get("split") not in ("validation", "test"):
        raise ValueError("Result must be a completed validation or test run")
    value = float(row["accuracy_percent"])
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Invalid accuracy")
    if not row.get("config_sha256") or not row.get("run_id"):
        raise ValueError("Missing run identity")
    if not row.get("privacy_key") or row.get("mechanism") not in ("plrvo", "gaussian"):
        raise ValueError("Missing privacy schedule or mechanism identity")
    if row.get("optimizer") not in ("sgd", "adam"):
        raise ValueError("Missing optimizer identity")
    if not math.isfinite(float(row.get("lr", "nan"))) or float(row["lr"]) <= 0:
        raise ValueError("Invalid LR")
    if "public_init_seed" not in row:
        raise ValueError("Missing public replicate seed")
    if "configuration" in row and digest(row["configuration"]) != row["config_sha256"]:
        raise ValueError("Configuration hash mismatch")
    eps = float(row.get("epsilon", row.get("configuration", {}).get("epsilon", "nan")))
    upper = float(row.get("accounted_epsilon_upper", row.get("configuration", {}).get("accounted_epsilon_upper", "nan")))
    if not math.isfinite(eps) or not math.isfinite(upper) or upper > eps or eps <= 0:
        raise ValueError("Missing or invalid per-run privacy bound")
    if int(row.get("steps", 0)) < 1 or int(row.get("evaluation_count", 0)) < 1:
        raise ValueError("Missing completed step or evaluation count")
    return True
