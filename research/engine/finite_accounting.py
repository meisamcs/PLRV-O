#!/usr/bin/env python3
"""Record-level calibration for the finite-median PLRV-O transfer pilot.

The public API is calibrate_plan(spec).  A spec supplies name, N, epsilon,
delta, and phases=[{B, T, C}, ...].  B is the expected Poisson batch size;
T counts logical noisy optimizer steps.  This module does not access data.

It bounds the complete record-displacement vector before one shared
Poisson-inclusion mixture.  Symmetric-location reflection controls the
reverse neighboring direction.  It uses neither coordinatewise sampling
nor an L1 sensitivity substitution.  Gaussian uses its exact base moments;
Lap2 uses a conservative L2 score envelope; median3 k8 uses score/Fisher
envelopes.  A common integer Renyi order is used across all phases.

Calibration is floating point; the selected parameters are then replayed
with outward interval arithmetic.  This verifies the ideal continuous
accountant expression, conditional on mpmath interval arithmetic and the
stated mechanism assumptions.  It is not a sampler/trainer execution audit
or privacy accounting for a private model-selection campaign.
"""
import argparse
import copy
import hashlib
import json
import math
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path

import mpmath
import numpy as np
from scipy.special import gammaln, logsumexp


DEFAULT_ORDERS = tuple(range(2, 129)) + (160, 192, 256, 384, 512, 768, 1024)
L8 = 13.424267800006
I8 = 145.693681247644
L8_DECIMAL = "13.424267800006"
I8_DECIMAL = "145.693681247644"
SHAPE_VARIANCE = 109.0 / 8855.0
ARMS = ("plrvo_sgn", "lap2_sgn", "gaussian_std")
ASSUMPTIONS = [
    "Add/remove adjacency for one record; public fixed normalizer N.",
    "Every record is independently included once per logical step with q=B/N.",
    "Global L2 clipping across all trainable parameters bounds one record by C.",
    "Independent symmetric additive noise coordinates, fresh across logical steps.",
    "One noise addition and one optimizer step per logical batch, including empty samples.",
    "State at each step is public or postprocessing of earlier privatized states.",
    "Public or separately accounted initialization, preprocessing, and selection.",
    "Displayed epsilon is per training run, not the whole private tuning campaign.",
]


def _positive(value, name):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(name + " must be finite and positive")
    return number


def _validated(spec):
    result = copy.deepcopy(spec)
    for name in ("N",):
        value = result[name]
        if isinstance(value, bool) or int(value) != value or int(value) <= 0:
            raise ValueError(name + " must be a positive integer")
        result[name] = int(value)
    result["epsilon"] = str(result["epsilon"])
    result["delta"] = str(result["delta"])
    _positive(result["epsilon"], "epsilon")
    if not 0 < _positive(result["delta"], "delta") < 1:
        raise ValueError("delta must be in (0,1)")
    if not result.get("phases"):
        raise ValueError("phases cannot be empty")
    for phase in result["phases"]:
        for name in ("B", "T"):
            value = phase[name]
            if isinstance(value, bool) or int(value) != value or int(value) <= 0:
                raise ValueError(name + " must be a positive integer")
            phase[name] = int(value)
        if phase["B"] > result["N"]:
            raise ValueError("expected batch B must not exceed N")
        _positive(phase["C"], "C")
        phase["C"] = str(phase["C"])
    orders = result.get("orders", DEFAULT_ORDERS)
    if any(isinstance(a, bool) or int(a) != a or a < 2 for a in orders):
        raise ValueError("orders must be integers >=2")
    result["orders"] = sorted(set(int(a) for a in orders))
    return result


def conversion(order, delta):
    return math.log1p(-1.0 / order) - math.log(order * delta) / (order - 1)


def _log_sinhc(x):
    x = np.asarray(x, dtype=np.float64)
    result = np.zeros_like(x)
    small = x < 1e-4
    middle = (x >= 1e-4) & (x < 20)
    large = x >= 20
    # This is also a conservative real-arithmetic small-argument bound.
    result[small] = x[small] ** 2 / 6
    result[middle] = np.log(np.sinh(x[middle]) / x[middle])
    z = x[large]
    result[large] = z + np.log1p(-np.exp(-2 * z)) - np.log(2 * z)
    return result


def base_log_moments(a, orders, arm):
    """Full-vector base log moments; a is sensitivity times score scale."""
    j = np.asarray(orders, dtype=np.float64)
    quadratic = j * (j - 1) * a * a / 2
    if arm in ("gaussian_std", "lap2_sgn"):
        return quadratic
    if arm != "plrvo_sgn":
        raise ValueError("Unknown arm: " + arm)
    factor = math.log(I8 / (L8 * L8)) + 2 * _log_sinhc((j - 0.5) * a / 2)
    return quadratic * np.exp(np.minimum(factor, 0.0))


@lru_cache(maxsize=4096)
def _weights(B, N, order):
    j = np.arange(2, order + 1, dtype=np.float64)
    q = B / N
    if B == N:
        return j, None
    log_weights = (gammaln(order + 1) - gammaln(j + 1)
                   - gammaln(order - j + 1) + j * math.log(q)
                   + (order - j) * math.log1p(-q))
    return j, log_weights


def phase_rdp_float(B, N, T, order, a, arm):
    if a == 0:
        return 0.0
    j, weights = _weights(B, N, order)
    h = base_log_moments(a, j, arm)
    if weights is None:
        return float(T * h[-1] / (order - 1))
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        log_excess = h + np.log(-np.expm1(-h))
        value = np.logaddexp(0, logsumexp(weights + log_excess))
    return float(T * value / (order - 1))


def epsilon_float(spec, order, a, arm):
    return max(0.0, math.fsum(phase_rdp_float(
        p["B"], spec["N"], p["T"], order, a, arm)
        for p in spec["phases"]) + conversion(order, float(spec["delta"])))


def _calibrated_a(spec, arm):
    # Reserve relative slack before outward verification.  All phases use
    # one dimensionless sensitivity/noise ratio, so increasing a lowers all
    # their raw noise scales.  This is a specified family, not global search.
    target = float(spec["epsilon"]) * (1 - 1e-5)
    feasible = []
    for order in spec["orders"]:
        if conversion(order, float(spec["delta"])) >= target:
            continue
        left, right = 0.0, 1.0
        while epsilon_float(spec, order, right, arm) < target:
            right *= 2
            if right > 1e6:
                raise ArithmeticError("Could not bracket calibration")
        for _ in range(64):
            midpoint = (left + right) / 2
            if epsilon_float(spec, order, midpoint, arm) <= target:
                left = midpoint
            else:
                right = midpoint
        feasible.append((left, order))
    if not feasible:
        raise ValueError("No feasible integer order; extend the order grid")
    return max(feasible, key=lambda pair: (pair[0], -pair[1]))


def _endpoint_decimal(interval_endpoint):
    sign, mantissa, exponent, _ = interval_endpoint._mpi_[0]
    if mantissa == 0:
        return "0"
    with localcontext() as context:
        context.prec = len(str(mantissa)) + abs(exponent) + 100
        number = Decimal(mantissa) * Decimal(2) ** exponent
        return format(-number if sign else number, "f")


def _interval_number(value, mode):
    iv = mpmath.iv
    if mode == "printed_decimal":
        return iv.mpf(str(value))
    numerator, denominator = float(value).as_integer_ratio()
    return iv.mpf(numerator) / denominator


@lru_cache(maxsize=1)
def verify_score_constants():
    """Outward monotone sums prove the fixed k=8,m=3 L/I enclosures.

    With u=(1+|x|)^(-8), beta(u)=9+8(1-u)/(1-u/2) decreases.
    u^(1/8) increases.  For I, integrate u^(5/4) exactly and bound
    the remaining decreasing positive factors at each left endpoint.
    """
    iv = mpmath.iv
    iv.dps = 90
    count = 16384
    max_score = iv.mpf(0)
    fisher_sum = iv.mpf(0)
    power = iv.mpf(9) / 4
    for n in range(count):
        lower, upper = iv.mpf(n) / count, iv.mpf(n + 1) / count
        beta = 9 + 8 * (1 - lower) / (1 - lower / 2)
        candidate = upper ** (iv.mpf(1) / 8) * beta
        if candidate.b > max_score:
            max_score = candidate.b
        area = (upper ** power - lower ** power) / power
        fisher_sum += 3 * (1 - lower / 2) * beta ** 2 * area
    if not (max_score < iv.mpf(L8_DECIMAL).a
            and fisher_sum.b < iv.mpf(I8_DECIMAL).a):
        raise ArithmeticError("Declared score constants did not enclose sums")
    return {
        "L8_upper_decimal": L8_DECIMAL,
        "I8_upper_decimal": I8_DECIMAL,
        "monotone_sum_intervals": count,
        "interval_precision_digits": iv.dps,
        "verified": True,
        "computed_L_upper_decimal": _endpoint_decimal(max_score),
        "computed_I_upper_decimal": _endpoint_decimal(fisher_sum.b),
    }


def _phase_parameters(spec, a, arm):
    rows = []
    for phase in spec["phases"]:
        B, C = phase["B"], float(phase["C"])
        row = dict(B=B, N=spec["N"], q=B / spec["N"], T=phase["T"],
                   C=C, C_decimal=phase["C"], noise_added_to="clipped_gradient_sum")
        if arm == "plrvo_sgn":
            theta = a / (C * L8)
            sd = math.sqrt(SHAPE_VARIANCE) / theta
            row.update(m=3, k=8, theta=theta, theta_decimal=repr(theta),
                       sG=1 / (12 * B * theta), update="normalized_sign")
        elif arm == "lap2_sgn":
            scale = C / a
            sd = math.sqrt(2) * scale
            row.update(laplace_scale=scale, laplace_scale_decimal=repr(scale),
                       sG=scale / B, update="normalized_sign")
        else:
            sigma = 1 / a
            sd = C * sigma
            row.update(noise_multiplier=sigma, noise_multiplier_decimal=repr(sigma),
                       sG=None, update="averaged_noisy_gradient")
        row.update(raw_sum_noise_sd=sd, average_noise_sd=sd / B)
        rows.append(row)
    return rows


def verify_arm(spec, arm, order, phases):
    """Replay chosen runtime parameters, both decimal and binary64 parses."""
    iv = mpmath.iv
    iv.dps = 90
    if arm == "plrvo_sgn":
        verify_score_constants()
    outcomes = []
    for mode in ("printed_decimal", "binary64_parse"):
        composed = iv.mpf(0)
        phase_bounds = []
        for p in phases:
            C = _interval_number(p["C_decimal"], mode)
            q = iv.mpf(p["B"]) / spec["N"]
            if arm == "plrvo_sgn":
                theta = _interval_number(p["theta_decimal"], mode)
                sensitivity_score = C * theta * iv.mpf(L8_DECIMAL)
                fisher_squared = C ** 2 * theta ** 2 * iv.mpf(I8_DECIMAL)
            elif arm == "lap2_sgn":
                sensitivity_score = C / _interval_number(p["laplace_scale_decimal"], mode)
            else:
                sensitivity_score = 1 / _interval_number(p["noise_multiplier_decimal"], mode)
            total_power = iv.mpf(1)
            final_h = None
            for j in range(2, order + 1):
                coefficient = iv.mpf(j * (j - 1)) / 2
                quadratic = coefficient * sensitivity_score ** 2
                upper_h = quadratic.b
                if arm == "plrvo_sgn":
                    x = (iv.mpf(j) - iv.mpf(1) / 2) * sensitivity_score / 2
                    sinhc = (iv.exp(x) - iv.exp(-x)) / (2 * x)
                    fisher = coefficient * fisher_squared * sinhc ** 2
                    if fisher.b < upper_h:
                        upper_h = fisher.b
                final_h = upper_h
                if p["B"] != spec["N"]:
                    total_power += (math.comb(order, j) * q ** j
                                    * (1 - q) ** (order - j) * iv.expm1(upper_h))
            log_power = final_h if p["B"] == spec["N"] else iv.log(total_power)
            cost = p["T"] * log_power / (order - 1)
            composed += cost
            phase_bounds.append(_endpoint_decimal(cost.b))
        delta = iv.mpf(spec["delta"])
        term = iv.log(1 - iv.mpf(1) / order) - iv.log(order * delta) / (order - 1)
        upper = (composed + term).b
        if upper < 0:
            upper = iv.mpf(0)
        target = iv.mpf(spec["epsilon"])
        outcomes.append({
            "input_interpretation": mode,
            "phase_rdp_upper_decimals": phase_bounds,
            "epsilon_upper_decimal": _endpoint_decimal(upper),
            "strictly_below_target": bool(upper < target.a),
        })
    worst = max(Decimal(x["epsilon_upper_decimal"]) for x in outcomes)
    return {
        "verified": all(x["strictly_below_target"] for x in outcomes),
        "selected_order": order,
        "epsilon_upper_decimal": str(worst),
        "epsilon_upper_float_rounded_up": math.nextafter(float(worst), math.inf),
        "delta_exact_decimal": spec["delta"],
        "target_epsilon_exact_decimal": spec["epsilon"],
        "replays": outcomes,
        "interval_precision_digits": iv.dps,
        "trusted_arithmetic_dependency": "mpmath.iv directed interval arithmetic",
        "mpmath_version": mpmath.__version__,
        "scope": "Ideal continuous mechanism and specified per-run accountant; not an execution or private-selection certificate.",
    }


def calibrate_plan(spec):
    spec = _validated(spec)
    score = verify_score_constants()
    output = {
        "schema": "plrvo-transfer-calibration-v1", "name": spec.get("name", "unnamed"),
        "input": spec, "assumptions": ASSUMPTIONS, "score_constants": score,
        "strategy": "Common sensitivity/noise ratio across phases; select least noise among specified integer orders; outward replay selected parameters.",
        "arms": {},
    }
    for arm in ARMS:
        a, order = _calibrated_a(spec, arm)
        for _ in range(8):
            phases = _phase_parameters(spec, a, arm)
            certificate = verify_arm(spec, arm, order, phases)
            if certificate["verified"]:
                break
            a *= 1 - 1e-5
        else:
            raise ArithmeticError("Interval verification failed for " + arm)
        output["arms"][arm] = {
            "order": order, "sensitivity_noise_ratio_a": a,
            "float_epsilon_bound": epsilon_float(spec, order, a, arm),
            "phases": phases, "privacy_certificate": certificate,
        }
    output["accounting_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    spec = json.loads(args.config.read_text())
    if spec.get("schema") == "plrvo-transfer-calibration-v1":
        spec = spec["input"]
    result = calibrate_plan(spec)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, arm in result["arms"].items():
        certificate = arm["privacy_certificate"]
        print(name, "order", arm["order"], "epsilon upper",
              certificate["epsilon_upper_float_rounded_up"], "VERIFIED", flush=True)
    print("SAVED", args.output)


if __name__ == "__main__":
    main()
