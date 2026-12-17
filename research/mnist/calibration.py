"""Fixed-noise, fixed-step calibration from the verified MNIST method.

The existing finite_accounting.py is used unchanged and identified by SHA-256.
This module never reads training data or chooses an optimizer/learning rate.
Each phase's base_lr is provenance from the source template, not a tuned LR.
Privacy certificates describe one ideal continuous training run.
"""
import copy
import hashlib
import importlib.util
import json
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path


SCHEMA = "cifar-mnist-fixed-noise-calibration-v1"
ACCOUNTANT_SHA256 = "3b46924c5344313aa4454cf73286cd8b776b80198897c55bf278571dca9115e5"
ACCOUNTANT_PATH = Path(__file__).resolve().parent.parent / "engine" / "finite_accounting.py"
# Literal expansion of the executed MNIST eps_grid_calibration.ORDERS.
TRANSFER_ORDERS = tuple(range(2, 49)) + (
    56, 64, 80, 96, 128, 160, 192, 256, 384, 512, 546, 583, 622, 663,
    708, 756, 806, 861, 918, 980, 1046, 1116, 1191, 1271, 1357, 1448,
    1545, 1649, 1759, 1878, 2004, 2138, 2282, 2435, 2599, 2773,
    2959, 3158, 3370, 3596, 3838, 4096,
)
SEARCH_RELATIVE_MARGIN = 5e-6  # Executed MNIST: epsilon * (1 - 5*SAFETY).
ARM = "plrvo_sgn"
_REPLAY_CACHE = {}
_CAP_CACHE = {}


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _decimal(value, name):
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise ValueError("Invalid " + name) from exc
    _need(result.is_finite() and result > 0, name + " must be finite and positive")
    _need(math.isfinite(float(result)) and float(result) > 0, name + " is outside float range")
    return format(result.normalize(), "f")


def _integer(value, name):
    _need(not isinstance(value, bool) and isinstance(value, int) and value > 0,
          name + " must be a positive integer")
    return value


@lru_cache(maxsize=4)
def _load_accountant(path, digest):
    _need(digest == ACCOUNTANT_SHA256, "Unexpected finite accountant source")
    spec = importlib.util.spec_from_file_location("_cifar_mnist_finite_accounting", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _accountant():
    path = ACCOUNTANT_PATH.resolve()
    _need(path.is_file(), "Missing unchanged engine/finite_accounting.py")
    return _load_accountant(str(path), _file_sha(path))


def _source(config):
    result = copy.deepcopy(config)
    _need(isinstance(result, dict), "source_config must be the executed configuration")
    _integer(result.get("N"), "source N")
    _need(result.get("order") == 256, "The recovered MNIST anchor uses common order 256")
    _decimal(result.get("epsilon"), "source epsilon")
    _need(0 < float(result.get("delta", 0)) < 1, "Invalid source delta")
    phases = result.get("phases")
    _need(isinstance(phases, list) and len(phases) == 3, "Expected three source phases")
    for phase in phases:
        _integer(phase.get("B"), "source B")
        _integer(phase.get("T"), "source T")
        _need(phase["B"] < result["N"], "Source B must be below N")
        _need(phase.get("draws", phase.get("m")) == 3 and phase.get("k") == 8,
              "Expected finite median m=3, k=8")
        for field in ("C", "lr", "theta", "certified_phase_rdp"):
            _decimal(phase.get(field), "source " + field)
        _need(phase.get("refine_update", "sign") == "sign", "Source update must be sign")
        _need(phase.get("noise_family", "plrvo") == "plrvo", "Wrong source noise family")
    _need(result.get("steps") == sum(p["T"] for p in phases), "Source step total differs")
    for field in ("B", "C", "T", "lr", "theta", "certified_phase_rdp"):
        _need(phases[0][field] == phases[2][field], "Source outer phases are asymmetric")
    return result


def _phase(source, index, N, B, theta):
    a = _accountant()
    C, theta = float(source["C"]), float(theta)
    sd = math.sqrt(a.SHAPE_VARIANCE) / theta
    return dict(
        phase=index + 1, N=N, B=B, q=B / N, T=int(source["T"]),
        C=C, C_decimal=repr(C), m=3, k=8, theta=theta,
        theta_decimal=repr(theta), sG=1.0 / (12 * B * theta),
        raw_sum_noise_sd=sd, average_noise_sd=sd / B,
        noise_added_to="clipped_gradient_sum", update="normalized_sign",
        base_lr=float(source["lr"]), anchor_B=int(source["B"]),
    )


def _spec(N, epsilon, delta, phases, orders, name):
    return dict(
        name=name, N=N, epsilon=epsilon, delta=delta, orders=list(orders),
        phases=[dict(B=p["B"], T=p["T"], C=p["C_decimal"]) for p in phases],
    )


def _epsilon(N, delta, phases, order):
    a = _accountant()
    # phase_rdp_float already includes the phase's logical update count T.
    return max(0.0, math.fsum(a.phase_rdp_float(
        p["B"], N, p["T"], order, p["C"] * p["theta"] * a.L8, ARM
    ) for p in phases) + a.conversion(order, float(delta)))


def _finish(value):
    value["accountant_sha256"] = ACCOUNTANT_SHA256
    value["calibration_sha256"] = _file_sha(__file__)
    value["calibration_digest"] = _digest(value)
    return value


def _common(kind, N, epsilon, delta, source):
    return dict(
        schema=SCHEMA, status="calibrated", kind=kind, N=N,
        epsilon=epsilon, delta=delta, arm=ARM,
        source_config=copy.deepcopy(source), source_config_sha256=_digest(source),
        source_phase_rdp_ceilings=[float(p["certified_phase_rdp"]) for p in source["phases"]],
        noise_units={"raw_sum_noise_sd": "clipped_gradient_sum", "average_noise_sd": "sum_divided_by_fixed_expected_B"},
        transfer_orders=list(TRANSFER_ORDERS), search_relative_margin=SEARCH_RELATIVE_MARGIN,
        assumptions=copy.deepcopy(_accountant().ASSUMPTIONS),
    )


def _anchor_budgets(source, epsilon, delta):
    a = _accountant()
    ceilings = [float(p["certified_phase_rdp"]) for p in source["phases"]]
    total = math.fsum(ceilings)
    shares = [v / total for v in ceilings]
    available = float(epsilon) * (1 - SEARCH_RELATIVE_MARGIN) - a.conversion(256, float(delta))
    _need(available > 0, "Order 256 cannot certify this epsilon/delta anchor")
    # Never raise an inherited phase ceiling. Lower targets allocate their
    # available total in the actual certified proportions, not legacy share.
    budget = min(total, available)
    return shares, [budget * s for s in shares]


def calibrate_anchor(N, source_config, epsilon="0.05", delta="0.00001"):
    """Recalibrate theta for the actual task N, retaining source B/C/T and LR metadata."""
    N = _integer(N, "N")
    epsilon, delta = _decimal(epsilon, "epsilon"), _decimal(delta, "delta")
    _need(float(delta) < 1, "delta must be below one")
    source = _source(source_config)
    _need(max(p["B"] for p in source["phases"]) < N, "Anchor batches must be below task N")
    a = _accountant()
    shares, budgets = _anchor_budgets(source, epsilon, delta)
    thetas = []
    for p, budget in zip(source["phases"], budgets):
        left, right = 0.0, max(float(p["C"]) * float(p["theta"]) * a.L8, 1e-6)
        def cost(value):
            return a.phase_rdp_float(p["B"], N, p["T"], 256, value, ARM)
        while cost(right) < budget:
            right *= 2
            _need(right < 1e6, "Could not bracket phase calibration")
        for _ in range(72):
            mid = (left + right) / 2
            if cost(mid) <= budget:
                left = mid
            else:
                right = mid
        thetas.append((left * (1 - 1e-10)) / (float(p["C"]) * a.L8))
    for attempt in range(8):
        phases = [_phase(p, i, N, p["B"], t) for i, (p, t) in enumerate(zip(source["phases"], thetas))]
        spec = _spec(N, epsilon, delta, phases, (256,), "cifar_mnist_method_anchor")
        certificate = a.verify_arm(spec, ARM, 256, phases)
        if certificate["verified"]:
            break
        thetas = [t * (1 - 1e-5) for t in thetas]
    else:
        raise ArithmeticError("Anchor interval verification failed")
    out = _common("anchor", N, epsilon, delta, source)
    out.update(order=256, orders=[256], spec=spec, phases=phases,
               steps=sum(p["T"] for p in phases), certificate=certificate,
               source_phase_rdp_shares=shares, anchor_phase_rdp_budgets=budgets,
               interval_theta_reductions=attempt,
               float_epsilon_bound=_epsilon(N, delta, phases, 256))
    return _finish(out)


def _batch_phases(anchor, j):
    source = anchor["source_config"]
    base = anchor["phases"]
    largest = max(p["B"] for p in base)
    return [_phase(s, i, anchor["N"], p["B"] * j // largest, p["theta"])
            for i, (s, p) in enumerate(zip(source["phases"], base))]


@lru_cache(maxsize=8192)
def _best_cached(N, delta, shape, j):
    a = _accountant()
    largest = max(p[0] for p in shape)
    bounds = []
    for order in TRANSFER_ORDERS:
        costs = [a.phase_rdp_float(B * j // largest, N, T, order, C * theta * a.L8, ARM)
                 for B, T, C, theta in shape]
        bounds.append((max(0.0, math.fsum(costs) + a.conversion(order, float(delta))), order))
    return min(bounds)


def _best(anchor, j):
    shape = tuple((p["B"], p["T"], p["C"], p["theta"]) for p in anchor["phases"])
    return _best_cached(anchor["N"], anchor["delta"], shape, j)


def _cap(anchor):
    key = anchor["calibration_digest"]
    if key not in _CAP_CACHE:
        j = anchor["N"] - 1
        bound, order = _best(anchor, j)
        phases = _batch_phases(anchor, j)
        # This target is only for certifying the cap's upper bound; it is
        # never a requested training target or a run in a manifest.
        display_target = _decimal(max(bound * 1.001, bound + 1e-5), "cap certificate target")
        spec = _spec(anchor["N"], display_target, anchor["delta"], phases,
                     TRANSFER_ORDERS, "proportional_batch_path_cap")
        cert = _accountant().verify_arm(spec, ARM, order, phases)
        if not cert["verified"]:
            raise ArithmeticError("Path cap interval verification failed")
        _CAP_CACHE[key] = dict(batch_index=j, batches=[p["B"] for p in phases],
                               order=order, float_epsilon_bound=bound,
                               epsilon_upper_decimal=cert["epsilon_upper_decimal"],
                               epsilon_upper_float_rounded_up=cert["epsilon_upper_float_rounded_up"],
                               certificate_target=display_target, certificate=cert,
                               scope="Supported accountant order grid on this proportional path, with j=N-1; not a universal privacy ceiling.")
    return copy.deepcopy(_CAP_CACHE[key])


def _largest(anchor, target):
    left, right = max(p["B"] for p in anchor["phases"]), anchor["N"] - 1
    _need(_best(anchor, left)[0] <= target, "Anchor exceeds transfer target")
    while left < right:
        middle = (left + right + 1) // 2
        if _best(anchor, middle)[0] <= target:
            left = middle
        else:
            right = middle - 1
    return left


def transfer(anchor_cal, target_epsilon):
    """Freeze theta/C/T/m/k, increase proportional integer batches, or report a skipped target."""
    replay(anchor_cal)
    _need(anchor_cal["kind"] == "anchor" and anchor_cal["status"] == "calibrated",
          "Transfer requires the original calibrated anchor")
    epsilon = _decimal(target_epsilon, "target epsilon")
    _need(Decimal(epsilon) > Decimal(anchor_cal["epsilon"]), "Transfer target must exceed anchor epsilon")
    anchor = copy.deepcopy(anchor_cal)
    target = float(epsilon) * (1 - SEARCH_RELATIVE_MARGIN)
    cap = _cap(anchor)
    out = _common("transfer", anchor["N"], epsilon, anchor["delta"], anchor["source_config"])
    out.update(anchor_calibration=anchor, anchor_digest=anchor["calibration_digest"],
               path_cap=cap, numerical_search_target=target)
    if cap["float_epsilon_bound"] < target:
        _need(Decimal(cap["epsilon_upper_decimal"]) < Decimal(epsilon), "Unresolved path-cap comparison")
        out.update(status="skipped", reason="target_above_proportional_batch_path_cap")
        return _finish(out)
    numerical_j = _largest(anchor, target)
    j = numerical_j
    for attempt in range(32):
        bound, order = _best(anchor, j)
        phases = _batch_phases(anchor, j)
        spec = _spec(anchor["N"], epsilon, anchor["delta"], phases,
                     TRANSFER_ORDERS, "cifar_mnist_method_transfer")
        cert = _accountant().verify_arm(spec, ARM, order, phases)
        if cert["verified"]:
            break
        j -= 1
        _need(j >= max(p["B"] for p in anchor["phases"]), "No certified transfer batch")
    else:
        raise ArithmeticError("Transfer interval verification failed")
    out.update(order=order, orders=list(TRANSFER_ORDERS), spec=spec, phases=phases,
               steps=sum(p["T"] for p in phases), certificate=cert,
               float_epsilon_bound=bound, batch_index=j, numerical_largest_j=numerical_j,
               interval_batch_reductions=attempt)
    return _finish(out)


def _integrity(cal):
    _need(isinstance(cal, dict) and cal.get("schema") == SCHEMA, "Unknown calibration schema")
    body = copy.deepcopy(cal)
    digest = body.pop("calibration_digest", None)
    _need(digest == _digest(body), "Calibration content digest mismatch")
    _need(cal.get("accountant_sha256") == ACCOUNTANT_SHA256, "Accountant identity changed")
    _accountant()
    _need(cal.get("calibration_sha256") == _file_sha(__file__), "Calibration source changed")
    source = _source(cal.get("source_config"))
    _need(cal.get("source_config_sha256") == _digest(source), "Source template digest mismatch")
    _integer(cal.get("N"), "N")
    _need(cal.get("epsilon") == _decimal(cal.get("epsilon"), "epsilon"), "Noncanonical epsilon")
    _need(cal.get("delta") == _decimal(cal.get("delta"), "delta") and float(cal["delta"]) < 1,
          "Noncanonical delta")
    common = _common(cal.get("kind"), cal["N"], cal["epsilon"], cal["delta"], source)
    for field, expected in common.items():
        if field != "status":
            _need(cal.get(field) == expected, "Calibration metadata mismatch: " + field)
    return source


def replay(cal):
    """Validate all duplicated parameters and source identities; replay outward interval bounds.

    Returns the certified epsilon upper bound. For a skipped target it returns
    the path-cap upper bound; verify_runtime rejects skipped calibrations.
    """
    source = _integrity(cal)
    if cal["calibration_digest"] in _REPLAY_CACHE:
        return _REPLAY_CACHE[cal["calibration_digest"]]
    a = _accountant()
    if cal.get("kind") == "anchor":
        _need(cal.get("status") == "calibrated" and cal.get("order") == 256,
              "Invalid anchor status or order")
        _need(cal.get("orders") == [256], "Anchor order grid changed")
        shares, budgets = _anchor_budgets(source, cal["epsilon"], cal["delta"])
        _need(cal.get("source_phase_rdp_shares") == shares and cal.get("anchor_phase_rdp_budgets") == budgets,
              "Anchor phase-budget allocation changed")
        phases = cal.get("phases", [])
        _need(len(phases) == 3, "Missing anchor phases")
        expected = [_phase(p, i, cal["N"], p["B"], q["theta"])
                    for i, (p, q) in enumerate(zip(source["phases"], phases))]
        _need(phases == expected, "Anchor phase parameters or noise units changed")
        for p, budget in zip(phases, budgets):
            cost = a.phase_rdp_float(p["B"], cal["N"], p["T"], 256,
                                     p["C"] * p["theta"] * a.L8, ARM)
            _need(cost <= budget * (1 + 1e-12), "An inherited phase privacy ceiling was exceeded")
        expected_spec = _spec(cal["N"], cal["epsilon"], cal["delta"], phases, (256,),
                              "cifar_mnist_method_anchor")
    else:
        _need(cal.get("kind") == "transfer", "Unknown calibration kind")
        anchor = cal.get("anchor_calibration")
        replay(anchor)
        _need(anchor["kind"] == "anchor" and cal.get("anchor_digest") == anchor["calibration_digest"],
              "Transfer anchor identity changed")
        _need(source == anchor["source_config"] and cal["N"] == anchor["N"] and cal["delta"] == anchor["delta"],
              "Transfer changed the source or task")
        _need(Decimal(cal["epsilon"]) > Decimal(anchor["epsilon"]), "Invalid transfer target")
        target = float(cal["epsilon"]) * (1 - SEARCH_RELATIVE_MARGIN)
        _need(cal.get("numerical_search_target") == target, "Transfer target margin changed")
        cap = _cap(anchor)
        _need(cal.get("path_cap") == cap, "Path-cap certificate changed")
        if cal.get("status") == "skipped":
            _need(cal.get("reason") == "target_above_proportional_batch_path_cap" and "phases" not in cal,
                  "Invalid skipped target")
            _need(cap["float_epsilon_bound"] < target and Decimal(cap["epsilon_upper_decimal"]) < Decimal(cal["epsilon"]),
                  "Target should not have been skipped")
            upper = cap["epsilon_upper_float_rounded_up"]
            _REPLAY_CACHE[cal["calibration_digest"]] = upper
            return upper
        _need(cal.get("status") == "calibrated" and cap["float_epsilon_bound"] >= target,
              "Target is above the proportional path cap")
        numerical_j = _largest(anchor, target)
        reductions = cal.get("interval_batch_reductions")
        _need(isinstance(reductions, int) and not isinstance(reductions, bool) and 0 <= reductions < 32,
              "Invalid interval batch reduction count")
        _need(cal.get("numerical_largest_j") == numerical_j and cal.get("batch_index") == numerical_j - reductions,
              "Proportional batch search changed")
        phases = _batch_phases(anchor, cal["batch_index"])
        _need(cal.get("phases") == phases, "Transfer changed frozen noise, C, T, or batch ratio")
        bound, order = _best(anchor, cal["batch_index"])
        _need(cal.get("order") == order and cal.get("orders") == list(TRANSFER_ORDERS),
              "Transfer common-order choice changed")
        _need(bound <= target, "Transfer numerical bound exceeds target")
        expected_spec = _spec(cal["N"], cal["epsilon"], cal["delta"], phases,
                              TRANSFER_ORDERS, "cifar_mnist_method_transfer")
    _need(cal.get("spec") == expected_spec, "Calibration spec disagrees with runtime phases")
    _need(cal.get("steps") == sum(p["T"] for p in phases), "Logical step total changed")
    bound = _epsilon(cal["N"], cal["delta"], phases, cal["order"])
    _need(cal.get("float_epsilon_bound") == bound, "Stored numerical privacy bound changed")
    certificate = a.verify_arm(expected_spec, ARM, cal["order"], phases)
    _need(certificate["verified"] and cal.get("certificate") == certificate,
          "Outward interval certificate differs or fails")
    upper = certificate["epsilon_upper_float_rounded_up"]
    _REPLAY_CACHE[cal["calibration_digest"]] = upper
    return upper


def verify_runtime(calibration, runtime_phases):
    """Reject every runtime privacy-parameter change; only an added LR is allowed."""
    upper = replay(calibration)
    _need(calibration.get("status") == "calibrated", "A skipped target cannot be trained")
    _need(isinstance(runtime_phases, list) and len(runtime_phases) == len(calibration["phases"]),
          "Runtime phase count changed")
    for supplied, expected in zip(runtime_phases, calibration["phases"]):
        phase = copy.deepcopy(supplied)
        lr = phase.pop("lr", None)
        if lr is not None:
            _decimal(lr, "runtime lr")
        _need(phase == expected, "Runtime phases differ from the certified calibration")
    return upper
