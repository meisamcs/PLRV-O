"""Local-only teaching dashboard with live numerical calibration."""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .engine import declaration, protocol
from .cifar import result_bridge
from .mnist import calibration as mnist

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ANCHORS = {}


def summary(declared):
    cal, mode = declared["calibration"], declared["task"]
    phases, cert = declared["phases"], declared["certificate"]
    archived = mode in ("mnist", "cifar10")
    token = cal["calibration_digest"] if archived else protocol.digest(cal)
    epsilon = cal["epsilon"] if archived else cal["input"]["epsilon"]
    delta = cal["delta"] if archived else cal["input"]["delta"]
    n = cal["N"] if archived else cal["input"]["N"]
    ANCHORS[token] = (mode, cal)
    return {"anchor_id": token, "mode": mode, "task_title": declared["preset"]["title"],
            "policy": declared["preset"]["policy"], "n": n, "epsilon": epsilon, "delta": delta,
            "order": declared["order"], "certificate": {"verified": cert["verified"],
                "epsilon_upper": cert["epsilon_upper_float_rounded_up"],
                "scope": cert["scope"]},
            "phases": [{k: p[k] for k in ("B", "T", "C", "theta", "sG", "raw_sum_noise_sd",
                                           "average_noise_sd", "m", "k")}
                       for p in phases], "arms": declared["arms"],
            "accountant_sha256": declared["accountant_sha256"],
            "evidence": declared["evidence"], "assumptions": cal["assumptions"]}


def calculate(payload):
    mode = payload.get("mode")
    advanced = {key: payload[key] for key in ("batch", "clip", "steps")
                if key in payload and mode == "sst2"}
    declared = declaration.declare(mode, payload.get("epsilon", "0.05"),
                                   payload.get("delta", "0.00001"),
                                   n=payload.get("n"), **advanced)
    return summary(declared)


def move(payload):
    key = payload["anchor_id"]
    if key not in ANCHORS:
        raise ValueError("Anchor expired; recalibrate it")
    mode, anchor = ANCHORS[key]
    epsilon = payload["epsilon"]
    optimizer = payload.get("optimizer", "sgd")
    if mode in ("mnist", "cifar10"):
        result = mnist.transfer(anchor, epsilon)
        if result["status"] == "skipped":
            return {"status": "path-endpoint", "target_epsilon": epsilon,
                    "endpoint": result["path_cap"]}
        phases = result["phases"]
        source = anchor["phases"]
        cert = result["certificate"]
    else:
        result = protocol.transfer(anchor, epsilon)
        if result["status"] != "calibrated":
            return result
        phases = [result["phase"]]
        source = anchor["arms"]["plrvo_sgn"]["phases"]
        cert = result["certificate"]
    lr = float(payload.get("anchor_lr", source[0].get("base_lr", 0.001)))
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Anchor LR must be finite and positive")
    source_scale = lr / source[0]["base_lr"] if mode in ("mnist", "cifar10") else 1.0
    return {"status": "calibrated", "target_epsilon": epsilon,
            "certificate": {"verified": cert["verified"],
                            "epsilon_upper": cert["epsilon_upper_float_rounded_up"],
                            "scope": cert["scope"]},
            "order": result["order"], "frozen": ["C", "T", "m", "k", "theta"],
            "lr_provenance": "User-declared anchor LR; candidates need validation before a final run.",
            "phases": [{"B": p["B"], "C": p["C"], "T": p["T"], "theta": p["theta"],
                        "sG": p["sG"], "lr_candidates": protocol.learning_rates(
                            source[i]["base_lr"] * source_scale if mode in ("mnist", "cifar10") else lr,
                            source[i]["B"], p["B"], optimizer)}
                       for i, p in enumerate(phases)]}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, value):
        raw = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/bootstrap":
            return self.respond(200, json.loads((ROOT / "stored/historical_mnist.json").read_text()))
        if path == "/api/catalog":
            return self.respond(200, declaration.catalog())
        filename = {"/": "index.html", "/style.css": "style.css", "/app.js": "app.js"}.get(path)
        if not filename:
            return self.respond(404, {"error": "Not found"})
        file = WEB / filename
        raw = file.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", {"index.html": "text/html", "style.css": "text/css",
                                          "app.js": "text/javascript"}[filename] + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path not in ("/api/calibrate", "/api/transfer", "/api/validate-result", "/api/select", "/api/normalize-cifar"):
            return self.respond(404, {"error": "Not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 1 or length > 1_000_000:
                raise ValueError("Request must be between 1 byte and 1 MB")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")
            if self.path == "/api/calibrate":
                result = calculate(data)
            elif self.path == "/api/transfer":
                result = move(data)
            elif self.path == "/api/select":
                if not isinstance(data.get("rows"), list):
                    raise ValueError("Expected a list of validation runs")
                result = protocol.select_validation(data["rows"])
            elif self.path == "/api/normalize-cifar":
                result = result_bridge.normalize(data)
            else:
                protocol.validate_public_result(data)
                config = data.get("configuration", data)
                result = {"valid": True, "status": "imported_result_schema_checked",
                          "run_id": data["run_id"], "split": data["split"],
                          "dataset": data.get("dataset", config.get("dataset", "unknown")),
                          "mechanism": data.get("mechanism", config.get("mechanism", "unknown")),
                          "optimizer": data["optimizer"], "lr": data["lr"],
                          "privacy_key": data["privacy_key"],
                          "accuracy_percent": data["accuracy_percent"],
                          "epsilon": data.get("epsilon", config.get("epsilon")),
                          "accounted_epsilon_upper": data.get("accounted_epsilon_upper", config.get("accounted_epsilon_upper")),
                          "config_sha256": data["config_sha256"],
                          "note": "Schema and numerical bounds checked; execution provenance is not independently verified."}
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            return self.respond(400, {"error": str(exc)})
        self.respond(200, result)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        parser.error("Only a loopback host is supported")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
