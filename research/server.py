"""Local-only teaching dashboard with live numerical calibration."""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .engine import protocol
from .mnist import calibration as mnist

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
ANCHORS = {}


def summary(cal, mode):
    if mode == "mnist":
        phases = cal["phases"]
        cert = cal["certificate"]
        token = cal["calibration_digest"]
        order = cal["order"]
        epsilon = cal["epsilon"]
        delta = cal["delta"]
        n = cal["N"]
    else:
        arm = cal["arms"]["plrvo_sgn"]
        phases = arm["phases"]
        cert = arm["privacy_certificate"]
        token = protocol.digest(cal)
        order = arm["order"]
        epsilon = cal["input"]["epsilon"]
        delta = cal["input"]["delta"]
        n = cal["input"]["N"]
    ANCHORS[token] = (mode, cal)
    return {"anchor_id": token, "mode": mode, "n": n, "epsilon": epsilon, "delta": delta,
            "order": order, "certificate": {"verified": cert["verified"],
                "epsilon_upper": cert["epsilon_upper_float_rounded_up"],
                "scope": cert["scope"]},
            "phases": [{k: p[k] for k in ("B", "T", "C", "theta", "sG", "raw_sum_noise_sd",
                                           "average_noise_sd", "m", "k")}
                       for p in phases],
            "assumptions": cal["assumptions"] if mode == "mnist" else cal["assumptions"]}


def calculate(payload):
    mode = payload.get("mode")
    if mode == "mnist":
        template = json.loads((ROOT / "mnist/source_template.json").read_text())["source_config"]
        cal = mnist.calibrate_anchor(int(payload.get("n", 55000)), template,
                                     payload.get("epsilon", "0.05"), payload.get("delta", "0.00001"))
    elif mode == "sst2":
        n = int(payload.get("n", 67349))
        b = int(payload.get("batch", 256))
        t = int(payload.get("steps", math.ceil(2 * n / b)))
        cal = protocol.warmup(n=n, batch=b, clip=payload.get("clip", "0.1"), steps=t,
                              epsilon=payload.get("epsilon", "0.05"),
                              delta=payload.get("delta", "0.00001"))
    else:
        raise ValueError("mode must be mnist or sst2")
    return summary(cal, mode)


def move(payload):
    key = payload["anchor_id"]
    if key not in ANCHORS:
        raise ValueError("Anchor expired; recalibrate it")
    mode, anchor = ANCHORS[key]
    epsilon = payload["epsilon"]
    optimizer = payload.get("optimizer", "sgd")
    if mode == "mnist":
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
    return {"status": "calibrated", "target_epsilon": epsilon,
            "certificate": {"verified": cert["verified"],
                            "epsilon_upper": cert["epsilon_upper_float_rounded_up"],
                            "scope": cert["scope"]},
            "order": result["order"], "frozen": ["C", "T", "m", "k", "theta"],
            "phases": [{"B": p["B"], "C": p["C"], "T": p["T"], "theta": p["theta"],
                        "sG": p["sG"], "lr_candidates": protocol.learning_rates(
                            source[i].get("base_lr", lr) if mode == "mnist" else lr,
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
        if self.path not in ("/api/calibrate", "/api/transfer", "/api/validate-result", "/api/select"):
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
