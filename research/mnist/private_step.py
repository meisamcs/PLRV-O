"""Small, readable per-example DP training loop for MNIST and SST-2 heads.

This implements the ideal mechanism's structure. Torch PRNG and finite precision
are engineering approximations, not a formal implementation-level DP proof.
"""
from __future__ import annotations

import math
import secrets

import torch
from torch import nn
from torch.func import functional_call, grad, vmap


def median_noise(shape, *, theta, k, device):
    if k != 8 or theta <= 0:
        raise ValueError("This replay supports finite median m=3, k=8 only")
    draws = []
    for _ in range(3):
        concentration = torch.tensor(float(k), device=device, dtype=torch.float64)
        rate = torch.tensor(1.0 / theta, device=device, dtype=torch.float64)
        gamma = torch.distributions.Gamma(concentration, rate).sample(shape)
        laplace = torch.distributions.Laplace(torch.zeros_like(gamma), gamma.reciprocal()).sample()
        draws.append(laplace)
    return torch.stack(draws).median(dim=0).values


def private_train(net, x, y, validation_x, validation_y, phases, *, mechanism="plrvo",
                  optimizer="sgd", microbatch=16, device="cpu"):
    if mechanism not in ("plrvo", "gaussian") or optimizer not in ("sgd", "adam"):
        raise ValueError("Unsupported mechanism or optimizer")
    if microbatch < 1 or len(x) < 2:
        raise ValueError("Invalid microbatch or training data")
    # The caller initializes the model with a public seed. Sampling/noise streams
    # are separately seeded from OS entropy and never returned or saved.
    net = net.to(device)
    x, y = x.to(device), y.to(device)
    validation_x, validation_y = validation_x.to(device), validation_y.to(device)
    torch.manual_seed(secrets.randbits(63))
    sampler = torch.Generator(device=device).manual_seed(secrets.randbits(63))
    opt = (torch.optim.SGD(net.parameters(), lr=phases[0]["lr"], momentum=.9)
           if optimizer == "sgd" else torch.optim.Adam(net.parameters(), lr=phases[0]["lr"]))
    params = dict(net.named_parameters())
    trainable = {name: p for name, p in params.items() if p.requires_grad}
    if not trainable:
        raise ValueError("No trainable parameters")

    def loss(tp, xx, yy):
        all_params = dict(params)
        all_params.update(tp)
        logits = functional_call(net, all_params, (xx.unsqueeze(0),))
        return nn.functional.cross_entropy(logits, yy.unsqueeze(0))

    per_record = vmap(grad(loss), in_dims=(None, 0, 0))
    steps = 0
    for phase in phases:
        batch, clip, count = int(phase["B"]), float(phase["C"]), int(phase["T"])
        if not (0 < batch < len(x) and clip > 0 and count > 0 and phase["lr"] > 0):
            raise ValueError("Invalid private training phase")
        opt.param_groups[0]["lr"] = float(phase["lr"])
        for _ in range(count):
            ids = (torch.rand(len(x), device=device, generator=sampler) < batch / len(x)).nonzero().flatten()
            sums = {name: torch.zeros_like(p, dtype=torch.float64) for name, p in trainable.items()}
            for chunk in ids.split(microbatch):
                if chunk.numel() == 0:
                    continue
                g = per_record(trainable, x[chunk], y[chunk])
                norms = sum(v.reshape(len(chunk), -1).double().square().sum(1) for v in g.values()).sqrt()
                factors = (clip / norms.clamp_min(1e-30)).clamp_max(1.0)
                for name, value in g.items():
                    sums[name].add_(torch.einsum("i,i...->...", factors, value.double()))
            with torch.no_grad():
                for name, param in trainable.items():
                    if mechanism == "plrvo":
                        z = median_noise(param.shape, theta=float(phase["theta"]), k=int(phase["k"]), device=device)
                        noisy = torch.sign(sums[name] + z) / (12 * batch * float(phase["theta"]))
                    else:
                        z = torch.randn_like(sums[name]) * clip * float(phase["noise_multiplier"])
                        noisy = (sums[name] + z) / batch
                    if not torch.isfinite(noisy).all():
                        raise FloatingPointError("Nonfinite private gradient")
                    param.grad = noisy.to(param.dtype)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
    net.eval()
    with torch.no_grad():
        correct = 0
        for xx, yy in zip(validation_x.split(256), validation_y.split(256)):
            correct += int((net(xx).argmax(-1) == yy).sum())
    return {"accuracy_percent": 100 * correct / len(validation_y), "correct": correct,
            "evaluation_count": len(validation_y), "steps": steps}
