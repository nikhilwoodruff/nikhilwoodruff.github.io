"""Model B: the perturbation function.

Given a vector of aggregate targets ``T``, find ``g_phi: z -> z'`` so that
decoding ``g_phi(z)`` for ``z`` drawn from the latent GMM produces a
population matching ``T``.

The default ``g_phi`` is affine with a zero-initialised residual,
``z' = z + A z + b`` -- 272 parameters for ``d_z = 16``. That is the clamp in
its strongest form: a shift and a shear of the population manifold, and far
too few degrees of freedom to reach an off-manifold pocket that games six
targets with nonsense households. Two soft clamps back it up:

* ``lam_identity`` penalises ``E||g(z) - z||^2`` -- stay near the unperturbed
  population unless the targets genuinely demand otherwise;
* ``lam_mmd`` penalises the MMD between the perturbed latent cloud and fresh
  GMM draws -- stay on the manifold the decoder was trained on.

A fit is ~300 Adam steps on fresh latent batches: a few seconds. That is the
headline property. A new target set does not need a new generative model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from config import Config
from stats import Population, SoftAggregates, TARGETED, anneal
from vae import HouseholdVAE, LatentSampler, reference_condition


class AffinePerturbation(nn.Module):
    """z' = z + A z + b, with A and b initialised to zero (g = identity)."""

    def __init__(self, d_z: int):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(d_z, d_z))
        self.b = nn.Parameter(torch.zeros(d_z))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + z @ self.A.T + self.b


class MLPPerturbation(nn.Module):
    """z' = z + MLP(z). Only reach for this if affine demonstrably cannot."""

    def __init__(self, d_z: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_z, hidden), nn.Tanh(), nn.Linear(hidden, d_z)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


def make_perturbation(cfg: Config) -> nn.Module:
    if cfg.perturb_kind == "affine":
        return AffinePerturbation(cfg.d_z)
    if cfg.perturb_kind == "mlp":
        return MLPPerturbation(cfg.d_z, cfg.perturb_hidden)
    raise ValueError(f"unknown perturb_kind {cfg.perturb_kind!r}")


def _sq_dists(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T


def mmd_rbf(x: torch.Tensor, y: torch.Tensor, bandwidth: float) -> torch.Tensor:
    """Unbiased-ish Gaussian-kernel MMD^2 between two latent clouds."""
    kxx = torch.exp(-_sq_dists(x, x) / (2 * bandwidth))
    kyy = torch.exp(-_sq_dists(y, y) / (2 * bandwidth))
    kxy = torch.exp(-_sq_dists(x, y) / (2 * bandwidth))
    return kxx.mean() + kyy.mean() - 2.0 * kxy.mean()


def median_bandwidth(z: torch.Tensor) -> float:
    d = _sq_dists(z, z)
    return float(d[d > 0].median().clamp(min=1e-6))


@dataclass
class FitHistory:
    step: list[int] = field(default_factory=list)
    fit: list[float] = field(default_factory=list)
    identity: list[float] = field(default_factory=list)
    mmd: list[float] = field(default_factory=list)
    hh_income_sd: list[float] = field(default_factory=list)
    hh_income_iqr: list[float] = field(default_factory=list)
    hh_size_sd: list[float] = field(default_factory=list)
    soft: list[dict[str, float]] = field(default_factory=list)

    def to_frame(self):
        import pandas as pd

        base = pd.DataFrame(
            {
                "step": self.step, "fit": self.fit, "identity": self.identity,
                "mmd": self.mmd, "hh_income_sd": self.hh_income_sd,
                "hh_income_iqr": self.hh_income_iqr, "hh_size_sd": self.hh_size_sd,
            }
        )
        return pd.concat([base, pd.DataFrame(self.soft)], axis=1)


def fit_perturbation(
    cfg: Config,
    model: HouseholdVAE,
    sampler: LatentSampler,
    targets: dict[str, float],
    seed: int = 0,
    weights: dict[str, float] | None = None,
    verbose: bool = False,
) -> tuple[nn.Module, FitHistory]:
    """Fit ``g_phi`` to ``targets``. Seconds, not minutes."""
    torch.manual_seed(seed)
    for p in model.parameters():
        p.requires_grad_(False)

    names = [k for k in TARGETED if k in targets]
    unknown = set(targets) - set(names)
    if unknown:
        raise ValueError(f"no differentiable aggregate for {sorted(unknown)}")
    T = torch.tensor([targets[k] for k in names], dtype=torch.float32)
    scale = T.abs().clamp(min=1e-6)
    w = torch.tensor([(weights or {}).get(k, 1.0) for k in names], dtype=torch.float32)

    g = make_perturbation(cfg)
    opt = torch.optim.Adam(g.parameters(), lr=cfg.perturb_lr)
    soft = SoftAggregates(cfg, model.sigma_age, model.sigma_log_inc)
    cond = reference_condition(cfg, cfg.perturb_batch)

    z_bw = sampler.sample(cfg.mmd_subsample, seed=seed + 9_999)
    bandwidth = median_bandwidth(z_bw)
    history = FitHistory()
    m = cfg.mmd_subsample

    # Mode-seeking monitor. It has to run on a *fixed* batch: scored on the
    # fresh batch of each step, the spread of a heavy-tailed household income
    # distribution is dominated by whether a few very high earners happened to
    # land in that draw, and the monitor measures sampling noise instead of g.
    z_monitor = sampler.sample(cfg.monitor_batch, seed=seed + 7_777)
    cond_monitor = reference_condition(cfg, cfg.monitor_batch)

    for step in range(cfg.perturb_steps):
        z = sampler.sample(cfg.perturb_batch, seed=seed * 100_003 + step)
        z_ref = sampler.sample(m, seed=seed * 100_003 + step + 50_000)
        zp = g(z)
        heads = model.decode(zp, cond)

        tau_i = anneal(step, cfg.perturb_steps, cfg.tau_income_start, cfg.tau_income_end)
        tau_a = anneal(step, cfg.perturb_steps, cfg.tau_age_start, cfg.tau_age_end)
        agg = soft(heads, tau_i, tau_a)

        pred = torch.stack([agg[k] for k in names])
        fit = (w * ((pred - T) / scale) ** 2).sum()
        identity = ((zp - z) ** 2).sum(1).mean()
        mmd = mmd_rbf(zp[:m], z_ref, bandwidth)
        loss = fit + cfg.lam_identity * identity + cfg.lam_mmd * mmd

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 10 == 0 or step == cfg.perturb_steps - 1:
            with torch.no_grad():
                mon = soft.per_household(
                    model.decode(g(z_monitor), cond_monitor), tau_i, tau_a
                )
                inc = mon["hh_income"]
                q1, q3 = torch.quantile(inc, torch.tensor([0.25, 0.75]))
                history.step.append(step)
                history.fit.append(float(fit.detach()))
                history.identity.append(float(identity.detach()))
                history.mmd.append(float(mmd.detach()))
                history.hh_income_sd.append(float(inc.std()))
                history.hh_income_iqr.append(float(q3 - q1))
                history.hh_size_sd.append(float(mon["hh_size"].std()))
                history.soft.append({k: float(v) for k, v in agg.items()})
            if verbose and step % 50 == 0:
                print(
                    f"  step {step:4d}  fit {history.fit[-1]:.5f}  "
                    f"id {history.identity[-1]:.4f}  mmd {history.mmd[-1]:.5f}"
                )

    return g, history


@torch.no_grad()
def generate(
    cfg: Config,
    model: HouseholdVAE,
    sampler: LatentSampler,
    n: int,
    g: nn.Module | None = None,
    seed: int = 0,
) -> Population:
    """Draw ``n`` households as a *hard* population.

    Everything reported comes through here. Soft decoding exists only to move
    gradients; fractional people would silently inflate every total.
    """
    z = sampler.sample(n, seed=seed)
    if g is not None:
        z = g(z)
    cond = reference_condition(cfg, n)
    gen = torch.Generator().manual_seed(seed + 1)
    x = model.sample_hard(z, cond, generator=gen)
    return Population.from_features(x, cfg)


@torch.no_grad()
def soft_aggregates(
    cfg: Config,
    model: HouseholdVAE,
    sampler: LatentSampler,
    n: int,
    g: nn.Module | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """The soft aggregates at the end of a fit, for the soft/hard gap check."""
    z = sampler.sample(n, seed=seed)
    if g is not None:
        z = g(z)
    heads = model.decode(z, reference_condition(cfg, n))
    soft = SoftAggregates(cfg, model.sigma_age, model.sigma_log_inc)
    agg = soft(heads, cfg.tau_income_end, cfg.tau_age_end)
    return {k: float(v) for k, v in agg.items()}
