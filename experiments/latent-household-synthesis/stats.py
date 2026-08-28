"""Aggregate statistics, defined once and evaluated two ways.

``hard_stats`` reads a sampled population (numpy). ``SoftAggregates`` reads
decoder heads and stays differentiable. The two must agree: the soft path
exists only to carry gradients into ``perturb.py``, and every number that
gets reported comes from the hard path.

Two soft modes:

* ``sigmoid``  - the plan's temperature-annealed relaxation of an indicator.
* ``probit``   - the exact expectation of the same indicator under the
  decoder's own Gaussian heads. No temperature, no annealing, no vanishing
  gradients, and the soft/hard gap collapses to Monte-Carlo noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from config import Config

INCOME_THRESHOLDS = (12_500.0, 50_000.0, 100_000.0)


@dataclass
class Population:
    """A hard population. ``(H, S)`` arrays."""

    present: np.ndarray
    age: np.ndarray
    income: np.ndarray

    @classmethod
    def from_features(cls, x: np.ndarray, cfg: Config) -> "Population":
        from data import unpack_features

        present, age, income = unpack_features(x, cfg)
        return cls(present, age, income * present)

    @property
    def person_age(self) -> np.ndarray:
        return self.age[self.present > 0]

    @property
    def person_income(self) -> np.ndarray:
        return self.income[self.present > 0]

    @property
    def hh_income(self) -> np.ndarray:
        return (self.income * self.present).sum(1)

    @property
    def hh_size(self) -> np.ndarray:
        return self.present.sum(1)


# ------------------------------------------------------------------ hard side
def _share_gt(x: np.ndarray, t: float) -> float:
    return float((x > t).mean())


TARGETED: tuple[str, ...] = (
    "mean_hh_income",
    "share_income_gt_12500",
    "share_income_gt_50000",
    "share_age_0_15",
    "share_age_65p",
    "mean_hh_size",
)

UNTARGETED: tuple[str, ...] = (
    "p25_earner_income",
    "p75_earner_income",
    "share_income_gt_100000",
    "share_single_person_hh",
    "mean_age_top_decile_earners",
)

ALL_STATS: tuple[str, ...] = TARGETED + UNTARGETED


def hard_stats(pop: Population) -> dict[str, float]:
    """Every statistic, targeted and untargeted, from a sampled population."""
    inc = pop.person_income
    age = pop.person_age
    earners = inc[inc > 0]
    cut = np.quantile(inc, 0.9) if len(inc) else 0.0
    top_decile = pop.present > 0
    top_decile = top_decile & (pop.income >= cut)
    return {
        "mean_hh_income": float(pop.hh_income.mean()),
        "share_income_gt_12500": _share_gt(inc, 12_500.0),
        "share_income_gt_50000": _share_gt(inc, 50_000.0),
        "share_age_0_15": float((age < 16.0).mean()),
        "share_age_65p": float((age >= 65.0).mean()),
        "mean_hh_size": float(pop.hh_size.mean()),
        "p25_earner_income": float(np.quantile(earners, 0.25)) if len(earners) else 0.0,
        "p75_earner_income": float(np.quantile(earners, 0.75)) if len(earners) else 0.0,
        "share_income_gt_100000": _share_gt(inc, 100_000.0),
        "share_single_person_hh": float((pop.hh_size == 1).mean()),
        "mean_age_top_decile_earners": float(pop.age[top_decile].mean())
        if top_decile.any()
        else 0.0,
    }


# ------------------------------------------------------------------ soft side
def _scalar(v) -> float:
    return float(v.detach()) if isinstance(v, torch.Tensor) else float(v)


def _ndtr(x: torch.Tensor) -> torch.Tensor:
    return torch.special.ndtr(x)


class SoftAggregates:
    """Differentiable versions of the six targeted statistics."""

    def __init__(self, cfg: Config, sigma_age: torch.Tensor, sigma_log_inc: torch.Tensor):
        self.cfg = cfg
        self.log_scale = float(np.log1p(cfg.income_scale))
        self.sigma_age_years = float(_scalar(sigma_age)) * cfg.age_scale
        self.sigma_log_inc = float(_scalar(sigma_log_inc))
        if not cfg.sample_continuous:
            self.sigma_age_years = 0.0
            self.sigma_log_inc = 0.0

    # -- per-slot quantities ------------------------------------------------
    def slot_terms(self, heads) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        p = heads.present_logit.sigmoid()
        p_earn = 1.0 - heads.zero_logit.sigmoid()
        mu_age = heads.age * cfg.age_scale
        mu_log = heads.log_inc * self.log_scale
        sig_log = self.sigma_log_inc * self.log_scale
        # E[expm1(N(mu, sig^2))] under the decoder's own Gaussian head.
        expected_income = torch.exp(mu_log + 0.5 * sig_log**2) - 1.0
        return {
            "p": p,
            "p_earn": p_earn,
            "mu_age": mu_age,
            "mu_log": mu_log,
            "sig_log": sig_log,
            "expected_income": expected_income.clamp(min=0.0),
        }

    def _p_income_gt(self, t: dict, threshold: float, tau: float) -> torch.Tensor:
        if self.cfg.share_mode == "probit" and t["sig_log"] > 0:
            zscore = (t["mu_log"] - float(np.log1p(threshold))) / t["sig_log"]
            return t["p_earn"] * _ndtr(zscore)
        return t["p_earn"] * torch.sigmoid((t["expected_income"] - threshold) / tau)

    def _p_age_lt(self, t: dict, threshold: float, tau: float) -> torch.Tensor:
        # Hard samples round age to whole years, so "age < 16" on the rounded
        # value is "age < 15.5" on the continuous one. Half a year of drift is
        # enough to break the soft/hard check, so match the convention here.
        if self.cfg.round_age:
            threshold = threshold - 0.5
        if self.cfg.share_mode == "probit" and self.sigma_age_years > 0:
            return _ndtr((threshold - t["mu_age"]) / self.sigma_age_years)
        return torch.sigmoid((threshold - t["mu_age"]) / tau)

    # -- the six targets ----------------------------------------------------
    def __call__(self, heads, tau_income: float, tau_age: float) -> dict[str, torch.Tensor]:
        t = self.slot_terms(heads)
        p = t["p"]
        n_persons = p.sum()
        slot_income = t["p_earn"] * t["expected_income"]

        def person_share(q: torch.Tensor) -> torch.Tensor:
            return (p * q).sum() / n_persons

        return {
            "mean_hh_income": (p * slot_income).sum(1).mean(),
            "share_income_gt_12500": person_share(self._p_income_gt(t, 12_500.0, tau_income)),
            "share_income_gt_50000": person_share(self._p_income_gt(t, 50_000.0, tau_income)),
            "share_age_0_15": person_share(self._p_age_lt(t, 16.0, tau_age)),
            "share_age_65p": person_share(1.0 - self._p_age_lt(t, 65.0, tau_age)),
            "mean_hh_size": p.sum(1).mean(),
        }

    def per_household(self, heads, tau_income: float, tau_age: float) -> dict[str, torch.Tensor]:
        """Household-level contributions, used to monitor mode-seeking."""
        t = self.slot_terms(heads)
        p = t["p"]
        slot_income = t["p_earn"] * t["expected_income"]
        return {
            "hh_income": (p * slot_income).sum(1),
            "hh_size": p.sum(1),
        }


def anneal(step: int, total: int, start: float, end: float) -> float:
    """Geometric anneal from ``start`` to ``end`` over ``total`` steps."""
    if total <= 1:
        return end
    frac = step / (total - 1)
    return float(start * (end / start) ** frac)


def stats_table(named: dict[str, dict[str, float]]) -> "object":
    import pandas as pd

    return pd.DataFrame(named).reindex(ALL_STATS)
