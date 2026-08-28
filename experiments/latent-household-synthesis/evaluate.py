"""The three gates, in order.

1. Round-trip fidelity on the held-out wave. Gates everything: if the
   bottleneck cannot carry a household, nothing downstream means anything.
2. Unconditional fidelity of GMM-sampled households -- marginals, joints,
   a discriminator, and a memorisation check.
3. The experiment that decides whether the idea works: fit ``g_phi`` to six
   aggregates from the held-out wave and score the statistics the optimiser
   never saw.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from config import Config
from data import HouseholdData
from perturb import fit_perturbation, generate, soft_aggregates
from stats import ALL_STATS, TARGETED, UNTARGETED, Population, hard_stats
from vae import HouseholdVAE, LatentSampler, reference_condition, wave_onehot

@contextlib.contextmanager
def deterministic_eval():
    """Run evaluation single-threaded, so results are bitwise reproducible.

    Multi-threaded float reduction order is not deterministic, and it does not
    stay in the last bits: it moves the fitted latent GMM, then which side of a
    Bernoulli threshold a household lands on, and ends up worth a few
    thousandths of discriminator AUC between identical commands. Training is
    left multi-threaded on purpose -- its non-reproducibility is real, and
    `run.py replicate` is the measurement of it rather than a workaround.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


AGE_BANDS = [(0, 16), (16, 30), (30, 45), (45, 65), (65, 200)]
INCOME_BANDS = [(0, 1), (1, 12_500), (12_500, 30_000), (30_000, 50_000),
                (50_000, 100_000), (100_000, np.inf)]


def population_of(data: HouseholdData) -> Population:
    return Population(data.present, data.age, data.income * data.present)


# ---------------------------------------------------------------- gate 1
def gate1_roundtrip(cfg: Config, model: HouseholdVAE, data: HouseholdData) -> dict:
    """Encode -> decode the held-out wave, deterministically.

    The held-out wave has no one-hot of its own, so it is encoded under the
    reference (most recent training) wave condition -- the honest choice, since
    at generation time we do not know the future wave's indicator either.
    """
    hold = data.for_waves((cfg.holdout_wave,))
    x = torch.from_numpy(hold.features(cfg))
    c = reference_condition(cfg, len(x))
    s = cfg.n_max
    with torch.no_grad():
        mu, _ = model.encode(x, c)
        heads = model.decode(mu, c)

    present = x[:, :s].numpy() > 0
    age_true = x[:, s : 2 * s].numpy() * cfg.age_scale
    zero_true = x[:, 2 * s : 3 * s].numpy() > 0
    log_scale = float(np.log1p(cfg.income_scale))
    inc_true = np.expm1(x[:, 3 * s : 4 * s].numpy() * log_scale)

    age_hat = heads.age.numpy() * cfg.age_scale
    inc_hat = np.expm1(heads.log_inc.numpy().clip(min=0.0) * log_scale)
    present_hat = heads.present_logit.numpy() > 0
    zero_hat = heads.zero_logit.numpy() > 0

    earner = present & ~zero_true
    inc_hat_eff = np.where(zero_hat, 0.0, inc_hat)

    # Income relative error by decile of true person income.
    inc_p = inc_true[present]
    inc_p_hat = inc_hat_eff[present]
    edges = np.quantile(inc_p, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    bucket = np.clip(np.digitize(inc_p, edges[1:-1]), 0, 9)
    rows = []
    for d in range(10):
        m = bucket == d
        t, h = inc_p[m].mean(), inc_p_hat[m].mean()
        rows.append({"decile": d + 1, "true": t, "recon": h,
                     "rel_error": (h - t) / t if t > 0 else np.nan})
    decile_table = pd.DataFrame(rows)

    k = max(1, int(0.01 * len(inc_p)))
    top_idx = np.argsort(inc_p)[-k:]
    top_true, top_recon = inc_p[top_idx].mean(), inc_p_hat[top_idx].mean()

    return {
        "age_mae_years": float(np.abs(age_hat - age_true)[present].mean()),
        "age_rmse_years": float(np.sqrt(((age_hat - age_true) ** 2)[present].mean())),
        "presence_accuracy": float((present_hat == present).mean()),
        "size_exact_match": float(
            (present_hat.sum(1) == present.sum(1)).mean()
        ),
        "zero_income_accuracy": float((zero_hat[present] == zero_true[present]).mean()),
        "log_income_mae": float(
            np.abs(np.log1p(inc_hat) - np.log1p(inc_true))[earner].mean()
        ),
        "top1pct_true": float(top_true),
        "top1pct_recon": float(top_recon),
        "top1pct_rel_error": float((top_recon - top_true) / top_true),
        "decile_table": decile_table,
        "passes": {
            "age_mae_lt_2y": float(np.abs(age_hat - age_true)[present].mean()) < 2.0,
            "top1pct_within_15pct": abs((top_recon - top_true) / top_true) < 0.15,
            "decile_max_rel_error": float(decile_table.rel_error.abs().max()),
        },
    }


# ---------------------------------------------------------------- gate 2
def _band_share(values: np.ndarray, bands) -> np.ndarray:
    return np.array([((values >= lo) & (values < hi)).mean() for lo, hi in bands])


def discriminator_auc(cfg: Config, synth: Population, real: Population, seed: int) -> float:
    """Gradient-boosted trees, synthetic vs real, on the raw 24-dim layout."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    def feats(p: Population) -> np.ndarray:
        return np.concatenate(
            [p.present, p.age / cfg.age_scale,
             (p.income <= 0) & (p.present > 0),
             np.log1p(p.income) / np.log1p(cfg.income_scale)], axis=1
        ).astype(np.float32)

    n = min(len(synth.present), len(real.present))
    X = np.vstack([feats(synth)[:n], feats(real)[:n]])
    y = np.r_[np.zeros(n), np.ones(n)]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed).fit(Xtr, ytr)
    return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))


def dcr_curve(cfg: Config, query: Population, reference: Population, n: int = 5000,
              seed: int = 0) -> np.ndarray:
    """Distance to closest record in the training set.

    Read against the held-out wave's own DCR curve, not against zero: real
    households from an unseen wave sit at some finite distance from the
    training set, and synthetic households should sit no closer.
    """
    from sklearn.neighbors import NearestNeighbors

    def feats(p: Population) -> np.ndarray:
        return np.concatenate(
            [p.present, p.age / cfg.age_scale,
             np.log1p(p.income) / np.log1p(cfg.income_scale)], axis=1
        ).astype(np.float32)

    rng = np.random.default_rng(seed)
    q = feats(query)
    q = q[rng.choice(len(q), min(n, len(q)), replace=False)]
    r = feats(reference)
    nn = NearestNeighbors(n_neighbors=1).fit(r)
    d, _ = nn.kneighbors(q)
    return d[:, 0]


def gate2_fidelity(cfg: Config, model: HouseholdVAE, sampler: LatentSampler,
                   data: HouseholdData, seed: int = 0) -> dict:
    synth = generate(cfg, model, sampler, cfg.n_synth, seed=seed)
    hold = population_of(data.for_waves((cfg.holdout_wave,)))
    train = population_of(data.for_waves(cfg.train_waves))

    marginals = pd.DataFrame(
        {
            "age_band": [f"{lo}-{hi}" for lo, hi in AGE_BANDS],
            "synthetic": _band_share(synth.person_age, AGE_BANDS),
            "holdout": _band_share(hold.person_age, AGE_BANDS),
        }
    )
    income_marginals = pd.DataFrame(
        {
            "income_band": [f"{lo:,.0f}-{hi:,.0f}" for lo, hi in INCOME_BANDS],
            "synthetic": _band_share(synth.person_income, INCOME_BANDS),
            "holdout": _band_share(hold.person_income, INCOME_BANDS),
        }
    )
    sizes = np.arange(1, cfg.n_max + 1)
    size_marginals = pd.DataFrame(
        {
            "size": sizes,
            "synthetic": [(synth.hh_size == s).mean() for s in sizes],
            "holdout": [(hold.hh_size == s).mean() for s in sizes],
        }
    )

    def joint_age_income(p: Population) -> np.ndarray:
        a, i = p.person_age, p.person_income
        return np.array(
            [i[(a >= lo) & (a < hi)].mean() if ((a >= lo) & (a < hi)).any() else 0.0
             for lo, hi in AGE_BANDS]
        )

    def joint_size_income(p: Population) -> np.ndarray:
        return np.array(
            [p.hh_income[p.hh_size == s].mean() if (p.hh_size == s).any() else 0.0
             for s in sizes]
        )

    joints = pd.DataFrame(
        {
            "cell": [f"age {lo}-{hi}" for lo, hi in AGE_BANDS]
            + [f"size {s}" for s in sizes],
            "synthetic": np.r_[joint_age_income(synth), joint_size_income(synth)],
            "holdout": np.r_[joint_age_income(hold), joint_size_income(hold)],
        }
    )
    joints["rel_error"] = (joints.synthetic - joints.holdout) / joints.holdout.replace(0, np.nan)

    auc = discriminator_auc(cfg, synth, hold, seed)
    dcr_synth = dcr_curve(cfg, synth, train, seed=seed)
    dcr_hold = dcr_curve(cfg, hold, train, seed=seed)

    return {
        "age_marginals": marginals,
        "income_marginals": income_marginals,
        "size_marginals": size_marginals,
        "joints": joints,
        "discriminator_auc": auc,
        "dcr_synth_median": float(np.median(dcr_synth)),
        "dcr_holdout_median": float(np.median(dcr_hold)),
        "dcr_ratio": float(np.median(dcr_synth) / np.median(dcr_hold)),
        "dcr_synth": dcr_synth,
        "dcr_holdout": dcr_hold,
        "tv_age": float(0.5 * np.abs(marginals.synthetic - marginals.holdout).sum()),
        "tv_income": float(
            0.5 * np.abs(income_marginals.synthetic - income_marginals.holdout).sum()
        ),
        "tv_size": float(0.5 * np.abs(size_marginals.synthetic - size_marginals.holdout).sum()),
        "passes": {"discriminator_auc_lt_0.75": auc < 0.75,
                   "dcr_not_closer_than_holdout": float(np.median(dcr_synth))
                   >= 0.9 * float(np.median(dcr_hold))},
        "synthetic": synth,
    }


# ---------------------------------------------------------------- gate 3
@dataclass
class Gate3Result:
    targets: dict[str, float]
    truth: dict[str, float]
    baseline: dict[str, float]
    perturbed: dict[str, float]
    table: pd.DataFrame
    ensemble: pd.DataFrame
    ensemble_table: pd.DataFrame
    history: pd.DataFrame
    soft_hard_gap: pd.DataFrame


def error_table(truth: dict, baseline: dict, perturbed: dict) -> pd.DataFrame:
    rows = []
    for name in ALL_STATS:
        t, b, p = truth[name], baseline[name], perturbed[name]
        eb, ep = abs(b - t), abs(p - t)
        rows.append(
            {
                "statistic": name,
                "kind": "targeted" if name in TARGETED else "untargeted",
                "holdout_truth": t,
                "baseline": b,
                "perturbed": p,
                "baseline_rel_err": eb / abs(t) if t else np.nan,
                "perturbed_rel_err": ep / abs(t) if t else np.nan,
                "error_reduction": 1.0 - ep / eb if eb > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def ensemble_error_table(truth: dict, baseline: dict, ensemble: pd.DataFrame) -> pd.DataFrame:
    """Error table averaged over independent fits, with the spread alongside."""
    rows = []
    for name in ALL_STATS:
        t, b = truth[name], baseline[name]
        vals = ensemble[name].to_numpy()
        errs = np.abs(vals - t) / abs(t)
        rows.append(
            {
                "statistic": name,
                "kind": "targeted" if name in TARGETED else "untargeted",
                "holdout_truth": t,
                "baseline": b,
                "perturbed_mean": vals.mean(),
                "perturbed_sd": vals.std(),
                "baseline_rel_err": abs(b - t) / abs(t),
                "perturbed_rel_err_mean": errs.mean(),
                "perturbed_rel_err_sd": errs.std(),
            }
        )
    return pd.DataFrame(rows)


def gate3_experiment(cfg: Config, model: HouseholdVAE, sampler: LatentSampler,
                     data: HouseholdData, verbose: bool = True) -> Gate3Result:
    hold = population_of(data.for_waves((cfg.holdout_wave,)))
    truth = hard_stats(hold)
    targets = {k: truth[k] for k in TARGETED}

    baseline_pop = generate(cfg, model, sampler, cfg.n_synth, seed=cfg.seed)
    baseline = hard_stats(baseline_pop)

    g, history = fit_perturbation(cfg, model, sampler, targets, seed=cfg.seed, verbose=verbose)
    perturbed_pop = generate(cfg, model, sampler, cfg.n_synth, g=g, seed=cfg.seed)
    perturbed = hard_stats(perturbed_pop)

    soft = soft_aggregates(cfg, model, sampler, cfg.n_synth, g=g, seed=cfg.seed)
    gap = pd.DataFrame(
        {
            "statistic": list(soft),
            "soft": [soft[k] for k in soft],
            "hard": [perturbed[k] for k in soft],
        }
    )
    gap["rel_gap"] = (gap.soft - gap.hard) / gap.hard.abs().replace(0, np.nan)

    # M independent fits: different seeds, different latent batches. A single
    # fit is eight seconds, so there is no excuse for reporting one of them:
    # the ensemble is both the uncertainty estimate and the robust headline.
    rows = []
    for m in range(cfg.ensemble_size):
        gm, _ = fit_perturbation(cfg, model, sampler, targets, seed=1000 + m)
        pm = hard_stats(generate(cfg, model, sampler, 20_000, g=gm, seed=1000 + m))
        rows.append({"fit": m, **pm})
    ensemble = pd.DataFrame(rows)

    return Gate3Result(
        targets=targets, truth=truth, baseline=baseline, perturbed=perturbed,
        table=error_table(truth, baseline, perturbed),
        ensemble=ensemble,
        ensemble_table=ensemble_error_table(truth, baseline, ensemble),
        history=history.to_frame(), soft_hard_gap=gap,
    )
