"""Configuration for the latent-space household synthesis prototype.

Everything the experiment needs lives in one dataclass so that beta / lambda
sweeps are a single keyword argument away.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    # ------------------------------------------------------------------ data
    waves: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022)
    """FRS wave start years. 2018 == the 2018/19 survey year."""

    holdout_wave: int = 2022
    """Wave held out entirely: supplies held-out households AND held-out
    aggregates. Never seen by the VAE or the GMM."""

    n_max: int = 6
    """Slots per household. Households larger than this are dropped."""

    bucket: str = "policyengine-uk-microdata"
    gcs_prefix: str = "ukds/frs"

    work_dir: Path = PACKAGE_ROOT / "runs"
    """All artefacts (raw microdata, caches, checkpoints, figures) land here.
    Git-ignored: the FRS is licensed microdata and must not be committed."""

    age_scale: float = 100.0
    income_scale: float = 3e6
    """Income transform is log1p(income) / log1p(income_scale)."""

    weeks_per_year: float = 52.0

    # ------------------------------------------------------------------- VAE
    d_z: int = 16
    hidden: int = 256
    beta: float = 0.05
    """Picked by the sweep in `run.py sweep`, on the gates rather than by eye:
    0.05 is the only value that clears gate 1 on incomes as well as ages."""
    free_bits: float = 0.0
    """Nats per latent dimension protected from the KL penalty. 0 disables."""

    epochs: int = 60
    batch_size: int = 1024
    lr: float = 1e-3

    w_present: float = 1.0
    w_age: float = 1.0
    w_zero_inc: float = 1.0
    w_log_inc: float = 1.0

    # ------------------------------------------------------------ GMM sampler
    gmm_components: int = 40
    """Ten components is not enough: the aggregate posterior is lumpier than
    that, and the shortfall shows up as discriminator AUC rather than as
    anything visible in the VAE. Going 10 -> 40 moves AUC 0.77 -> 0.70 with
    the VAE untouched."""

    gmm_covariance: str = "full"

    # ------------------------------------------------------- decoding hygiene
    sample_continuous: bool = True
    """Hard samples draw age / log-income from N(head, sigma^2) with the
    learned observation scale, rather than taking the head mean. Deterministic
    decoding visibly under-disperses both marginals."""

    age_cap: float = 80.0
    """FRS AGE80 top-codes adults at 80, so no real record exceeds it. Without
    the cap the sampling noise smears the top-code spike across 78-84, which
    is a decoding artefact rather than anything the model believes."""

    round_age: bool = True
    """Round sampled ages to whole years. FRS ages are integers, so continuous
    ages are a giveaway: leaving them unrounded costs 0.24 of discriminator
    AUC on its own, which says nothing about the distribution."""

    # ------------------------------------------ perturbation function (model B)
    perturb_kind: str = "affine"        # "affine" | "mlp"
    perturb_hidden: int = 64            # only used by "mlp"
    perturb_steps: int = 300
    perturb_lr: float = 1e-2
    perturb_batch: int = 4096
    lam_identity: float = 0.01          # lambda_1 : E||g(z) - z||^2
    lam_mmd: float = 10.0               # lambda_2 : MMD(g(z) || GMM)
    mmd_subsample: int = 512            # kernel matrix side length
    monitor_batch: int = 8192           # fixed batch for the mode-seeking monitor

    share_mode: str = "probit"          # "probit" (analytic) | "sigmoid" (annealed)
    """How threshold shares are relaxed for the gradient. "sigmoid" is the
    temperature-annealed indicator; "probit" is the exact expectation of the
    same indicator under the decoder's Gaussian heads. Probit wins on the
    plan's own hygiene check -- see `run.py modes`."""
    tau_income_start: float = 5000.0
    tau_income_end: float = 500.0
    tau_age_start: float = 5.0          # years
    tau_age_end: float = 0.5

    # ------------------------------------------------------------ evaluation
    n_synth: int = 50_000
    ensemble_size: int = 20
    seed: int = 0

    # --------------------------------------------------------------- derived
    @property
    def train_waves(self) -> tuple[int, ...]:
        return tuple(w for w in self.waves if w != self.holdout_wave)

    @property
    def n_train_waves(self) -> int:
        return len(self.train_waves)

    @property
    def reference_wave(self) -> int:
        """Wave condition used when generating. The most recent *training*
        wave: the perturbation's job is to carry that population forward."""
        return max(self.train_waves)

    @property
    def n_feat(self) -> int:
        return 4 * self.n_max

    @property
    def raw_dir(self) -> Path:
        return self.work_dir / "raw"

    @property
    def cache_path(self) -> Path:
        return self.work_dir / "households.npz"

    @property
    def checkpoint_path(self) -> Path:
        return self.work_dir / f"vae_beta{self.beta:g}_seed{self.seed}.pt"

    @property
    def figure_dir(self) -> Path:
        return self.work_dir / "figures"

    @property
    def report_dir(self) -> Path:
        return self.work_dir / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.work_dir, self.raw_dir, self.figure_dir, self.report_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_json(self) -> str:
        d = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}
        return json.dumps(d, indent=2, default=list)

    def replace(self, **kwargs) -> "Config":
        return replace(self, **kwargs)
