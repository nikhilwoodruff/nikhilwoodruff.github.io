"""Model A: the household VAE, plus the two-stage GMM latent sampler.

The decoder emits four heads per slot:

    presence logit | age | income-zero logit | log income

The two continuous heads are Gaussian with a *learned* global scale rather
than a bare MSE. That matters more than it looks: with plain MSE the age and
income terms are numerically tiny next to the two Bernoulli terms, beta * KL
wins, and reconstruction never gets off the ground. Learning the observation
scale puts every term on a nats footing, so beta means what the plan says it
means. The same scale is the sampling noise at decode time (decoding the head
mean visibly under-disperses both marginals) and is what makes the *soft*
aggregates in ``perturb.py`` exact rather than approximate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from data import HouseholdData


def wave_onehot(wave_idx: np.ndarray, waves: tuple[int, ...], all_waves: np.ndarray) -> np.ndarray:
    """One-hot over *training* waves, in the order given by ``waves``."""
    order = {int(w): i for i, w in enumerate(waves)}
    out = np.zeros((len(wave_idx), len(waves)), np.float32)
    for row, wi in enumerate(wave_idx):
        year = int(all_waves[wi])
        if year in order:
            out[row, order[year]] = 1.0
    return out


_LOG_2PI = float(np.log(2.0 * np.pi))


def _gaussian_nll(pred: torch.Tensor, target: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 * (((pred - target) / sigma) ** 2 + _LOG_2PI) + torch.log(sigma)


def mlp(sizes: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


@dataclass
class DecoderHeads:
    """Raw decoder output, shape (B, n_max) each."""

    present_logit: torch.Tensor
    age: torch.Tensor
    zero_logit: torch.Tensor
    log_inc: torch.Tensor


class HouseholdVAE(nn.Module):
    def __init__(self, cfg: Config, n_cond: int):
        super().__init__()
        self.cfg = cfg
        self.n_cond = n_cond
        self.n_feat = cfg.n_feat
        h = cfg.hidden
        self.encoder = mlp([self.n_feat + n_cond, h, h, 2 * cfg.d_z])
        self.decoder = mlp([cfg.d_z + n_cond, h, h, 4 * cfg.n_max])
        # Learned global observation scales for the two continuous heads.
        self.log_sigma_age = nn.Parameter(torch.tensor(-2.5))
        self.log_sigma_log_inc = nn.Parameter(torch.tensor(-2.5))

    @property
    def sigma_age(self) -> torch.Tensor:
        return self.log_sigma_age.clamp(-6.0, 1.0).exp()

    @property
    def sigma_log_inc(self) -> torch.Tensor:
        return self.log_sigma_log_inc.clamp(-6.0, 1.0).exp()

    # ------------------------------------------------------------------ core
    def encode(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.encoder(torch.cat([x, c], 1)).chunk(2, dim=1)
        return mu, logvar.clamp(-8.0, 8.0)

    def decode(self, z: torch.Tensor, c: torch.Tensor) -> DecoderHeads:
        raw = self.decoder(torch.cat([z, c], 1)).view(-1, 4, self.cfg.n_max)
        return DecoderHeads(raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3])

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z, c), mu, logvar

    # ----------------------------------------------------------------- loss
    def loss(self, x, c, beta: float) -> tuple[torch.Tensor, dict]:
        cfg = self.cfg
        s = cfg.n_max
        present, age, zero_inc, log_inc = (x[:, i * s : (i + 1) * s] for i in range(4))
        heads, mu, logvar = self(x, c)

        alive = present
        earner = present * (1.0 - zero_inc)

        l_present = F.binary_cross_entropy_with_logits(
            heads.present_logit, present, reduction="none"
        ).sum(1).mean()
        l_age = (_gaussian_nll(heads.age, age, self.sigma_age) * alive).sum(1).mean()
        l_zero = (
            F.binary_cross_entropy_with_logits(heads.zero_logit, zero_inc, reduction="none")
            * alive
        ).sum(1).mean()
        l_inc = (_gaussian_nll(heads.log_inc, log_inc, self.sigma_log_inc) * earner).sum(1).mean()

        kl_dim = 0.5 * (mu**2 + logvar.exp() - 1.0 - logvar).mean(0)
        if cfg.free_bits > 0:
            kl_dim = kl_dim.clamp(min=cfg.free_bits)
        kl = kl_dim.sum()

        total = (
            cfg.w_present * l_present
            + cfg.w_age * l_age
            + cfg.w_zero_inc * l_zero
            + cfg.w_log_inc * l_inc
            + beta * kl
        )
        parts = {
            "present": l_present.item(), "age": l_age.item(),
            "zero_inc": l_zero.item(), "log_inc": l_inc.item(),
            "kl": kl.item(), "total": total.item(),
            "sigma_age": float(self.sigma_age.detach()),
            "sigma_log_inc": float(self.sigma_log_inc.detach()),
            "active_dims": int((kl_dim > 0.01).sum().item()),
        }
        return total, parts

    # ------------------------------------------------------- decoding to data
    @torch.no_grad()
    def sample_hard(self, z: torch.Tensor, c: torch.Tensor, generator=None) -> np.ndarray:
        """Decode to a hard population in the 4*n_max feature layout.

        Presence is Bernoulli per slot and the household size is the number of
        draws that come up 1, then re-laid out as a prefix so the canonical
        (age-descending, left-packed) structure holds. Taking the *count*
        rather than the leading run keeps E[size] equal to the soft aggregate,
        which is what makes the soft/hard gap check in eval meaningful.
        """
        cfg = self.cfg
        heads = self.decode(z, c)

        def rand(t):
            return torch.rand(t.shape, generator=generator, device=t.device)

        def randn(t):
            return torch.randn(t.shape, generator=generator, device=t.device)

        draws = (rand(heads.present_logit) < heads.present_logit.sigmoid()).float()
        size = draws.sum(1, keepdim=True)
        idx = torch.arange(cfg.n_max, device=z.device).view(1, -1)
        present = (idx < size).float()

        age = heads.age
        log_inc = heads.log_inc
        if cfg.sample_continuous:
            age = age + randn(age) * self.sigma_age
            log_inc = log_inc + randn(log_inc) * self.sigma_log_inc
        age = age.clamp(0.0, cfg.age_cap / cfg.age_scale)
        if cfg.round_age:
            age = torch.round(age * cfg.age_scale) / cfg.age_scale
        log_inc = log_inc.clamp(min=0.0)

        zero_inc = (rand(heads.zero_logit) < heads.zero_logit.sigmoid()).float()
        log_inc = log_inc * (1 - zero_inc)

        # Restore the canonical order. Per-slot noise is independent, so it can
        # push slot k below slot k+1 and leave a household reading
        # "31, 27, 23, 16, 20". Every statistic here is invariant to the order
        # within a household, so this changes no number -- but the layout is
        # supposed to be age-sorted, and microdata that is not looks wrong.
        key = age * present - (1 - present)  # absent slots sort last
        order = key.argsort(dim=1, descending=True, stable=True)
        present, age, zero_inc, log_inc = (
            t.gather(1, order) for t in (present, age, zero_inc, log_inc)
        )
        x = torch.cat(
            [present, age * present, zero_inc * present, log_inc * present], dim=1
        )
        return x.cpu().numpy()

    @torch.no_grad()
    def residual_scales(self, x: torch.Tensor, c: torch.Tensor) -> tuple[float, float]:
        """Empirical residual std of the two continuous heads.

        A sanity check on the learned scales: they should agree closely, and a
        large gap means the Gaussian likelihood is misspecified.
        """
        cfg = self.cfg
        s = cfg.n_max
        present, _, zero_inc, _ = (x[:, i * s : (i + 1) * s] for i in range(4))
        age, log_inc = x[:, s : 2 * s], x[:, 3 * s : 4 * s]
        mu, _ = self.encode(x, c)
        heads = self.decode(mu, c)
        alive = present > 0
        earner = (present * (1 - zero_inc)) > 0
        return (
            float((heads.age - age)[alive].std()),
            float((heads.log_inc - log_inc)[earner].std()),
        )


# --------------------------------------------------------------------- training
def train(cfg: Config, data: HouseholdData, verbose: bool = True) -> HouseholdVAE:
    torch.manual_seed(cfg.seed)
    train_data = data.for_waves(cfg.train_waves)
    x = torch.from_numpy(train_data.features(cfg))
    c = torch.from_numpy(wave_onehot(train_data.wave, cfg.train_waves, train_data.waves))

    model = HouseholdVAE(cfg, n_cond=cfg.n_train_waves)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    n = len(x)
    if verbose:
        print(f"[vae] {n_params:,} params, {n:,} training households, beta={cfg.beta}")

    for epoch in range(cfg.epochs):
        perm = torch.randperm(n)
        last = {}
        for i in range(0, n, cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            loss, last = model.loss(x[b], c[b], cfg.beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if verbose and (epoch % 5 == 4 or epoch == 0):
            print(
                f"  epoch {epoch + 1:3d}  total {last['total']:.4f}  "
                f"present {last['present']:.4f}  age {last['age']:.5f}  "
                f"zero {last['zero_inc']:.4f}  inc {last['log_inc']:.5f}  "
                f"kl {last['kl']:.3f}  active {last['active_dims']}/{cfg.d_z}  "
                f"sig {last['sigma_age']:.3f}/{last['sigma_log_inc']:.3f}"
            )

    model.eval()
    if verbose:
        r_age, r_inc = model.residual_scales(x, c)
        sa, si = float(model.sigma_age.detach()), float(model.sigma_log_inc.detach())
        print(
            f"[vae] learned scales: sigma_age={sa:.4f} ({sa * cfg.age_scale:.2f} yr), "
            f"sigma_log_inc={si:.4f}  |  "
            f"empirical residuals: {r_age:.4f} / {r_inc:.4f}"
        )
    return model


# ------------------------------------------------------------- latent sampler
class LatentSampler:
    """Two-stage VAE fix: fit a GMM to the aggregate posterior and sample it.

    At low beta the aggregate posterior is nowhere near N(0, I), so sampling
    the prior produces off-manifold latents and garbage households.
    """

    def __init__(self, cfg: Config, model: HouseholdVAE, data: HouseholdData):
        from sklearn.mixture import GaussianMixture

        self.cfg = cfg
        train_data = data.for_waves(cfg.train_waves)
        x = torch.from_numpy(train_data.features(cfg))
        c = torch.from_numpy(wave_onehot(train_data.wave, cfg.train_waves, train_data.waves))
        with torch.no_grad():
            mu, logvar = model.encode(x, c)
            # Fit posterior *samples*, not means: that is the aggregate
            # posterior the decoder actually saw during training. Seeded
            # explicitly -- drawing these from the global RNG makes the GMM,
            # and therefore every number downstream of it, depend on whatever
            # else happened to consume randomness first.
            gen = torch.Generator().manual_seed(cfg.seed)
            noise = torch.randn(mu.shape, generator=gen)
            z = mu + noise * (0.5 * logvar).exp()
        self.gmm = GaussianMixture(
            n_components=cfg.gmm_components,
            covariance_type=cfg.gmm_covariance,
            random_state=cfg.seed,
            reg_covar=1e-4,
        ).fit(z.numpy())
        self.train_latents = z.numpy()

        # sklearn's own `sample` is far too slow to sit inside a 300-step
        # optimisation loop, and returns component-sorted draws. Cache the
        # Cholesky factors and sample directly instead: a fit stays a
        # ten-second job, which is the whole point of the design.
        cov = np.asarray(self.gmm.covariances_, dtype=np.float64)
        self.weights = torch.from_numpy(self.gmm.weights_.astype(np.float32))
        self.means = torch.from_numpy(self.gmm.means_.astype(np.float32))
        self.chol = torch.from_numpy(np.linalg.cholesky(cov).astype(np.float32))

    def sample(self, n: int, seed: int | None = None) -> torch.Tensor:
        gen = None
        if seed is not None:
            gen = torch.Generator().manual_seed(int(seed) % (2**31))
        k = torch.multinomial(self.weights, n, replacement=True, generator=gen)
        eps = torch.randn(n, self.cfg.d_z, generator=gen)
        return self.means[k] + torch.einsum("nij,nj->ni", self.chol[k], eps)


def reference_condition(cfg: Config, n: int) -> torch.Tensor:
    """Wave one-hot for generation: the most recent training wave."""
    c = torch.zeros(n, cfg.n_train_waves)
    c[:, cfg.train_waves.index(cfg.reference_wave)] = 1.0
    return c


def save(cfg: Config, model: HouseholdVAE) -> None:
    cfg.ensure_dirs()
    torch.save({"state_dict": model.state_dict(), "n_cond": model.n_cond}, cfg.checkpoint_path)


def load(cfg: Config) -> HouseholdVAE:
    blob = torch.load(cfg.checkpoint_path, map_location="cpu", weights_only=False)
    model = HouseholdVAE(cfg, n_cond=blob["n_cond"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model
