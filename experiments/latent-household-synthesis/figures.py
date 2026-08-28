"""Plots for the three gates. Matplotlib only, one figure per gate."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import Config
from stats import TARGETED, Population

BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"


def _finish(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"[fig] {path}")
    return path


def gate1(cfg: Config, result: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    t = result["decile_table"]
    axes[0].bar(t.decile - 0.2, t["true"], width=0.4, label="held-out truth", color=BLUE)
    axes[0].bar(t.decile + 0.2, t["recon"], width=0.4, label="reconstruction", color=ORANGE)
    axes[0].set_yscale("symlog", linthresh=100)
    axes[0].set_xlabel("person income decile (held-out wave)")
    axes[0].set_ylabel("mean income (GBP/yr)")
    axes[0].set_title("Gate 1: income round-trip by decile")
    axes[0].legend(frameon=False)

    axes[1].axhline(0, color=GREY, lw=1)
    axes[1].plot(t.decile, 100 * t.rel_error, "o-", color=ORANGE)
    axes[1].set_xlabel("person income decile")
    axes[1].set_ylabel("relative error (%)")
    axes[1].set_title(
        f"age MAE {result['age_mae_years']:.2f} yr | "
        f"top 1% error {100 * result['top1pct_rel_error']:+.1f}%"
    )
    return _finish(fig, cfg.figure_dir / "gate1_roundtrip.png")


def gate2(cfg: Config, result: dict, holdout: Population) -> Path:
    synth: Population = result["synthetic"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    bins = np.arange(0, 85, 2)
    axes[0, 0].hist(holdout.person_age, bins=bins, density=True, alpha=0.55,
                    label="held-out wave", color=BLUE)
    axes[0, 0].hist(synth.person_age, bins=bins, density=True, histtype="step",
                    lw=2, label="synthetic", color=ORANGE)
    axes[0, 0].set_title("age marginal")
    axes[0, 0].set_xlabel("years")
    axes[0, 0].legend(frameon=False)

    lb = np.linspace(0, np.log1p(400_000), 60)
    axes[0, 1].hist(np.log1p(holdout.person_income), bins=lb, density=True,
                    alpha=0.55, color=BLUE)
    axes[0, 1].hist(np.log1p(synth.person_income), bins=lb, density=True,
                    histtype="step", lw=2, color=ORANGE)
    axes[0, 1].set_title("person income marginal (log1p GBP)")
    axes[0, 1].set_xlabel("log1p(income)")

    sm = result["size_marginals"]
    axes[1, 0].bar(sm["size"] - 0.2, sm.holdout, width=0.4, color=BLUE, label="held-out wave")
    axes[1, 0].bar(sm["size"] + 0.2, sm.synthetic, width=0.4, color=ORANGE, label="synthetic")
    axes[1, 0].set_title("household size marginal")
    axes[1, 0].set_xlabel("persons")
    axes[1, 0].legend(frameon=False)

    for d, lab, col in ((result["dcr_holdout"], "held-out wave", BLUE),
                        (result["dcr_synth"], "synthetic", ORANGE)):
        xs = np.sort(d)
        axes[1, 1].plot(xs, np.linspace(0, 1, len(xs)), lw=2, label=lab, color=col)
    axes[1, 1].set_title(
        f"distance to closest training record\n"
        f"discriminator AUC {result['discriminator_auc']:.3f}"
    )
    axes[1, 1].set_xlabel("distance")
    axes[1, 1].set_ylabel("cumulative share")
    axes[1, 1].legend(frameon=False)
    return _finish(fig, cfg.figure_dir / "gate2_fidelity.png")


def gate3(cfg: Config, result) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    t = result.table

    # Paired error *levels*, not the error-reduction ratio. Where a baseline
    # is already near-exact the ratio explodes and says nothing useful; the
    # levels stay readable and are what actually matters.
    y = np.arange(len(t))
    axes[0].barh(y - 0.2, 100 * t.baseline_rel_err, height=0.4,
                 color=GREY, label="unperturbed baseline")
    axes[0].barh(y + 0.2, 100 * t.perturbed_rel_err, height=0.4,
                 color=[BLUE if k == "targeted" else ORANGE for k in t.kind],
                 label="after fitting g")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(
        [f"{n}{'' if k == 'targeted' else '  (untargeted)'}"
         for n, k in zip(t.statistic, t.kind)], fontsize=8
    )
    axes[0].invert_yaxis()
    axes[0].set_xlabel("absolute relative error vs held-out wave (%)")
    axes[0].set_title("Gate 3: targeted (blue) and untargeted (orange)")
    axes[0].legend(frameon=False, fontsize=8)

    h = result.history
    axes[1].plot(h.step, h.fit, color=BLUE, label="target fit")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("weighted squared relative error")
    ax2 = axes[1].twinx()
    ax2.plot(h.step, h.hh_income_iqr / h.hh_income_iqr.iloc[0], color=ORANGE,
             label="hh income IQR")
    ax2.plot(h.step, h.hh_size_sd / h.hh_size_sd.iloc[0], color=GREY, label="hh size sd")
    ax2.axhline(1.0, color="k", lw=0.8, ls=":")
    ax2.set_yscale("log")
    ax2.set_ylabel("decoded spread, relative to step 0")
    axes[1].set_title("fit trace and mode-seeking monitor")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    ens = result.ensemble
    names = list(TARGETED)
    norm = np.array([[ens[n].iloc[i] / result.truth[n] for n in names]
                     for i in range(len(ens))])
    axes[2].boxplot(norm, tick_labels=[n[:18] for n in names], vert=True)
    axes[2].axhline(1.0, color=GREY, lw=1, ls="--")
    axes[2].set_ylabel("decoded / held-out truth")
    axes[2].set_title(f"spread over {len(ens)} independent fits")
    axes[2].tick_params(axis="x", rotation=75, labelsize=7)
    return _finish(fig, cfg.figure_dir / "gate3_experiment.png")


def lamsweep(cfg: Config, table) -> Path:
    """What the clamps do, and what they do not do.

    Left: accuracy. Every clamp setting lands well below the unperturbed
    baseline on the untargeted statistics, and the settings are not
    distinguishable from each other -- the error bars swamp the spread.
    Right: what the clamps actually control, which is how far the perturbed
    latent cloud drifts off the manifold the decoder was trained on.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    base = table.iloc[0]
    rows = table.iloc[1:]
    unclamped = (rows.lam_identity == 0) & (rows.lam_mmd == 0)

    ax = axes[0]
    ax.errorbar(100 * rows.targeted[~unclamped], 100 * rows.untargeted[~unclamped],
                xerr=100 * rows.targeted_sd[~unclamped],
                yerr=100 * rows.untargeted_sd[~unclamped],
                fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1, alpha=0.75,
                capsize=3, zorder=3, label="clamped")
    ax.errorbar(100 * rows.targeted[unclamped], 100 * rows.untargeted[unclamped],
                xerr=100 * rows.targeted_sd[unclamped],
                yerr=100 * rows.untargeted_sd[unclamped],
                fmt="o", ms=11, color=ORANGE, ecolor=ORANGE, elinewidth=1.6,
                capsize=4, zorder=4, label="no clamp")
    ax.scatter([100 * base.targeted], [100 * base.untargeted], marker="*", s=300,
               color="k", zorder=5, label="unperturbed baseline")
    ax.axhline(100 * base.untargeted, color=GREY, lw=1, ls="--")
    ax.annotate("baseline untargeted error",
                xy=(100 * base.targeted, 100 * base.untargeted),
                xytext=(-10, 8), textcoords="offset points", fontsize=8,
                color=GREY, ha="right")
    ax.set_xlabel("mean relative error, targeted statistics (%)")
    ax.set_ylabel("mean relative error, untargeted statistics (%)")
    ax.set_title("Accuracy: every setting beats the baseline,\nand none beats another")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    for l1, marker in zip(sorted(rows.lam_identity.unique()), "os^D"):
        sub = rows[rows.lam_identity == l1].sort_values("lam_mmd")
        ax.plot(sub.lam_mmd.clip(lower=0.1), 1000 * sub.mmd, marker=marker, lw=1.4,
                label=f"lambda_identity = {l1:g}")
    ax.set_xscale("log")
    ax.set_xlabel("lambda_mmd  (0 plotted at 0.1)")
    ax.set_ylabel("final MMD^2 to the latent GMM (x1000)")
    ax.set_title("What the clamps do buy: the perturbed cloud\nstays on the decoder's manifold")
    ax.legend(frameon=False, fontsize=8)
    return _finish(fig, cfg.figure_dir / "clamp_sweep.png")


def replicates(cfg: Config, table) -> Path:
    """Gate 3 across independently trained VAEs -- the robustness check."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(table))

    for ax, kind, colour in ((axes[0], "targeted", BLUE), (axes[1], "untargeted", ORANGE)):
        ax.bar(x - 0.2, 100 * table[f"{kind}_baseline"], width=0.4,
               color=GREY, label="unperturbed baseline")
        ax.bar(x + 0.2, 100 * table[f"{kind}_perturbed"], width=0.4,
               color=colour, label="after fitting g")
        ax.set_xticks(x)
        ax.set_xticklabels(table.seed)
        ax.set_xlabel("VAE seed (independently trained)")
        ax.set_ylabel("mean relative error (%)")
        red = table[f"{kind}_reduction"]
        ax.set_title(
            f"{kind} statistics\nmean error reduction {red.mean():+.0%} "
            f"(range {red.min():+.0%} to {red.max():+.0%})"
        )
        ax.legend(frameon=False, fontsize=8)
    return _finish(fig, cfg.figure_dir / "replicates.png")
