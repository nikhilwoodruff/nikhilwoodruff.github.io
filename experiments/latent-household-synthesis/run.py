"""Entry point. ``python run.py all`` runs the whole experiment end to end.

    python run.py data                 build the canonical household arrays
    python run.py train --beta 0.2     fit the VAE
    python run.py gates                run gates 1-3 with figures
    python run.py all                  data + train + gates
    python run.py sweep                beta sweep, gates 1 and 2 per beta
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data as data_mod
import evaluate
import figures
import vae as vae_mod
from config import Config
from perturb import fit_perturbation, generate, soft_aggregates
from stats import TARGETED, UNTARGETED, hard_stats

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)


def _cfg_from_args(args) -> Config:
    kwargs = {
        k: v
        for k, v in vars(args).items()
        if v is not None and k in Config.__dataclass_fields__
    }
    return Config(**kwargs)


def _banner(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def cmd_data(cfg: Config, args) -> None:
    d = data_mod.build(cfg, force=args.force)
    print(data_mod.summarise(d).to_string(index=False))


def cmd_train(cfg: Config, args) -> None:
    d = data_mod.build(cfg)
    model = vae_mod.train(cfg, d)
    vae_mod.save(cfg, model)
    print(f"[vae] saved -> {cfg.checkpoint_path}")


def _load(cfg: Config):
    d = data_mod.build(cfg)
    if not cfg.checkpoint_path.exists():
        model = vae_mod.train(cfg, d)
        vae_mod.save(cfg, model)
    else:
        model = vae_mod.load(cfg)
    sampler = vae_mod.LatentSampler(cfg, model, d)
    return d, model, sampler


def cmd_gates(cfg: Config, args) -> None:
    cfg.ensure_dirs()
    d, model, sampler = _load(cfg)

    _banner("GATE 1 - round-trip on the held-out wave")
    g1 = evaluate.gate1_roundtrip(cfg, model, d)
    print(g1["decile_table"].to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    for k in ("age_mae_years", "age_rmse_years", "presence_accuracy", "size_exact_match",
              "zero_income_accuracy", "log_income_mae", "top1pct_true", "top1pct_recon",
              "top1pct_rel_error"):
        print(f"  {k:24s} {g1[k]:,.4f}")
    print(f"  passes: {g1['passes']}")
    figures.gate1(cfg, g1)

    _banner("GATE 2 - unconditional fidelity")
    g2 = evaluate.gate2_fidelity(cfg, model, sampler, d, seed=cfg.seed)
    for key in ("age_marginals", "income_marginals", "size_marginals", "joints"):
        print(f"\n{key}:")
        print(g2[key].to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(
        f"\n  discriminator AUC      {g2['discriminator_auc']:.4f}  (want < 0.75)"
        f"\n  DCR median synthetic   {g2['dcr_synth_median']:.4f}"
        f"\n  DCR median held-out    {g2['dcr_holdout_median']:.4f}"
        f"\n  DCR ratio              {g2['dcr_ratio']:.3f}  (want >= ~1)"
        f"\n  TV distance age/income/size  "
        f"{g2['tv_age']:.4f} / {g2['tv_income']:.4f} / {g2['tv_size']:.4f}"
        f"\n  passes: {g2['passes']}"
    )
    figures.gate2(cfg, g2, evaluate.population_of(d.for_waves((cfg.holdout_wave,))))

    _banner("GATE 3 - fit to held-out aggregates, score the untargeted ones")
    g3 = evaluate.gate3_experiment(cfg, model, sampler, d, verbose=True)
    fmt = lambda v: f"{v:,.4f}"
    print(g3.table.to_string(index=False, float_format=fmt))
    tgt = g3.table[g3.table.kind == "targeted"]
    unt = g3.table[g3.table.kind == "untargeted"]
    print(
        f"\n  mean relative error, targeted:   "
        f"baseline {tgt.baseline_rel_err.mean():.4f} -> perturbed {tgt.perturbed_rel_err.mean():.4f}"
        f"\n  mean relative error, untargeted: "
        f"baseline {unt.baseline_rel_err.mean():.4f} -> perturbed {unt.perturbed_rel_err.mean():.4f}"
        f"\n  untargeted statistics improved:  "
        f"{int((unt.error_reduction > 0).sum())}/{len(unt)}"
    )
    print("\nsoft vs hard aggregates (sampling-hygiene check):")
    print(g3.soft_hard_gap.to_string(index=False, float_format=fmt))
    ens_t = g3.ensemble_table[g3.ensemble_table.kind == "targeted"]
    ens_u = g3.ensemble_table[g3.ensemble_table.kind == "untargeted"]
    print("\nerror table averaged over independent fits (the robust headline):")
    print(g3.ensemble_table.to_string(index=False, float_format=fmt))
    print(
        f"\n  mean relative error over {cfg.ensemble_size} fits, targeted:   "
        f"baseline {ens_t.baseline_rel_err.mean():.4f} -> "
        f"perturbed {ens_t.perturbed_rel_err_mean.mean():.4f}"
        f"\n  mean relative error over {cfg.ensemble_size} fits, untargeted: "
        f"baseline {ens_u.baseline_rel_err.mean():.4f} -> "
        f"perturbed {ens_u.perturbed_rel_err_mean.mean():.4f}"
        f"\n  untargeted statistics improved on average:  "
        f"{int((ens_u.perturbed_rel_err_mean < ens_u.baseline_rel_err).sum())}/{len(ens_u)}"
    )
    print("\nensemble spread over independent fits (coefficient of variation):")
    cv = (g3.ensemble[list(TARGETED) + list(UNTARGETED)].std()
          / g3.ensemble[list(TARGETED) + list(UNTARGETED)].mean())
    print(cv.to_string(float_format=lambda v: f"{v:.4f}"))
    figures.gate3(cfg, g3)

    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    g3.table.to_csv(cfg.report_dir / "gate3_error_table.csv", index=False)
    g3.ensemble.to_csv(cfg.report_dir / "gate3_ensemble.csv", index=False)
    g3.ensemble_table.to_csv(cfg.report_dir / "gate3_ensemble_table.csv", index=False)
    g3.history.to_csv(cfg.report_dir / "gate3_fit_history.csv", index=False)
    g1["decile_table"].to_csv(cfg.report_dir / "gate1_deciles.csv", index=False)
    summary = {
        "config": json.loads(cfg.to_json()),
        "gate1": {k: v for k, v in g1.items() if isinstance(v, (int, float, bool, dict))},
        "gate2": {k: v for k, v in g2.items() if isinstance(v, (int, float, bool, dict))},
        "gate3": {
            "targeted_rel_err_baseline": float(tgt.baseline_rel_err.mean()),
            "targeted_rel_err_perturbed": float(tgt.perturbed_rel_err.mean()),
            "untargeted_rel_err_baseline": float(unt.baseline_rel_err.mean()),
            "untargeted_rel_err_perturbed": float(unt.perturbed_rel_err.mean()),
            "untargeted_improved": int((unt.error_reduction > 0).sum()),
            "untargeted_total": int(len(unt)),
        },
    }
    (cfg.report_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _write_results_markdown(cfg, g1, g2, g3, tgt, unt)
    print(f"\n[run] wrote {cfg.report_dir}/summary.json and RESULTS.md")


def _write_results_markdown(cfg, g1, g2, g3, tgt, unt) -> None:
    """Emit the numbers as markdown so the writeup never transcribes by hand."""
    ens_t = g3.ensemble_table[g3.ensemble_table.kind == "targeted"]
    ens_u = g3.ensemble_table[g3.ensemble_table.kind == "untargeted"]
    e = g3.ensemble_table.copy()
    for c in ("holdout_truth", "baseline", "perturbed_mean", "perturbed_sd"):
        e[c] = e[c].map(lambda v: f"{v:,.4g}")
    for c in ("baseline_rel_err", "perturbed_rel_err_mean", "perturbed_rel_err_sd"):
        e[c] = (100 * e[c].astype(float)).round(2)
    t = g3.table.copy()
    t["error_reduction"] = (100 * t.error_reduction).round(1)
    for c in ("holdout_truth", "baseline", "perturbed"):
        t[c] = t[c].map(lambda v: f"{v:,.4g}")
    for c in ("baseline_rel_err", "perturbed_rel_err"):
        t[c] = (100 * t[c].astype(float)).round(2)
    lines = [
        f"# Results (beta={cfg.beta}, lam_identity={cfg.lam_identity}, "
        f"lam_mmd={cfg.lam_mmd}, share_mode={cfg.share_mode})",
        "",
        "## Gate 1 - round-trip on the held-out wave",
        "",
        f"- age MAE **{g1['age_mae_years']:.2f} years** (gate: < 2)",
        f"- top 1% incomes recovered within **{100 * abs(g1['top1pct_rel_error']):.1f}%** "
        f"(gate: < 15%)",
        f"- worst income-decile relative error **"
        f"{100 * g1['passes']['decile_max_rel_error']:.1f}%**",
        f"- presence accuracy {g1['presence_accuracy']:.4f}, exact household size "
        f"{g1['size_exact_match']:.4f}, zero-income accuracy "
        f"{g1['zero_income_accuracy']:.4f}",
        "",
        "## Gate 2 - unconditional fidelity",
        "",
        f"- discriminator AUC **{g2['discriminator_auc']:.3f}** (gate: < 0.75)",
        f"- DCR median synthetic {g2['dcr_synth_median']:.4f} vs held-out "
        f"{g2['dcr_holdout_median']:.4f} (ratio **{g2['dcr_ratio']:.2f}**, "
        f"> 1 means no memorisation)",
        f"- total-variation distance age {g2['tv_age']:.4f}, income "
        f"{g2['tv_income']:.4f}, size {g2['tv_size']:.4f}",
        "",
        "## Gate 3 - error reduction, targeted and untargeted",
        "",
        f"Averaged over {cfg.ensemble_size} independent fits of `g_phi`. Relative",
        "errors are against the held-out wave; `sd` columns are the spread across fits.",
        "",
        e.to_markdown(index=False),
        "",
        f"- mean relative error, **targeted**: "
        f"{100 * ens_t.baseline_rel_err.mean():.2f}% -> "
        f"{100 * ens_t.perturbed_rel_err_mean.mean():.2f}%",
        f"- mean relative error, **untargeted**: "
        f"{100 * ens_u.baseline_rel_err.mean():.2f}% -> "
        f"{100 * ens_u.perturbed_rel_err_mean.mean():.2f}%",
        f"- untargeted statistics improved: "
        f"**{int((ens_u.perturbed_rel_err_mean < ens_u.baseline_rel_err).sum())}"
        f"/{len(ens_u)}**",
        "",
        "<details><summary>Single representative fit</summary>",
        "",
        t.to_markdown(index=False),
        "",
        "</details>",
        "",
        "## Sampling hygiene - soft vs hard aggregates",
        "",
        g3.soft_hard_gap.assign(
            rel_gap=lambda f: (100 * f.rel_gap).round(2)
        ).to_markdown(index=False),
        "",
        "## Spread over independent perturbation fits",
        "",
        (g3.ensemble[list(TARGETED) + list(UNTARGETED)].std()
         / g3.ensemble[list(TARGETED) + list(UNTARGETED)].mean()
         ).rename("coefficient_of_variation").to_frame().to_markdown(),
        "",
    ]
    (cfg.report_dir / "RESULTS.md").write_text("\n".join(lines))


def cmd_sweep(cfg: Config, args) -> None:
    rows = []
    for beta in args.betas:
        c = cfg.replace(beta=beta)
        c.ensure_dirs()
        _banner(f"beta = {beta}")
        d, model, sampler = _load(c)
        g1 = evaluate.gate1_roundtrip(c, model, d)
        g2 = evaluate.gate2_fidelity(c, model, sampler, d, seed=c.seed)
        rows.append(
            {
                "beta": beta,
                "age_mae_years": g1["age_mae_years"],
                "top1pct_rel_error": g1["top1pct_rel_error"],
                "decile_max_rel_error": g1["passes"]["decile_max_rel_error"],
                "discriminator_auc": g2["discriminator_auc"],
                "dcr_ratio": g2["dcr_ratio"],
                "tv_age": g2["tv_age"],
                "tv_income": g2["tv_income"],
                "tv_size": g2["tv_size"],
            }
        )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    table = pd.DataFrame(rows)
    cfg.report_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.report_dir / "beta_sweep.csv", index=False)
    _banner("beta sweep - pick with the gates, not by eye")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))


def cmd_lamsweep(cfg: Config, args) -> None:
    """How hard should the two clamps bind?

    The interesting column is `untargeted`: if loosening the clamps improves
    the targeted fit while making the untargeted statistics worse, the
    perturbation is gaming the targets rather than moving the population.
    """
    d, model, sampler = _load(cfg)
    hold = evaluate.population_of(d.for_waves((cfg.holdout_wave,)))
    truth = hard_stats(hold)
    targets = {k: truth[k] for k in TARGETED}
    base = hard_stats(generate(cfg, model, sampler, cfg.n_synth, seed=cfg.seed))

    def rel(st, keys):
        return float(np.mean([abs(st[k] - truth[k]) / abs(truth[k]) for k in keys]))

    rows = [{"lam_identity": np.nan, "lam_mmd": np.nan,
             "targeted": rel(base, TARGETED), "untargeted": rel(base, UNTARGETED),
             "identity": 0.0, "mmd": np.nan, "income_iqr_ratio": 1.0,
             "size_sd_ratio": 1.0, "targeted_sd": 0.0, "untargeted_sd": 0.0}]
    # Each cell is averaged over several fits. A single fit's untargeted score
    # moves by about as much as the whole grid spans, so one fit per cell
    # cannot distinguish the settings from each other.
    for l1 in args.lam_identity_grid:
        for l2 in args.lam_mmd_grid:
            c = cfg.replace(lam_identity=l1, lam_mmd=l2)
            per_seed = []
            for k in range(args.lamsweep_seeds):
                g, hist = fit_perturbation(c, model, sampler, targets, seed=2000 + k)
                p = hard_stats(generate(c, model, sampler, 20_000, g=g, seed=2000 + k))
                h = hist.to_frame()
                per_seed.append({
                    "targeted": rel(p, TARGETED), "untargeted": rel(p, UNTARGETED),
                    "identity": h.identity.iloc[-1], "mmd": h.mmd.iloc[-1],
                    "income_iqr_ratio": h.hh_income_iqr.iloc[-1] / h.hh_income_iqr.iloc[0],
                    "size_sd_ratio": h.hh_size_sd.iloc[-1] / h.hh_size_sd.iloc[0],
                })
            f = pd.DataFrame(per_seed)
            rows.append({
                "lam_identity": l1, "lam_mmd": l2,
                **f.mean().to_dict(),
                "targeted_sd": f.targeted.std(), "untargeted_sd": f.untargeted.std(),
            })
    table = pd.DataFrame(rows)
    table.to_csv(cfg.report_dir / "lambda_sweep.csv", index=False)
    figures.lamsweep(cfg, table)
    _banner("clamp sweep - row 1 is the unperturbed baseline")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))


def cmd_modes(cfg: Config, args) -> None:
    """Soft/hard gap for both threshold relaxations.

    Soft decoding exists only to carry gradients; if the soft aggregate the
    optimiser sees drifts from the hard aggregate we report, the fit is
    chasing a number that does not exist.
    """
    d, model, sampler = _load(cfg)
    hold = evaluate.population_of(d.for_waves((cfg.holdout_wave,)))
    truth = hard_stats(hold)
    targets = {k: truth[k] for k in TARGETED}
    rows = []
    for mode in ("sigmoid", "probit"):
        c = cfg.replace(share_mode=mode)
        g, _ = fit_perturbation(c, model, sampler, targets, seed=cfg.seed)
        hard = hard_stats(generate(c, model, sampler, cfg.n_synth, g=g, seed=cfg.seed))
        soft = soft_aggregates(c, model, sampler, cfg.n_synth, g=g, seed=cfg.seed)
        for k in TARGETED:
            rows.append({"share_mode": mode, "statistic": k, "target": targets[k],
                         "soft": soft[k], "hard": hard[k],
                         "soft_hard_gap": (soft[k] - hard[k]) / abs(hard[k]),
                         "hard_vs_target": (hard[k] - targets[k]) / abs(targets[k])})
    table = pd.DataFrame(rows)
    table.to_csv(cfg.report_dir / "share_mode_comparison.csv", index=False)
    _banner("soft vs hard aggregates by threshold relaxation")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print("\nmax |soft/hard gap| by mode (want < ~2%):")
    print(table.groupby("share_mode").soft_hard_gap.apply(lambda s: s.abs().max()).to_string())


def cmd_replicate(cfg: Config, args) -> None:
    """Gate 3, repeated across independently trained VAEs.

    One VAE is one observation. CPU training is not bitwise reproducible, and
    two VAEs that differ only by float reduction order can disagree about
    whether the untargeted statistics improve at all -- so a single run's
    gate 3 number says much less than it looks like it says.
    """
    rows = []
    for k in range(args.replicates):
        c = cfg.replace(seed=k, ensemble_size=args.replicate_fits, n_synth=20_000)
        c.ensure_dirs()
        _banner(f"replicate {k + 1}/{args.replicates}  (seed {k})")
        d, model, sampler = _load(c)   # training stays multi-threaded on purpose
        with evaluate.deterministic_eval():
            g3 = evaluate.gate3_experiment(c, model, sampler, d, verbose=False)
        e = g3.ensemble_table
        t, u = e[e.kind == "targeted"], e[e.kind == "untargeted"]
        rows.append({
            "seed": k,
            "targeted_baseline": t.baseline_rel_err.mean(),
            "targeted_perturbed": t.perturbed_rel_err_mean.mean(),
            "untargeted_baseline": u.baseline_rel_err.mean(),
            "untargeted_perturbed": u.perturbed_rel_err_mean.mean(),
            "untargeted_improved": int(
                (u.perturbed_rel_err_mean < u.baseline_rel_err).sum()
            ),
        })
        print(pd.DataFrame(rows[-1:]).to_string(index=False,
                                                float_format=lambda v: f"{v:,.4f}"))
    table = pd.DataFrame(rows)
    table["targeted_reduction"] = 1 - table.targeted_perturbed / table.targeted_baseline
    table["untargeted_reduction"] = 1 - table.untargeted_perturbed / table.untargeted_baseline
    table.to_csv(cfg.report_dir / "replicates.csv", index=False)
    _banner("gate 3 across independently trained VAEs")
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))
    print(
        f"\n  targeted error reduction:   mean {table.targeted_reduction.mean():+.1%}"
        f"  (sd {table.targeted_reduction.std():.1%}, "
        f"min {table.targeted_reduction.min():+.1%}, "
        f"max {table.targeted_reduction.max():+.1%})"
        f"\n  untargeted error reduction: mean {table.untargeted_reduction.mean():+.1%}"
        f"  (sd {table.untargeted_reduction.std():.1%}, "
        f"min {table.untargeted_reduction.min():+.1%}, "
        f"max {table.untargeted_reduction.max():+.1%})"
        f"\n  VAEs where untargeted error fell: "
        f"{int((table.untargeted_reduction > 0).sum())}/{len(table)}"
    )
    figures.replicates(cfg, table)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "command",
        choices=["data", "train", "gates", "all", "sweep", "lamsweep", "modes",
                 "replicate"],
    )
    p.add_argument("--force", action="store_true", help="rebuild the data cache")
    p.add_argument("--beta", type=float)
    p.add_argument("--epochs", type=int)
    p.add_argument("--d_z", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--n_synth", type=int)
    p.add_argument("--holdout_wave", type=int)
    p.add_argument("--perturb_kind", choices=["affine", "mlp"])
    p.add_argument("--share_mode", choices=["sigmoid", "probit"])
    p.add_argument("--lam_identity", type=float)
    p.add_argument("--lam_mmd", type=float)
    p.add_argument("--ensemble_size", type=int)
    p.add_argument("--betas", type=float, nargs="+", default=[0.05, 0.2, 1.0])
    p.add_argument("--lam_identity_grid", type=float, nargs="+",
                   default=[0.0, 0.01, 0.1, 1.0])
    p.add_argument("--lam_mmd_grid", type=float, nargs="+", default=[0.0, 1.0, 10.0, 100.0])
    p.add_argument("--lamsweep_seeds", type=int, default=5,
                   help="fits averaged per clamp setting")
    p.add_argument("--replicates", type=int, default=8,
                   help="independently trained VAEs for `replicate`")
    p.add_argument("--replicate_fits", type=int, default=10,
                   help="perturbation fits per replicate VAE")
    args = p.parse_args(argv)

    cfg = _cfg_from_args(args)
    cfg.ensure_dirs()

    # Commands that publish numbers run single-threaded, so re-running one gives
    # the same answer. `replicate` is excluded on purpose: it varies the VAE,
    # and multi-threaded training is what makes each replicate a fresh draw.
    determinism = (
        contextlib.nullcontext()
        if args.command == "replicate"
        else evaluate.deterministic_eval()
    )
    with determinism:
        _dispatch(cfg, args)
    return 0


def _dispatch(cfg: Config, args) -> None:
    if args.command == "data":
        cmd_data(cfg, args)
    elif args.command == "train":
        cmd_train(cfg, args)
    elif args.command == "gates":
        cmd_gates(cfg, args)
    elif args.command == "all":
        cmd_data(cfg, args)
        cmd_train(cfg, args)
        cmd_gates(cfg, args)
    elif args.command == "sweep":
        cmd_sweep(cfg, args)
    elif args.command == "lamsweep":
        cmd_lamsweep(cfg, args)
    elif args.command == "modes":
        cmd_modes(cfg, args)
    elif args.command == "replicate":
        cmd_replicate(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
