"""A concrete walk-through: 50 households, before and after fitting to targets.

Everything else in this directory reports aggregates. This prints the actual
records, so you can see what the mechanism does to individual households.

    python demo.py                 # held-out-wave targets (the real experiment)
    python demo.py --scenario      # a deliberately strong made-up target set

The trick that makes the comparison readable: the same 50 latent vectors, and
the same random draws, are decoded twice -- once through the identity and once
through the fitted g_phi. Any difference in a row is the perturbation, not
sampling noise.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

# Multi-threaded float reductions are not bitwise reproducible, and the latent
# GMM is fitted to encoder output -- so with threads on, the same command can
# hand back different households. One thread costs nothing here and makes this
# walk-through repeatable.
# (evaluate.deterministic_eval does the same thing for run.py)
torch.set_num_threads(1)

import data as data_mod
import evaluate
import vae as vae_mod
from config import Config
from perturb import fit_perturbation, generate
from stats import TARGETED, Population, hard_stats

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 300)

N_SHOW = 50


def decode_fixed(cfg, model, z, g=None, seed=0) -> Population:
    """Decode a fixed batch of latents with fixed random draws."""
    zz = g(z) if g is not None else z
    cond = vae_mod.reference_condition(cfg, len(zz))
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        x = model.sample_hard(zz, cond, generator=gen)
    return Population.from_features(x, cfg)


def household_frame(pop: Population, label: str) -> pd.DataFrame:
    """One row per household: ages and incomes slot by slot."""
    rows = []
    for i in range(len(pop.present)):
        alive = pop.present[i] > 0
        ages = pop.age[i][alive]
        incs = pop.income[i][alive]
        row = {"hh": i, "size": int(alive.sum())}
        for s in range(len(ages)):
            row[f"age{s + 1}"] = int(round(ages[s]))
            row[f"inc{s + 1}"] = int(round(incs[s]))
        row["hh_income"] = int(round(incs.sum()))
        rows.append(row)
    frame = pd.DataFrame(rows).fillna("")
    frame.insert(1, "which", label)
    return frame


def person_frame(pop: Population, label: str, n: int) -> pd.DataFrame:
    """One row per person -- this is the microdata itself."""
    rows = []
    for i in range(n):
        alive = np.where(pop.present[i] > 0)[0]
        for k, s in enumerate(alive):
            rows.append({
                "which": label, "hh": i, "person": k + 1,
                "age": int(round(pop.age[i, s])),
                "income": int(round(pop.income[i, s])),
            })
    return pd.DataFrame(rows)


def target_table(targets, truth, baseline, perturbed) -> pd.DataFrame:
    rows = []
    for k in TARGETED:
        t, b, p = targets[k], baseline[k], perturbed[k]
        rows.append({
            "target": k,
            "wanted": t,
            "baseline": b,
            "after fit": p,
            "baseline err %": 100 * (b - t) / abs(t),
            "after err %": 100 * (p - t) / abs(t),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", action="store_true",
                    help="use a made-up target set instead of the held-out wave")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(seed=args.seed)
    cfg.ensure_dirs()
    d = data_mod.build(cfg)
    model = vae_mod.load(cfg)
    sampler = vae_mod.LatentSampler(cfg, model, d)

    hold = evaluate.population_of(d.for_waves((cfg.holdout_wave,)))
    truth = hard_stats(hold)

    if args.scenario:
        targets = {
            "mean_hh_income": 60_000.0,
            "share_income_gt_12500": 0.62,
            "share_income_gt_50000": 0.16,
            "share_age_0_15": 0.14,
            "share_age_65p": 0.32,
            "mean_hh_size": 2.05,
        }
        headline = "MADE-UP SCENARIO: richer, older, slightly smaller households"
    else:
        targets = {k: truth[k] for k in TARGETED}
        headline = f"REAL EXPERIMENT: six aggregates from the held-out {cfg.holdout_wave}/" \
                   f"{str(cfg.holdout_wave + 1)[-2:]} wave"

    print("=" * 100)
    print(headline)
    print("=" * 100)
    print("\nThe six numbers g_phi is asked to hit (and nothing else):\n")
    for k, v in targets.items():
        print(f"    {k:24s} {v:12,.4f}")

    # ---- the 50 households, before -------------------------------------
    z = sampler.sample(N_SHOW, seed=1234)
    before = decode_fixed(cfg, model, z, g=None, seed=99)

    # ---- fit g_phi (on proper batches, not on these 50) -----------------
    import time

    t0 = time.time()
    g, _ = fit_perturbation(cfg, model, sampler, targets, seed=cfg.seed)
    fit_seconds = time.time() - t0

    after = decode_fixed(cfg, model, z, g=g, seed=99)

    print(f"\nFitted g_phi in {fit_seconds:.1f} seconds "
          f"({sum(p.numel() for p in g.parameters())} parameters, "
          f"{cfg.perturb_steps} steps of {cfg.perturb_batch} latents).")
    print("The fit never sees these 50 households -- it optimises against the")
    print("six aggregates over fresh batches. The 50 below are just a window on it.\n")

    # ---- aggregates on a big sample -------------------------------------
    base_big = generate(cfg, model, sampler, cfg.n_synth, seed=cfg.seed)
    pert_big = generate(cfg, model, sampler, cfg.n_synth, g=g, seed=cfg.seed)
    print("=" * 100)
    print(f"DID IT HIT THE TARGETS?  (measured on {cfg.n_synth:,} sampled households)")
    print("=" * 100)
    print(target_table(targets, truth, hard_stats(base_big), hard_stats(pert_big))
          .to_string(index=False, float_format=lambda v: f"{v:,.3f}"))

    # ---- the microdata ---------------------------------------------------
    print("\n" + "=" * 100)
    print(f"THE MICRODATA: {N_SHOW} synthetic households, person by person (first 12 shown)")
    print("=" * 100)
    pb = person_frame(before, "before", 12)
    pa = person_frame(after, "after", 12)
    # Outer join: g_phi can add or remove a person from a household, and an
    # inner join would quietly hide exactly that.
    merged = pb.merge(pa, on=["hh", "person"], how="outer",
                      suffixes=("_before", "_after")).sort_values(["hh", "person"])
    merged["note"] = np.where(
        merged.age_before.isna(), "person added",
        np.where(merged.age_after.isna(), "person removed", ""),
    )
    merged["d_income"] = merged.income_after - merged.income_before
    merged = merged[["hh", "person", "age_before", "age_after",
                     "income_before", "income_after", "d_income", "note"]]
    print(merged.to_string(index=False, na_rep="-",
                           float_format=lambda v: f"{v:,.0f}"))

    print("\n" + "=" * 100)
    print(f"ALL {N_SHOW} HOUSEHOLDS, one row each -- BEFORE the fit")
    print("=" * 100)
    hb = household_frame(before, "before")
    print(hb.drop(columns="which").to_string(index=False))

    print("\n" + "=" * 100)
    print(f"THE SAME {N_SHOW} HOUSEHOLDS -- AFTER the fit")
    print("=" * 100)
    ha = household_frame(after, "after")
    print(ha.drop(columns="which").to_string(index=False))

    # ---- what moved -------------------------------------------------------
    print("\n" + "=" * 100)
    print("WHAT MOVED, in these 50")
    print("=" * 100)
    summary = pd.DataFrame({
        "statistic": ["mean household income", "mean household size",
                      "mean person age", "persons aged 65+ (share)",
                      "persons with income > 50k (share)"],
        "before": [before.hh_income.mean(), before.hh_size.mean(),
                   before.person_age.mean(), (before.person_age >= 65).mean(),
                   (before.person_income > 50_000).mean()],
        "after": [after.hh_income.mean(), after.hh_size.mean(),
                  after.person_age.mean(), (after.person_age >= 65).mean(),
                  (after.person_income > 50_000).mean()],
    })
    print(summary.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    print("\n(50 households is far too few to read aggregates from -- the table above")
    print(" is the honest one. This is here to show the records are real households,")
    print(" not fractional people.)")

    out = cfg.report_dir / ("demo_scenario.csv" if args.scenario else "demo_holdout.csv")
    pd.concat([person_frame(before, "before", N_SHOW),
               person_frame(after, "after", N_SHOW)]).to_csv(out, index=False)
    print(f"\nFull person-level microdata for all {N_SHOW} households -> {out}")


if __name__ == "__main__":
    main()
