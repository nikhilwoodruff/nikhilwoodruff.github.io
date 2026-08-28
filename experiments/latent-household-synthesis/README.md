# Latent-space household synthesis with target-fitting perturbation

A prototype that tests one mechanism and nothing else:

> encode households into a latent space, **perturb the latent cloud** so that
> decoding it hits a set of aggregate targets, and decode.

The question is not whether the synthetic households are good enough to use.
They are not. The question is whether the latent space encodes enough real
population structure that a perturbation fitted to *six* aggregates also moves
statistics it was never shown. If it does, the mechanism is worth building out.
If it does not, the honest answer is that it is target-gaming, and the idea is
dead at this scale.

Scope is deliberately narrow: **ages and incomes only**, households of up to six
people, one small VAE, one 272-parameter perturbation function. The VAE trains
in about a minute on a laptop CPU. Refitting to a new set of targets takes
**about eight seconds** — that is the property the whole design exists to
demonstrate, because it is the practical equivalent of an amortised conditional
sampler without training one.

## Result

**The core hypothesis survives.** Fitting `g_phi` to six aggregates from a
completely held-out FRS wave cuts the error on those six by about 63%, and cuts
the error on five statistics the optimiser never saw by about 33%.

Across **8 independently trained VAEs**, 10 perturbation fits each:

| | mean error reduction | sd | range | VAEs improved |
|---|---|---|---|---|
| **targeted** (6 statistics) | **+63.0%** | 6.7pp | +57.3% to +77.2% | 8 / 8 |
| **untargeted** (5 statistics) | **+32.9%** | 20.9pp | +2.9% to +68.3% | 8 / 8 |

![Replicates](results/figures/replicates.png)

The replication matters more than any single run. CPU training is not bitwise
reproducible, and two VAEs differing only by float reduction order can disagree
noticeably about the size of the untargeted effect — during development one such
draw showed the untargeted error getting slightly *worse*. Eight draws is a
small sample too, but the direction is consistent in all eight, while the
magnitude clearly is not: the untargeted reduction ranges from +3% (barely
anything) to +68%. Quote the mean with the range attached, or not at all.

All three gates pass: round-trip age MAE **0.55 years** and top-1% incomes
recovered within **11.9%**; discriminator AUC **0.65** against a target of
0.75; soft/hard aggregate gap under **0.2%** against a tolerance of 2%.

### Where the untargeted gain comes from

![Gate 3](results/figures/gate3_experiment.png)

At the level of individual statistics the picture is more mixed, and worth
stating plainly. These are the seed-0 VAE over 20 fits (`run.py gates`, full
table in `results/RESULTS.md`); targeted error falls 3.96% → 1.77% and
untargeted 7.16% → 4.24%.

| untargeted statistic | baseline | after fitting `g_phi` |
|---|---|---|
| P25 of earner income | 16.1% | **5.0%** |
| P75 of earner income | 3.5% | **2.6%** |
| share above £100k | 9.6% | **8.3%** |
| single-person household share | 5.4% | **3.9%** |
| mean age of top-decile earners | 1.27% | 1.37% |

The gain is concentrated in the income quantiles, which is where the baseline
was worst. The one statistic that goes the wrong way started within 1.3% of the
truth and has fit-to-fit spread (0.9pp) wider than the movement — that is noise,
not target-gaming, but it is not the mechanism helping either. Which statistics
fall on the wrong side varies by VAE draw: across the eight replicates, between
2 and 5 of the 5 improve.

### What the clamps do, and what they do not

The design has two clamps against off-manifold target-gaming: a penalty on
`E||g(z) - z||^2` and an MMD penalty pulling the perturbed latent cloud back
onto the GMM the decoder was trained on. Sweeping both over four orders of
magnitude, five fits per cell:

![Clamp sweep](results/figures/clamp_sweep.png)

- **Every** setting, clamps or none, beats the unperturbed baseline on the
  untargeted statistics, and no setting is distinguishable from another — the
  fit-to-fit error bars swamp the spread across the grid.
- What the clamps demonstrably buy is manifold discipline: turning the MMD term
  on drops the final MMD to the latent GMM by about **4x**, and the mean squared
  latent displacement from 2.3 to 0.8, at no measurable cost in accuracy.

So this prototype does **not** reproduce the target-gaming failure mode it was
built to detect. The most likely reason is the one the design intended: an
affine `g_phi` has 272 parameters against six targets and simply cannot reach an
off-manifold pocket. That is a clean result for the clamps but a weak test of
them — the honest conclusion is that they are cheap insurance whose necessity
this experiment could not demonstrate. Escalating to `perturb_kind="mlp"` is
where they should start to earn their keep.

The mode-seeking monitor (decoded household-income IQR and household-size
spread on a fixed latent batch, tracked through the fit) stays within 4% of its
starting value in every configuration, in both directions. No contraction.

## Seeing it on actual households

`python demo.py` samples 50 households, fits `g_phi`, and re-decodes the *same*
50 latent vectors with the *same* random draws — so any difference in a row is
the perturbation, not sampling noise. `--scenario` swaps the held-out-wave
targets for a deliberately strong made-up set, which makes the mechanism much
easier to see. Both transcripts and the person-level microdata are in
`results/demo_*`.

## Design notes

Everything below is either from the plan or a deviation forced by what the data
did. The deviations are flagged.

**Canonical layout.** Persons sorted by age descending, padded to six slots, one
`(present, age, zero_income, log_income)` block per slot — 24 dims, plus a wave
one-hot. Sorting canonicalises the set, so a plain MLP works and no equivariant
architecture is needed. Households with more than six people are dropped: 343 of
89,795, or 0.38%.

**Data.** Five FRS waves (2018/19 through 2022/23) from the
`policyengine-uk-microdata` bucket, read straight from the raw `.tab` files:
89,452 households, 193,308 persons. Adult ages come from `AGE80` (single-year
`AGE` is suppressed in the EUL, and `AGE80` top-codes at 80); child ages from
`child.tab`. Income is `INDINC` / `CHINCDV` at 52 weeks, clipped at zero. The
2022/23 wave is held out entirely and supplies both the reconstruction test and
the targets. Everything is unweighted — the FRS grossing factor is carried
through but never used, so "the population" throughout means the unweighted
sample. That keeps the train/target comparison internally consistent, and it is
the first thing to fix if this graduates.

**Deviation — Gaussian NLL, not MSE.** The plan specifies MSE heads for age and
log-income. With raw MSE those two terms are numerically tiny next to the two
Bernoulli terms, `beta * KL` wins immediately, and reconstruction never gets off
the ground: age MAE stalls around 13 years. Giving each continuous head a
learned observation scale and a proper Gaussian NLL puts every term on a nats
footing, which is what makes `beta` mean what the plan says it means. The same
learned scale is then reused as the sampling noise and as the variance in the
soft aggregates, so it earns its place three times.

**Deviation — analytic threshold shares.** The plan relaxes threshold indicators
with a temperature-annealed sigmoid. That works, but it leaves a soft/hard gap
of nearly **3%** on the income shares — over the plan's own 2% tolerance, and
in the direction that flatters the fit (the soft aggregate reports hitting the
target while the hard sample misses it). Because the decoder's heads are
Gaussian, the *exact* expectation of the same indicator is available in closed
form — `Phi((mu - log1p(t)) / sigma)` — with no temperature and nothing to
anneal. That drops the worst gap to **0.18%**. Both are implemented;
`run.py modes` prints the comparison and `share_mode="sigmoid"` restores the
plan's version.

**beta and the GMM, chosen on the gates.** `run.py sweep` scores beta on gates 1
and 2 rather than by eye. beta = 0.05 is the only value that clears gate 1 on
incomes as well as ages: at 0.2 the top 1% is recovered 46% low and the worst
income decile is off by 106%, and at 1.0 it collapses entirely. Separately, the
plan's 10-component latent GMM turned out to be the binding constraint on gate
2, not the VAE — going to 40 components moved discriminator AUC from 0.77 to
0.70 with the VAE untouched.

**Two artefacts that were not distributional errors.** Discriminator AUC started
at 0.97. Almost all of it was that FRS ages are integers while decoded ages were
continuous — a gradient-boosted tree spots that instantly, and it says nothing
about the distribution. Holding one model fixed and rounding sampled ages to
whole years (which is simply correct) took AUC from **0.97 to 0.72**. A third,
found while building `demo.py`: per-slot sampling noise could leave a household
reading "31, 27, 23, 16, 20", while every real FRS row is age-sorted. Restoring
the canonical order changes no statistic — they are all invariant to order
within a household — but removes another free signal, and took AUC to
**0.65**. The second
artefact was the top-code: `AGE80` caps at 80, so no real record exceeds it, but
the sampling noise was smearing that spike across 78-84. Capping sampled ages at
80 took AUC from **0.713 to 0.678** on the model measured at the time (0.674 in
the final run). Neither change touches the model — both just stop the
discriminator reading the decoder's arithmetic instead of its distribution.

**Sampling hygiene.** Everything reported comes from *hard* samples — Bernoulli
presence, sampled ages and incomes. Soft decoding exists only to carry
gradients. Presence is drawn per slot and the household size is the number of
draws that come up 1, then re-laid out as a prefix; taking the count rather than
the leading run keeps `E[size]` equal to the soft aggregate, which is what makes
the gap check meaningful. Children's expected incomes are handled by the
explicit zero head rather than by the continuous head.

**Reproducibility.** The latent GMM is fitted to posterior *samples*, and those
were originally drawn from the global RNG — which made the GMM, and every number
downstream of it, depend on whatever else had consumed randomness first. It is
seeded explicitly now. Similarly, the mode-seeking monitor originally scored
each step's fresh batch; with a heavy-tailed income distribution that measures
whether a few high earners landed in the draw, not what `g_phi` is doing, and it
reported a spurious 50% spread collapse. It runs on a fixed batch now.

## Known limitations

- Unweighted throughout; no FRS grossing factors.
- Ages top-code at 80, so nothing above that is modelled.
- Households of 7+ (0.38%) are dropped.
- Children's personal income is `CHINCDV` only.
- The 2020/21 and 2021/22 waves have COVID-affected fieldwork — smaller samples
  and an unweighted age profile that jumps about four years. The wave one-hot
  absorbs some of this; it is not a clean temporal trend.
- Gate 3 is a single train/target split. One held-out wave is one observation,
  and the eight replicates vary the VAE, not the split.
- CPU training is not bitwise reproducible (float reduction order under
  threading), so a single run's gate 3 number is not exactly reproducible even
  at a fixed seed. Everything downstream of training *is* explicitly seeded;
  `run.py replicate` is the answer to the part that is not.

## Layout

| file | what it does |
|---|---|
| `config.py` | every knob, in one dataclass |
| `data.py` | FRS → canonical age-sorted, padded household layout |
| `vae.py` | Model A: the household VAE and the two-stage GMM latent sampler |
| `stats.py` | the aggregate statistics, defined once, evaluated hard *and* soft |
| `perturb.py` | Model B: the perturbation function `g_phi` and the soft aggregates |
| `evaluate.py` | the three gates |
| `figures.py` | one figure per gate |
| `run.py` | CLI: `data`, `train`, `gates`, `all`, `sweep`, `lamsweep`, `modes`, `replicate` |
| `demo.py` | 50 households, before and after a fit — the concrete walk-through |

## Running it

```bash
pip install -r requirements.txt
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json

python run.py all          # data + VAE + all three gates, end to end (~5 min)
python run.py sweep        # beta sweep, scored on gates 1 and 2
python run.py lamsweep     # clamp sweep: does tightening help or hurt?
python run.py modes        # soft/hard gap for both threshold relaxations
python run.py replicate    # gate 3 across independently trained VAEs (~25 min)

python demo.py             # 50 households, before and after fitting to targets
python demo.py --scenario  # same, against a deliberately strong made-up target set
```

Artefacts land in `runs/`, which is git-ignored: it holds the raw FRS `.tab`
files, the household cache and the model checkpoints, all of which are derived
from licensed microdata and must not be committed. `results/` is a committed
snapshot of the aggregate outputs only — figures, the generated
`results/RESULTS.md`, and the sweep tables. The numbers in this README come
from those files rather than being transcribed by hand.

## What graduation looks like

Sorted-MLP → set transformer; tenure, local authority and employment fields;
a hurdle-lognormal income head; targets coming from HMRC local-authority
statistics through the registry; decoded populations flowing into PolicyEngine
so that targets can be *simulated* quantities rather than sample statistics.
None of that changes the mechanism this prototype tests, which is exactly why
the prototype came first.
