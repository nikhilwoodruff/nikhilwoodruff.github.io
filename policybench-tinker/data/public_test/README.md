# Frozen public PolicyBench test set

Copied verbatim from
[PolicyEngine/policybench](https://github.com/PolicyEngine/policybench)
at commit `c7aaffe9bc6f1cf2e0f09fc3114560576c97cf71` (MIT licence):

| file | source |
| --- | --- |
| `scenarios.csv` | `paper/snapshot/20260501/us_scenarios.csv` |
| `reference_outputs.csv` | `paper/snapshot/20260501/us_reference_outputs.csv` |
| `reference_exclusions.json` | `paper/snapshot/20260501/runs/us_full_run_20260612_policyengine_4_16_1_populace/reference_exclusions.json` |

This is the seed-42 sample of 100 households from the certified populace-US
dataset that the live leaderboard at policybench.org scores against, plus the
PolicyEngine-US reference outputs (1,984 rows; 11 are excluded from scoring by
`reference_exclusions.json`, leaving the 1,973 scored targets). The manifest
carries each household's source `household_id`, which `make_dataset.py` uses to
keep every one of them out of the training sample.
