# Results (beta=0.05, lam_identity=0.01, lam_mmd=10.0, share_mode=probit)

## Gate 1 - round-trip on the held-out wave

- age MAE **0.55 years** (gate: < 2)
- top 1% incomes recovered within **11.9%** (gate: < 15%)
- worst income-decile relative error **6.0%**
- presence accuracy 0.9992, exact household size 0.9953, zero-income accuracy 0.9953

## Gate 2 - unconditional fidelity

- discriminator AUC **0.674** (gate: < 0.75)
- DCR median synthetic 0.0113 vs held-out 0.0100 (ratio **1.13**, > 1 means no memorisation)
- total-variation distance age 0.0194, income 0.0514, size 0.0203

## Gate 3 - error reduction, targeted and untargeted

Averaged over 20 independent fits of `g_phi`. Relative
errors are against the held-out wave; `sd` columns are the spread across fits.

| statistic                   | kind       |   holdout_truth |    baseline |   perturbed_mean |   perturbed_sd |   baseline_rel_err |   perturbed_rel_err_mean |   perturbed_rel_err_sd |
|:----------------------------|:-----------|----------------:|------------:|-----------------:|---------------:|-------------------:|-------------------------:|-----------------------:|
| mean_hh_income              | targeted   |     49460       | 50210       |      49040       |     950.3      |               1.51 |                     1.68 |                   1.26 |
| share_income_gt_12500       | targeted   |         0.5898  |     0.5432  |          0.5851  |       0.004703 |               7.9  |                     0.86 |                   0.73 |
| share_income_gt_50000       | targeted   |         0.09752 |     0.1023  |          0.09843 |       0.004156 |               4.9  |                     3.96 |                   1.84 |
| share_age_0_15              | targeted   |         0.1803  |     0.1843  |          0.1796  |       0.003492 |               2.24 |                     1.63 |                   1.11 |
| share_age_65p               | targeted   |         0.2571  |     0.2449  |          0.2566  |       0.003963 |               4.74 |                     1.32 |                   0.82 |
| mean_hh_size                | targeted   |         2.124   |     2.176   |          2.146   |       0.01391  |               2.49 |                     1.18 |                   0.45 |
| p25_earner_income           | untargeted |     13050       | 10950       |      12400       |     186.3      |              16.09 |                     5    |                   1.43 |
| p75_earner_income           | untargeted |     35780       | 34530       |      34860       |     595.4      |               3.49 |                     2.57 |                   1.66 |
| share_income_gt_100000      | untargeted |         0.02174 |     0.02383 |          0.02005 |       0.001472 |               9.58 |                     8.32 |                   6.1  |
| share_single_person_hh      | untargeted |         0.3485  |     0.3298  |          0.3348  |       0.003351 |               5.36 |                     3.91 |                   0.96 |
| mean_age_top_decile_earners | untargeted |        49.02    |    48.4     |         49.68    |       0.456    |               1.27 |                     1.37 |                   0.91 |

- mean relative error, **targeted**: 3.96% -> 1.77%
- mean relative error, **untargeted**: 7.16% -> 4.24%
- untargeted statistics improved: **4/5**

<details><summary>Single representative fit</summary>

| statistic                   | kind       |   holdout_truth |    baseline |   perturbed |   baseline_rel_err |   perturbed_rel_err |   error_reduction |
|:----------------------------|:-----------|----------------:|------------:|------------:|-------------------:|--------------------:|------------------:|
| mean_hh_income              | targeted   |     49460       | 50210       | 48740       |               1.51 |                1.46 |               3.2 |
| share_income_gt_12500       | targeted   |         0.5898  |     0.5432  |     0.5803  |               7.9  |                1.61 |              79.7 |
| share_income_gt_50000       | targeted   |         0.09752 |     0.1023  |     0.09583 |               4.9  |                1.73 |              64.7 |
| share_age_0_15              | targeted   |         0.1803  |     0.1843  |     0.1799  |               2.24 |                0.21 |              90.4 |
| share_age_65p               | targeted   |         0.2571  |     0.2449  |     0.2508  |               4.74 |                2.49 |              47.6 |
| mean_hh_size                | targeted   |         2.124   |     2.176   |     2.154   |               2.49 |                1.43 |              42.5 |
| p25_earner_income           | untargeted |     13050       | 10950       | 12300       |              16.09 |                5.79 |              64   |
| p75_earner_income           | untargeted |     35780       | 34530       | 34380       |               3.49 |                3.9  |             -11.7 |
| share_income_gt_100000      | untargeted |         0.02174 |     0.02383 |     0.0191  |               9.58 |               12.17 |             -27   |
| share_single_person_hh      | untargeted |         0.3485  |     0.3298  |     0.331   |               5.36 |                5.01 |               6.6 |
| mean_age_top_decile_earners | untargeted |        49.02    |    48.4     |    48.82    |               1.27 |                0.4  |              68.3 |

</details>

## Sampling hygiene - soft vs hard aggregates

| statistic             |          soft |          hard |   rel_gap |
|:----------------------|--------------:|--------------:|----------:|
| mean_hh_income        | 48735.8       | 48740.9       |     -0.01 |
| share_income_gt_12500 |     0.58036   |     0.580349  |      0    |
| share_income_gt_50000 |     0.0961463 |     0.0958319 |      0.33 |
| share_age_0_15        |     0.17947   |     0.17989   |     -0.23 |
| share_age_65p         |     0.251174  |     0.250754  |      0.17 |
| mean_hh_size          |     2.1536    |     2.15398   |     -0.02 |

## Spread over independent perturbation fits

|                             |   coefficient_of_variation |
|:----------------------------|---------------------------:|
| mean_hh_income              |                 0.0198824  |
| share_income_gt_12500       |                 0.00824753 |
| share_income_gt_50000       |                 0.0433242  |
| share_age_0_15              |                 0.0199459  |
| share_age_65p               |                 0.0158449  |
| mean_hh_size                |                 0.00665102 |
| p25_earner_income           |                 0.0154163  |
| p75_earner_income           |                 0.017526   |
| share_income_gt_100000      |                 0.0753074  |
| share_single_person_hh      |                 0.0102661  |
| mean_age_top_decile_earners |                 0.00941611 |
