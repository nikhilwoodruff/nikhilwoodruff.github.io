# Fine-tuning a Thinking Machines model on PolicyBench

A complete pipeline for fine-tuning Thinking Machines' Inkling models (via
their [Tinker](https://thinkingmachines.ai/tinker/) LoRA training API) on
[PolicyBench](https://policybench.org), the no-tools benchmark of how well a
language model can compute a US household's 2026 taxes and benefits.

The three stages are:

| stage | script | what it does |
| --- | --- | --- |
| data | `make_dataset.py` | samples fresh households from the same certified populace-US dataset the benchmark uses, labels them with PolicyEngine-US, and writes them as PolicyBench prompts + JSON answers |
| train | `train.py` | LoRA supervised fine-tuning of `thinkingmachines/Inkling-Small` (or `thinkingmachines/Inkling`) on Tinker |
| eval | `evaluate.py` | samples the fine-tuned model on the 100 public test households and scores it with PolicyBench's own household-impact-weighted scorer |

Every prompt, parser and score comes from the `policybench` package itself, so
the numbers printed by `evaluate.py` are the leaderboard's definition, not an
approximation.

## Can this reach 100%?

Not honestly, and the pipeline is deliberately built so it cannot cheat.

* The public test set is 100 households whose source ids are in
  `data/public_test/scenarios.csv`. `make_dataset.py` removes those households
  from the sampling pool and asserts none leaked, so the model never sees a
  test household or its answers. The only way to guarantee 100% on a fixed
  public test set is to train on it, which would be contamination, and
  PolicyBench also keeps a private split for exactly that reason.
* The headline metric credits an answer only if it is within 1% of
  PolicyEngine's value (within $1 when the reference is $0), on all 1,973
  scored targets: federal and state tax, refundable credits, payroll and
  self-employment tax, SNAP, SSI, TANF, and per-person Medicaid, CHIP, WIC,
  Medicare, Head Start and school-meal eligibility. That is a full rules
  engine's worth of arithmetic done in one shot with no tools. Supervised
  fine-tuning on thousands of PolicyEngine-labelled households moves a model a
  long way up the leaderboard, but a 1% tolerance on every dollar figure for
  every household is a bar no no-tools model has come close to.

What the pipeline does give you is a measured, uncontaminated result, plus the
scaffolding to push further (more data, the larger Inkling, or an RL stage
that uses PolicyEngine as the reward; see "Going further").

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export TINKER_API_KEY=...      # from the Tinker console
```

`policyengine-us` is pinned to the version PolicyBench's own lockfile uses.
Recomputing the frozen public references with it reproduces 1,981 of the
1,984 rows; the leaderboard's `reference_outputs.csv` is used verbatim for
scoring so the three drifted rows do not affect the reported numbers.

## 1. Build the training set

```bash
# ~2.5 GB RAM: carve an 8,000-household random subset of populace-US, then
# sample 2,000 training households from it.
python make_dataset.py --n 2000 --seed 1000 --subset-households 8000

# ~16 GB RAM: sample straight from the full dataset, as PolicyBench does.
python make_dataset.py --n 2000 --seed 1000
```

Both modes download the certified populace-US file from Hugging Face on first
use (about 350 MB, public), sample households with the population weights
PolicyBench uses, compute all 18 headline outputs with PolicyEngine-US, and
write to `data/train/`:

* `train.jsonl`: one `{"messages": [user, assistant]}` line per household in
  tinker-cookbook's conversation format. The user turn is the exact PolicyBench
  prompt (JSON answer contract). The assistant turn is the JSON object the
  benchmark asks for, with every value taken from PolicyEngine and a one-line
  explanation ending in the mandatory `value = X`.
* `scenarios.csv` and `reference_outputs.csv` in PolicyBench's layouts.

Rendered with the Inkling renderer an example is about 2,500 tokens (max seen
about 4,900), of which about 1,050 are trained on. In subset mode the 2,000
household default takes about 75 seconds after the one-off download, and the
sample covers all 51 states with a joint/single/head-of-household mix of
roughly 50/42/8 and 29% of households with children.

## 2. Fine-tune on Tinker

```bash
python train.py --data data/train/train.jsonl --epochs 2 --lora-rank 32
# larger model, same command:
python train.py --base-model thinkingmachines/Inkling --epochs 2
```

`train.py --dry-run` renders the dataset locally and prints token statistics
without touching the API. The real run uses tinker-cookbook's supervised loop
(batched `forward_backward` + `optim_step`, linear LR decay, held-out NLL every
25 steps, checkpoints every 25 steps) and finishes by writing the sampler
checkpoint path to `runs/<run>/sampler_path.txt`.

Defaults: LoRA rank 32, learning rate 1e-4, batch size 32, 2 epochs, 50
held-out examples, `max_length` 16,384. Two epochs over 2,000 examples is
about 125 steps and roughly 10M training tokens.

## 3. Evaluate on the public test set

```bash
python evaluate.py --sampler-path "$(cat runs/<run>/sampler_path.txt)"
python evaluate.py --base-only          # the untuned model, for comparison
python evaluate.py --oracle             # feeds the reference back in: scores 1.0
```

Each household gets one greedy sample of PolicyBench's prompt, PolicyBench's
JSON parser extracts the numbers, and `policybench.analysis` computes the
household-impact-weighted exact-match and within-1% rates that rank the
leaderboard. Artifacts under `results/<run>/`:

* `predictions.csv` in PolicyBench's column layout, so `policybench analyze`
  can also consume it
* `scores.json`, `per_output.csv` (accuracy by output, worst first), and
  `misses.csv` (every scored target that missed, with reference and prediction)
* `responses.jsonl` with raw model text and any sampling errors

## Going further

* **More data.** `--n` is the only knob; 10,000 households is about an hour of
  PolicyEngine time in subset mode.
* **The larger model.** `--base-model thinkingmachines/Inkling` in `train.py`
  and `evaluate.py`.
* **Reasoning traces.** The targets here are answers only, so the model learns
  to pattern-match rules rather than derive them. Distilling step-by-step
  worked answers from a strong model (verified against the PolicyEngine
  value) into the `explanation` fields is the next-most-valuable change.
* **RL against PolicyEngine.** Tinker supports RL, and PolicyEngine is a
  perfect reward: sample answers, score each output with
  `common.score_predictions`, and optimise. `common.build_conversation` and
  `common.parse_answer` are the pieces to reuse.

## Layout

```
common.py             prompt/target contract and PolicyBench scorer wrappers
make_dataset.py       training data from populace-US + PolicyEngine-US
train.py              Tinker LoRA SFT
evaluate.py           public-test evaluation and scoring
data/public_test/     frozen public test set copied from PolicyEngine/policybench
```
