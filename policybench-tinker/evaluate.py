"""Evaluate a (fine-tuned) Tinker model on the public PolicyBench test set.

    python evaluate.py --sampler-path tinker://.../final   # fine-tuned weights
    python evaluate.py --base-only                          # untuned base model
    python evaluate.py --oracle                             # scorer sanity check
    python evaluate.py --rescore results/<run>/predictions.csv

Each of the 100 public households gets PolicyBench's exact prompt (JSON
contract), one greedy sample, PolicyBench's own answer parser, and the
canonical household-impact-weighted scorer (`policybench.analysis`). Writes
predictions.csv (PolicyBench column layout), responses.jsonl, per_output.csv,
misses.csv, and scores.json under --out.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from common import (
    build_prompt,
    load_public_test,
    parse_answer,
    scenario_variables,
    score_predictions,
    scored_reference,
    summarize_scores,
)


def oracle_predictions(test, model_name: str) -> pd.DataFrame:
    reference = scored_reference(test)
    return pd.DataFrame(
        {
            "model": model_name,
            "scenario_id": reference["scenario_id"],
            "variable": reference["variable"],
            "prediction": reference["value"],
        }
    )


async def sample_all(
    test, args, model_name: str
) -> tuple[pd.DataFrame, list[dict]]:
    import tinker
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer, get_text_content
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer_name = args.renderer or model_info.get_recommended_renderer_name(
        args.base_model
    )
    tokenizer = get_tokenizer(args.base_model)
    renderer = get_renderer(renderer_name, tokenizer)
    service = tinker.ServiceClient()
    if args.sampler_path:
        sampler = service.create_sampling_client(model_path=args.sampler_path)
    else:
        sampler = service.create_sampling_client(base_model=args.base_model)
    params = tinker.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        stop=renderer.get_stop_sequences(),
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    scenarios = test["scenarios"][: args.limit] if args.limit else test["scenarios"]

    async def run_one(scenario):
        variables = scenario_variables(scenario)
        messages = [{"role": "user", "content": build_prompt(scenario, variables)}]
        prompt_kwargs = {}
        if renderer_name == "tml_v0" and args.effort is not None:
            prompt_kwargs["effort"] = args.effort
        prompt = renderer.build_generation_prompt(messages, **prompt_kwargs)
        started = time.perf_counter()
        error = None
        text = None
        async with semaphore:
            try:
                result = await sampler.sample_async(
                    prompt=prompt, num_samples=1, sampling_params=params
                )
                sequence = result.sequences[0]
                message, termination = renderer.parse_response(sequence.tokens)
                text = get_text_content(message)
                if str(termination).lower().endswith("malformed"):
                    error = "truncated or malformed response"
            except Exception as exc:  # keep going; the row scores 0
                error = f"{type(exc).__name__}: {exc}"
        predictions = parse_answer(text, variables)
        return {
            "scenario_id": scenario.id,
            "variables": variables,
            "predictions": predictions,
            "raw_response": text,
            "error": error,
            "elapsed_seconds": time.perf_counter() - started,
        }

    results = await asyncio.gather(*(run_one(s) for s in scenarios))
    rows = []
    for result in results:
        for variable in result["variables"]:
            rows.append(
                {
                    "model": model_name,
                    "scenario_id": result["scenario_id"],
                    "variable": variable,
                    "prediction": result["predictions"].get(variable),
                    "raw_response": result["raw_response"],
                    "error": result["error"],
                    "elapsed_seconds": result["elapsed_seconds"],
                }
            )
    return pd.DataFrame(rows), results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler-path", default=None, help="tinker:// sampler weights")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-Small")
    parser.add_argument("--base-only", action="store_true", help="evaluate base model")
    parser.add_argument("--renderer", default=None)
    parser.add_argument("--effort", type=float, default=None, help="Inkling thinking effort")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="first N households only")
    parser.add_argument("--model-name", default=None, help="label in predictions.csv")
    parser.add_argument("--out", default=None)
    parser.add_argument("--oracle", action="store_true", help="score the reference itself")
    parser.add_argument("--rescore", default=None, help="score an existing predictions.csv")
    args = parser.parse_args()

    test = load_public_test()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.rescore:
        predictions = pd.read_csv(args.rescore)
        model_name = str(predictions["model"].iloc[0])
        out = Path(args.out or Path(args.rescore).parent)
        responses = None
    elif args.oracle:
        model_name = args.model_name or "policyengine-reference"
        predictions = oracle_predictions(test, model_name)
        out = Path(args.out or f"results/oracle-{stamp}")
        responses = None
    else:
        if not args.sampler_path and not args.base_only:
            sys.exit("pass --sampler-path tinker://... or --base-only")
        if not os.environ.get("TINKER_API_KEY"):
            sys.exit("TINKER_API_KEY is not set")
        model_name = args.model_name or (
            f"{args.base_model.split('/')[-1].lower()}"
            + ("-policybench-sft" if args.sampler_path else "-base")
        )
        out = Path(args.out or f"results/{model_name}-{stamp}")
        predictions, responses = asyncio.run(sample_all(test, args, model_name))

    out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    if responses is not None:
        with open(out / "responses.jsonl", "w") as handle:
            for result in responses:
                handle.write(json.dumps(result) + "\n")
        errors = [r["error"] for r in responses if r["error"]]
        print(f"{len(responses)} households sampled, {len(errors)} with errors")

    scores = score_predictions(predictions, test)
    scores["per_output"].to_csv(out / "per_output.csv")
    scores["misses"].to_csv(out / "misses.csv", index=False)
    summary = {
        "model": model_name,
        "sampler_path": args.sampler_path,
        "base_model": args.base_model,
        **{
            k: (float(v) if hasattr(v, "__float__") else v)
            for k, v in scores["weighted"].iloc[0].to_dict().items()
        },
        "targets_scored": scores["targets_scored"],
        "targets_exact": scores["targets_exact"],
        "targets_within_1pct": scores["targets_within_1pct"],
        "missing_predictions": scores["missing_predictions"],
    }
    (out / "scores.json").write_text(json.dumps(summary, indent=2))
    print(summarize_scores(scores))
    print("\nper output (lowest first):")
    print(scores["per_output"].to_string())
    print(f"\nartifacts in {out}")


if __name__ == "__main__":
    main()
