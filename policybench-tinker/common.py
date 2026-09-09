"""Shared helpers: the PolicyBench prompt/answer contract and its scorer.

Everything here reuses the `policybench` package so the training targets and
the local score are produced by the same code that produces the public
leaderboard (prompt builder, JSON answer parser, household-impact weighting).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from policybench.analysis import row_hit_scores, weighted_hit_rate_scores_by_model
from policybench.config import PROGRAMS
from policybench.eval_no_tools import extract_predictions
from policybench.prompts import make_no_tools_batch_prompt
from policybench.reference_exclusions import load_reference_exclusions, split_reference
from policybench.scenarios import Scenario, load_scenarios_from_manifest
from policybench.spec import (
    PERSON_OUTPUTS,
    expand_programs_for_scenario,
    find_output_spec,
    metric_type_for_output,
    output_group_id,
    parse_person_output,
)

ROOT = Path(__file__).resolve().parent
PUBLIC_TEST_DIR = ROOT / "data" / "public_test"
COUNTRY = "us"

# PolicyBench's JSON answer contract (the "json" branch of
# `make_no_tools_batch_prompt`). We use it instead of the function-calling
# contract because a fine-tuned open-weight model answers as plain text.
ANSWER_CONTRACT = "json"


# ---------------------------------------------------------------------------
# Test set
# ---------------------------------------------------------------------------


def load_public_test(test_dir: Path = PUBLIC_TEST_DIR) -> dict[str, Any]:
    """Load the frozen public PolicyBench test set (100 households)."""
    scenarios = load_scenarios_from_manifest(test_dir / "scenarios.csv")
    manifest = pd.read_csv(test_dir / "scenarios.csv")
    reference = pd.read_csv(test_dir / "reference_outputs.csv")
    exclusions_path = test_dir / "reference_exclusions.json"
    exclusions = (
        load_reference_exclusions(exclusions_path) if exclusions_path.exists() else []
    )
    return {
        "scenarios": scenarios,
        "manifest": manifest,
        "reference": reference,
        "exclusions": exclusions,
    }


def test_household_ids(test_dir: Path = PUBLIC_TEST_DIR) -> set[int]:
    """Source household ids of the public test set (never train on these)."""
    from policybench.scenarios import load_excluded_household_ids

    return load_excluded_household_ids(test_dir / "scenarios.csv")


# ---------------------------------------------------------------------------
# Prompt and target formatting
# ---------------------------------------------------------------------------


def scenario_variables(scenario: Scenario) -> list[str]:
    """Concrete headline outputs for one household, in prompt order."""
    return expand_programs_for_scenario(PROGRAMS, scenario)


def build_prompt(scenario: Scenario, variables: list[str] | None = None) -> str:
    """The exact PolicyBench user prompt for this household (JSON contract)."""
    variables = variables or scenario_variables(scenario)
    return make_no_tools_batch_prompt(
        scenario,
        variables,
        answer_contract=ANSWER_CONTRACT,
        include_explanations=True,
    )


def format_value(variable: str, value: float) -> int | float:
    """Round a reference value the way we want the model to emit it."""
    if metric_type_for_output(variable) == "binary":
        return int(round(float(value)))
    rounded = round(float(value), 2)
    if rounded == 0:
        return 0
    if float(rounded).is_integer():
        return int(rounded)
    return rounded


def _person_label(person_name: str) -> str:
    match = re.fullmatch(r"([a-z]+?)(\d*)", person_name)
    if not match:
        return person_name
    base, index = match.groups()
    labels = {
        "head": "The head",
        "spouse": "The spouse",
        "child": "Child",
        "dependent": "Adult dependent",
        "adult": "Adult",
    }
    label = labels.get(base, base.capitalize())
    return f"{label} {index}".strip()


def output_label(variable: str) -> str:
    parsed = parse_person_output(variable)
    if parsed:
        person_name, template_id, _ = parsed
        return f"{_person_label(person_name)} {PERSON_OUTPUTS[template_id]['label']}"
    spec = find_output_spec(variable, country=COUNTRY)
    return spec.label if spec is not None else variable


def explanation_for(variable: str, value: int | float) -> str:
    """A short, truthful explanation ending in the mandatory `value = X`."""
    label = output_label(variable)
    if metric_type_for_output(variable) == "binary":
        verdict = "eligible" if value == 1 else "not eligible"
        return (
            f"{label}: {verdict} under PolicyEngine-US tax year 2026 rules "
            f"applied to the listed household facts. value = {value}"
        )
    return (
        f"{label}: PolicyEngine-US tax year 2026 rules applied to the listed "
        f"household facts give ${value:,.2f}. value = {value}"
    )


def build_target(variables: list[str], reference_values: dict[str, float]) -> str:
    """The assistant answer: PolicyBench's JSON contract filled with references."""
    outputs = {}
    for variable in variables:
        value = format_value(variable, reference_values[variable])
        outputs[variable] = {
            "value": value,
            "explanation": explanation_for(variable, value),
        }
    return json.dumps({"outputs": outputs}, separators=(", ", ": "))


def build_conversation(
    scenario: Scenario, reference_values: dict[str, float]
) -> dict[str, Any]:
    """One SFT example in tinker-cookbook's conversation JSONL format."""
    variables = scenario_variables(scenario)
    missing = [v for v in variables if v not in reference_values]
    if missing:
        raise ValueError(f"{scenario.id}: missing reference values for {missing}")
    return {
        "scenario_id": scenario.id,
        "messages": [
            {"role": "user", "content": build_prompt(scenario, variables)},
            {"role": "assistant", "content": build_target(variables, reference_values)},
        ],
    }


# ---------------------------------------------------------------------------
# Parsing and scoring
# ---------------------------------------------------------------------------


def parse_answer(text: str | None, variables: list[str]) -> dict[str, float | None]:
    """Parse a model answer with PolicyBench's own JSON extractor."""
    return extract_predictions(text, variables)


def scored_reference(test: dict[str, Any]) -> pd.DataFrame:
    """Reference rows that the leaderboard actually scores."""
    reference = test["reference"]
    reference, _excluded = split_reference(reference, test["exclusions"])
    headline = set(PROGRAMS)
    keep = reference["variable"].map(output_group_id).isin(headline)
    return reference[keep].reset_index(drop=True)


def score_predictions(
    predictions: pd.DataFrame, test: dict[str, Any]
) -> dict[str, Any]:
    """Score a predictions frame (model, scenario_id, variable, prediction).

    Returns the canonical household-impact-weighted headline rates plus
    per-output and raw target-level accuracy so misses are easy to inspect.
    """
    reference = scored_reference(test)
    manifest = test["manifest"]
    market_income = dict(
        zip(
            manifest["scenario_id"].astype(str),
            pd.to_numeric(manifest["total_income"], errors="coerce").fillna(0.0),
        )
    )
    weighted = weighted_hit_rate_scores_by_model(
        reference, predictions, market_income, country=COUNTRY
    )

    merged = reference.merge(
        predictions[["model", "scenario_id", "variable", "prediction"]],
        on=["scenario_id", "variable"],
        how="left",
    )
    hits = [
        row_hit_scores(variable, truth, pred)
        for variable, truth, pred in zip(
            merged["variable"], merged["value"], merged["prediction"], strict=True
        )
    ]
    merged["exact"] = [h["exact"] for h in hits]
    merged["within_1pct"] = [h["within_1pct"] for h in hits]
    merged["output_group"] = merged["variable"].map(output_group_id)
    per_output = (
        merged.groupby("output_group")[["exact", "within_1pct"]]
        .agg(["mean", "count"])
        .sort_values(("within_1pct", "mean"))
    )
    per_output.columns = ["_".join(col) for col in per_output.columns]
    misses = merged[merged["within_1pct"] < 1.0][
        ["scenario_id", "variable", "value", "prediction"]
    ]
    return {
        "weighted": weighted,
        "targets_scored": int(len(merged)),
        "targets_exact": int(merged["exact"].sum()),
        "targets_within_1pct": int(merged["within_1pct"].sum()),
        "missing_predictions": int(merged["prediction"].isna().sum()),
        "per_output": per_output,
        "misses": misses,
    }


def summarize_scores(scores: dict[str, Any]) -> str:
    weighted = scores["weighted"]
    lines = []
    for _, row in weighted.iterrows():
        lines.append(
            f"{row['model']}: weighted exact-match {row['weighted_exact']:.4f}, "
            f"weighted within-1% {row['weighted_within_1pct']:.4f}"
        )
    lines.append(
        f"targets within 1%: {scores['targets_within_1pct']}/"
        f"{scores['targets_scored']} "
        f"(within $1: {scores['targets_exact']}; "
        f"missing answers: {scores['missing_predictions']})"
    )
    return "\n".join(lines)
