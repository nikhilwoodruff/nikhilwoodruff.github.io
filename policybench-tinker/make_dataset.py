"""Build the SFT dataset: PolicyBench prompts paired with PolicyEngine answers.

Households are sampled from the same certified populace-US dataset that the
public benchmark samples from, with every public test household excluded, and
labelled by PolicyEngine-US exactly the way the leaderboard's reference
outputs are.

Two ways to run it:

* Full dataset (what PolicyBench itself does; needs ~16 GB RAM):

    python make_dataset.py --n 2000 --seed 1000

* Low-memory subset (about 2.5 GB RAM): first carve a random household subset
  out of the populace file, then sample from it:

    python make_dataset.py --n 2000 --seed 1000 --subset-households 8000

Outputs (under --out): train.jsonl (tinker-cookbook conversation format),
scenarios.csv, reference_outputs.csv, and a small meta.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import PUBLIC_TEST_DIR, build_conversation, test_household_ids


def _populace_path(explicit: str | None) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve())
    from policybench.policyengine_runtime import materialize_certified_us_dataset

    return materialize_certified_us_dataset()


def write_subset(
    source: str, destination: Path, n_households: int, seed: int, excluded: set[int]
) -> int:
    """Write a household-level random subset of the populace file.

    The file keeps the populace TABLES layout (one pandas table per entity plus
    `_time_period`) so `policyengine_us.Microsimulation` loads it unchanged.
    Household ids are preserved, so test-set exclusion still applies.
    """
    with pd.HDFStore(source, mode="r") as store:
        household = store["household"]
        person = store["person"]
        tax_unit = store["tax_unit"]
        spm_unit = store["spm_unit"]
        family = store["family"]
        marital_unit = store["marital_unit"]
        time_period = store["_time_period"]

    candidates = household.loc[
        ~household["household_id"].isin(excluded), "household_id"
    ].to_numpy()
    if n_households > len(candidates):
        raise ValueError(
            f"--subset-households {n_households} exceeds the {len(candidates)} "
            "non-test households available."
        )
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(candidates, size=n_households, replace=False).tolist())
    people = person[person["person_household_id"].isin(keep)]

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    tables = {
        "person": people,
        "household": household[household["household_id"].isin(keep)],
        "tax_unit": tax_unit[tax_unit["tax_unit_id"].isin(people["person_tax_unit_id"])],
        "spm_unit": spm_unit[spm_unit["spm_unit_id"].isin(people["person_spm_unit_id"])],
        "family": family[family["family_id"].isin(people["person_family_id"])],
        "marital_unit": marital_unit[
            marital_unit["marital_unit_id"].isin(people["person_marital_unit_id"])
        ],
    }
    with pd.HDFStore(destination) as store:
        for name, frame in tables.items():
            store.put(name, frame, format="table", data_columns=True)
        store.put("_time_period", time_period, format="table")
    return len(people)


def use_dataset(path: str) -> None:
    """Point every PolicyBench microsimulation at `path` for this process."""
    import policybench.policyengine_runtime as runtime

    original = runtime.make_us_microsimulation

    def patched(**kwargs):
        kwargs.setdefault("dataset", path)
        return original(**kwargs)

    runtime.make_us_microsimulation = patched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2000, help="training households")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", default="data/train")
    parser.add_argument(
        "--subset-households",
        type=int,
        default=0,
        help="carve a random household subset first (low-memory mode); 0 = full",
    )
    parser.add_argument("--populace-path", default=None, help="explicit populace .h5")
    parser.add_argument("--test-dir", default=str(PUBLIC_TEST_DIR))
    parser.add_argument("--chunk", type=int, default=250, help="households per PE run")
    args = parser.parse_args()

    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    excluded = test_household_ids(Path(args.test_dir))
    print(f"excluding {len(excluded)} public test households")

    source = _populace_path(args.populace_path)
    dataset_path = source
    if args.subset_households:
        dataset_path = str((out / "populace_subset.h5").resolve())
        n_people = write_subset(
            source, Path(dataset_path), args.subset_households, args.seed, excluded
        )
        print(
            f"wrote {args.subset_households}-household subset "
            f"({n_people} people) to {dataset_path} [{time.time() - started:.0f}s]"
        )
    use_dataset(dataset_path)

    from policybench.config import PROGRAMS, TAX_YEAR
    from policybench.ground_truth import calculate_ground_truth
    from policybench.scenarios import (
        load_certified_us_person_frame,
        scenario_manifest,
        scenarios_from_cps_frame,
    )

    person_df, dataset_year, dataset_label = load_certified_us_person_frame()
    print(
        f"person frame {person_df.shape} from {dataset_label} "
        f"[{time.time() - started:.0f}s]"
    )
    scenarios = scenarios_from_cps_frame(
        person_df,
        n=args.n,
        seed=args.seed,
        year=TAX_YEAR,
        dataset_year=dataset_year,
        dataset_label=dataset_label,
        excluded_household_ids=excluded,
    )
    for index, scenario in enumerate(scenarios):
        scenario.id = f"train_{index:05d}"
    leaked = [s.id for s in scenarios if s.metadata.get("household_id") in excluded]
    assert not leaked, f"test households leaked into training: {leaked}"
    print(f"sampled {len(scenarios)} training households [{time.time() - started:.0f}s]")

    frames = []
    for start in range(0, len(scenarios), args.chunk):
        chunk = scenarios[start : start + args.chunk]
        frames.append(calculate_ground_truth(chunk, programs=PROGRAMS))
        print(
            f"reference outputs {min(start + args.chunk, len(scenarios))}/"
            f"{len(scenarios)} [{time.time() - started:.0f}s]"
        )
    reference = pd.concat(frames, ignore_index=True)

    values_by_scenario: dict[str, dict[str, float]] = {}
    for row in reference.itertuples(index=False):
        values_by_scenario.setdefault(row.scenario_id, {})[row.variable] = float(
            row.value
        )

    rows = [build_conversation(s, values_by_scenario[s.id]) for s in scenarios]
    with open(out / "train.jsonl", "w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    scenario_manifest(scenarios).to_csv(out / "scenarios.csv", index=False)
    reference.to_csv(out / "reference_outputs.csv", index=False)
    meta = {
        "n": len(scenarios),
        "seed": args.seed,
        "subset_households": args.subset_households,
        "dataset": dataset_label,
        "dataset_year": dataset_year,
        "policyengine_dataset_path": dataset_path,
        "excluded_test_households": len(excluded),
        "programs": PROGRAMS,
        "reference_rows": int(len(reference)),
        "prompt_chars_mean": float(
            np.mean([len(r["messages"][0]["content"]) for r in rows])
        ),
        "target_chars_mean": float(
            np.mean([len(r["messages"][1]["content"]) for r in rows])
        ),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"wrote {out / 'train.jsonl'} [{time.time() - started:.0f}s]")
    if args.subset_households and os.environ.get("KEEP_SUBSET", "1") == "0":
        os.remove(dataset_path)


if __name__ == "__main__":
    main()
