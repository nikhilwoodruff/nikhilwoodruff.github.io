"""FRS -> canonical household layout.

Per person we keep two fields only: age (years) and gross personal income
(GBP/year).  Households are canonicalised by sorting persons on age
descending and padding to ``n_max`` slots, which is the cheap trick that lets
a plain MLP stand in for a set-equivariant architecture.

Layout, ``4 * n_max`` dims:

    [present_1..n, age_1..n, zero_inc_1..n, log_inc_1..n]

``age`` is ``years / age_scale``; ``log_inc`` is
``log1p(income) / log1p(income_scale)``.  Absent slots are zero everywhere.
Present-but-zero-income slots carry ``zero_inc = 1`` and ``log_inc = 0``: the
zero spike gets its own Bernoulli head so the continuous head never has to
model a point mass.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config

# FRS tables and the columns we need from each, by canonical (upper-case) name.
# Header casing drifts between waves, so every frame is upper-cased on load.
ADULT_COLS = ["SERNUM", "AGE80", "INDINC", "GROSS4"]
CHILD_COLS = ["SERNUM", "AGE", "CHINCDV"]
HH_COLS = ["SERNUM", "GROSS4"]


def _download(cfg: Config, wave: int, table: str) -> Path:
    """Fetch one FRS table from the microdata bucket, cached on disk."""
    dest = cfg.raw_dir / str(wave) / table
    if dest.exists():
        return dest
    from google.cloud import storage

    dest.parent.mkdir(parents=True, exist_ok=True)
    client = storage.Client()
    blob = client.bucket(cfg.bucket).blob(f"{cfg.gcs_prefix}/{wave}/{table}")
    blob.download_to_filename(dest)
    return dest


def _read(path: Path, cols: list[str]) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", nrows=0)
    lookup = {c.upper(): c for c in header.columns}
    missing = [c for c in cols if c not in lookup]
    if missing:
        raise KeyError(f"{path.name} is missing {missing}")
    frame = pd.read_csv(path, sep="\t", usecols=[lookup[c] for c in cols], low_memory=False)
    frame.columns = [c.upper() for c in frame.columns]
    return frame


def _persons_for_wave(cfg: Config, wave: int) -> pd.DataFrame:
    """One row per person: household id, age (years), income (GBP/year)."""
    adult = _read(_download(cfg, wave, "adult.tab"), ADULT_COLS)
    child = _read(_download(cfg, wave, "child.tab"), CHILD_COLS)

    # Single-year AGE is suppressed for adults in the EUL (blank or -1);
    # AGE80 is the usable variable and top-codes at 80.
    adults = pd.DataFrame(
        {
            "sernum": adult.SERNUM,
            "age": pd.to_numeric(adult.AGE80, errors="coerce"),
            "income": pd.to_numeric(adult.INDINC, errors="coerce") * cfg.weeks_per_year,
            "weight": pd.to_numeric(adult.GROSS4, errors="coerce"),
        }
    )
    children = pd.DataFrame(
        {
            "sernum": child.SERNUM,
            "age": pd.to_numeric(child.AGE, errors="coerce"),
            "income": pd.to_numeric(child.CHINCDV, errors="coerce") * cfg.weeks_per_year,
            "weight": np.nan,
        }
    )
    persons = pd.concat([adults, children], ignore_index=True)
    persons = persons.dropna(subset=["sernum", "age"])
    persons["income"] = persons["income"].fillna(0.0).clip(lower=0.0)
    persons["age"] = persons["age"].clip(lower=0.0, upper=cfg.age_scale)
    persons["wave"] = wave
    return persons


@dataclass
class HouseholdData:
    """Canonical arrays. ``H`` households, ``S = n_max`` slots."""

    present: np.ndarray      # (H, S) float32 {0, 1}
    age: np.ndarray          # (H, S) float32, years
    income: np.ndarray       # (H, S) float32, GBP/year
    wave: np.ndarray         # (H,)   int64, index into `waves`
    weight: np.ndarray       # (H,)   float32, FRS grossing factor (unused in fits)
    waves: np.ndarray        # (W,)   int64, wave start years
    n_max: int

    def __len__(self) -> int:
        return len(self.present)

    def subset(self, mask: np.ndarray) -> "HouseholdData":
        return HouseholdData(
            present=self.present[mask],
            age=self.age[mask],
            income=self.income[mask],
            wave=self.wave[mask],
            weight=self.weight[mask],
            waves=self.waves,
            n_max=self.n_max,
        )

    def for_waves(self, waves: tuple[int, ...]) -> "HouseholdData":
        wanted = {int(w) for w in waves}
        keep = np.array([int(self.waves[i]) in wanted for i in self.wave])
        return self.subset(keep)

    def features(self, cfg: Config) -> np.ndarray:
        """(H, 4 * n_max) model-space layout."""
        age_n = self.age / cfg.age_scale
        zero_inc = ((self.income <= 0) & (self.present > 0)).astype(np.float32)
        log_inc = np.log1p(self.income) / np.log1p(cfg.income_scale)
        return np.concatenate(
            [
                self.present,
                age_n * self.present,
                zero_inc,
                log_inc * self.present,
            ],
            axis=1,
        ).astype(np.float32)


def unpack_features(x: np.ndarray, cfg: Config) -> tuple[np.ndarray, ...]:
    """Inverse of :meth:`HouseholdData.features` (numpy, hard values)."""
    s = cfg.n_max
    present, age_n, zero_inc, log_inc = (x[:, i * s : (i + 1) * s] for i in range(4))
    age = age_n * cfg.age_scale
    income = np.expm1(log_inc * np.log1p(cfg.income_scale)) * (1.0 - zero_inc)
    return present, age, np.clip(income, 0.0, None)


def build(cfg: Config, force: bool = False) -> HouseholdData:
    """Build (or load) the canonical household arrays for all waves."""
    cfg.ensure_dirs()
    if cfg.cache_path.exists() and not force:
        z = np.load(cfg.cache_path)
        return HouseholdData(
            present=z["present"], age=z["age"], income=z["income"],
            wave=z["wave"], weight=z["weight"], waves=z["waves"],
            n_max=int(z["n_max"]),
        )

    frames = [_persons_for_wave(cfg, w) for w in cfg.waves]
    persons = pd.concat(frames, ignore_index=True)
    persons["hh"] = persons["wave"].astype(str) + "_" + persons["sernum"].astype(str)

    # Persons sorted by age descending within household; ties broken on income
    # so the canonical order is deterministic.
    persons = persons.sort_values(["hh", "age", "income"], ascending=[True, False, False])
    persons["slot"] = persons.groupby("hh").cumcount()

    sizes = persons.groupby("hh")["slot"].size()
    too_big = sizes[sizes > cfg.n_max]
    keep = set(sizes[sizes <= cfg.n_max].index)
    print(
        f"[data] {len(sizes):,} households; dropping {len(too_big):,} "
        f"({len(too_big) / len(sizes):.2%}) with more than {cfg.n_max} persons"
    )
    persons = persons[persons["hh"].isin(keep)]

    hh_ids = pd.Index(sorted(keep))
    row = pd.Series(np.arange(len(hh_ids)), index=hh_ids)
    r = row.loc[persons["hh"]].to_numpy()
    c = persons["slot"].to_numpy()

    H, S = len(hh_ids), cfg.n_max
    present = np.zeros((H, S), np.float32)
    age = np.zeros((H, S), np.float32)
    income = np.zeros((H, S), np.float32)
    present[r, c] = 1.0
    age[r, c] = persons["age"].to_numpy(np.float32)
    income[r, c] = persons["income"].to_numpy(np.float32)

    wave_of_hh = persons.groupby("hh")["wave"].first().loc[hh_ids].to_numpy()
    waves = np.array(cfg.waves, np.int64)
    wave_idx = np.searchsorted(waves, wave_of_hh).astype(np.int64)
    weight = (
        persons.groupby("hh")["weight"].max().loc[hh_ids].fillna(0.0).to_numpy(np.float32)
    )

    data = HouseholdData(present, age, income, wave_idx, weight, waves, S)
    np.savez_compressed(
        cfg.cache_path,
        present=present, age=age, income=income, wave=wave_idx,
        weight=weight, waves=waves, n_max=S,
    )
    print(f"[data] cached {H:,} households x {S} slots -> {cfg.cache_path}")
    return data


def summarise(data: HouseholdData) -> pd.DataFrame:
    """Per-wave sanity table."""
    rows = []
    for i, w in enumerate(data.waves):
        m = data.wave == i
        if not m.any():
            continue
        p, a, inc = data.present[m], data.age[m], data.income[m]
        alive = p > 0
        rows.append(
            {
                "wave": int(w),
                "households": int(m.sum()),
                "persons": int(alive.sum()),
                "mean_size": alive.sum(1).mean(),
                "mean_age": a[alive].mean(),
                "mean_person_income": inc[alive].mean(),
                "zero_income_share": (inc[alive] == 0).mean(),
                "mean_hh_income": inc.sum(1).mean(),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cfg = Config()
    d = build(cfg, force=bool(os.environ.get("FORCE")))
    print(summarise(d).to_string(index=False))
