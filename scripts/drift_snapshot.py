"""Append one drift-monitoring snapshot to reports/drift_history.csv.

Runs after each data sync (see .github/workflows/sync-data.yml). Each row records, for the
data available at that moment, the PSI of the 2023+ Impact Player era against 2008-2022 for
every monitored metric, plus the PSI of the *latest season alone* for the 1st-innings total,
so you can see whether scoring keeps drifting as new matches arrive.

    python scripts/drift_snapshot.py            # append (skips if data_through unchanged)
    python scripts/drift_snapshot.py --force    # append even if nothing changed
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_processed_or_build  # noqa: E402
from src.monitoring import compute_era_drift_report, population_stability_index  # noqa: E402

HISTORY = ROOT / "reports" / "drift_history.csv"
SLUGS = {
    "1st-Innings Total": "psi_inn1_total",
    "2nd-Innings Total": "psi_inn2_total",
    "Powerplay Runs (Ov 1-6)": "psi_powerplay",
    "Boundary Rate (4s+6s)": "psi_boundary",
}


def build_row() -> dict:
    matches, deliveries, innings = load_processed_or_build()
    report = compute_era_drift_report(innings, deliveries, matches, split_season=2023)
    row = {
        "snapshot_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "data_through": str(pd.to_datetime(matches["date"]).max().date()),
        "n_matches": int(len(matches)),
    }
    for m in report["metrics"]:
        row[SLUGS[m["metric"]]] = m["psi"]
        row[SLUGS[m["metric"]].replace("psi_", "status_")] = m["status"]

    inn1 = innings[innings["inning"] == 1].dropna(subset=["season"]).copy()
    inn1["season"] = inn1["season"].astype(int)
    latest = int(inn1["season"].max())
    base = inn1[inn1["season"] < 2023]["innings_total"].values
    cur = inn1[inn1["season"] == latest]["innings_total"].values
    row["latest_season"] = latest
    row["latest_season_innings"] = int(len(cur))
    row["psi_inn1_latest_season"] = (
        round(float(population_stability_index(base, cur)), 4) if len(cur) >= 30 else ""  # too few innings -> PSI is noise
    )
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    force = ap.parse_args().force

    row = build_row()
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    if HISTORY.exists():
        hist = pd.read_csv(HISTORY)
        if not force and len(hist) and (
            hist.iloc[-1]["data_through"] == row["data_through"]
            and hist.iloc[-1]["n_matches"] == row["n_matches"]
        ):
            print(f"No new data since {row['data_through']}; snapshot skipped.")
            return
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    else:
        hist = pd.DataFrame([row])
    hist.to_csv(HISTORY, index=False)
    print(f"Snapshot appended ({len(hist)} rows). data_through={row['data_through']}")
    print(hist.tail(1).T.to_string(header=False))


if __name__ == "__main__":
    main()
