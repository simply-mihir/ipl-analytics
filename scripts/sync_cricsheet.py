"""
scripts/sync_cricsheet.py
=========================
Automated ETL pipeline for ingesting official Cricsheet.org IPL ball-by-ball
JSON archives into canonical Parquet tables (`data/processed/*.parquet`) and
optionally retraining all models.

Usage:
    # Download latest IPL JSON zip from Cricsheet.org and rebuild Parquet tables
    python scripts/sync_cricsheet.py

    # Parse a local Cricsheet zip file (useful for offline testing)
    python scripts/sync_cricsheet.py --zip-path path/to/ipl_json.zip

    # Download, rebuild Parquet tables, and retrain all 4 models
    python scripts/sync_cricsheet.py --retrain
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import urllib.request
import zipfile
import zlib

import pandas as pd

from src.data_loader import (
    PROCESSED_DIR,
    _apply_team_map,
    _apply_venue_map,
    _normalise_season,
    build_innings_totals,
)
from src.models import build_and_save_all

CRICSHEET_IPL_JSON_URL = "https://cricsheet.org/downloads/ipl_json.zip"


def parse_cricsheet_zip(zip_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a Cricsheet IPL JSON zip archive into canonical (matches, deliveries)."""
    match_rows = []
    delivery_rows = []

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        json_files = sorted(f for f in zf.namelist() if f.endswith(".json"))
        for fname in json_files:
            match_id = int(Path(fname).stem) if Path(fname).stem.isdigit() else zlib.crc32(fname.encode())
            doc = json.loads(zf.read(fname))
            info = doc.get("info", {})
            teams = info.get("teams", [None, None])
            outcome = info.get("outcome", {})
            toss = info.get("toss", {})
            dates = info.get("dates", [None])

            winner = outcome.get("winner") or outcome.get("eliminator")
            result_type = outcome.get("result", "normal")
            if result_type == "no result" or winner == "Unknown":
                winner = None

            match_rows.append({
                "id": match_id,
                "date": dates[0] if dates else None,
                "season": _normalise_season(info.get("season")),
                "venue": info.get("venue"),
                "city": info.get("city"),
                "toss_winner": toss.get("winner"),
                "toss_decision": toss.get("decision"),
                "winner": winner,
                "result_type": result_type,
                "player_of_match": (info.get("player_of_match") or [None])[0],
                "team1": teams[0] if len(teams) > 0 else None,
                "team2": teams[1] if len(teams) > 1 else None,
            })

            innings_list = doc.get("innings", [])
            for inn_idx, inn_obj in enumerate(innings_list, start=1):
                bat_team = inn_obj.get("team")
                bowl_team = teams[1] if (len(teams) == 2 and bat_team == teams[0]) else (teams[0] if len(teams) >= 1 else None)
                for over_obj in inn_obj.get("overs", []):
                    over_num = int(over_obj.get("over", 0))
                    for ball_idx, d in enumerate(over_obj.get("deliveries", []), start=1):
                        runs = d.get("runs", {})
                        extras = d.get("extras", {})
                        is_illegal = ("wides" in extras) or ("noballs" in extras)
                        extra_type = ", ".join(sorted(extras.keys())) if extras else None
                        wickets = d.get("wickets", [])
                        w0 = wickets[0] if wickets else {}
                        delivery_rows.append({
                            "match_id": match_id,
                            "inning": inn_idx,
                            "batting_team": bat_team,
                            "bowling_team": bowl_team,
                            "over": over_num,
                            "ball": ball_idx,
                            "batsman": d.get("batter"),
                            "non_striker": d.get("non_striker"),
                            "bowler": d.get("bowler"),
                            "batsman_runs": int(runs.get("batter", 0)),
                            "extra_runs": int(runs.get("extras", 0)),
                            "total_runs": int(runs.get("total", 0)),
                            "player_dismissed": w0.get("player_out"),
                            "dismissal_kind": w0.get("kind"),
                            "valid_ball": 0 if is_illegal else 1,
                            "extra_type": extra_type,
                        })

    matches = pd.DataFrame(match_rows)
    deliveries = pd.DataFrame(delivery_rows)

    for col in ("team1", "team2", "toss_winner", "winner"):
        if col in matches.columns:
            matches[col] = _apply_team_map(matches[col])
    for col in ("batting_team", "bowling_team"):
        if col in deliveries.columns:
            deliveries[col] = _apply_team_map(deliveries[col])
    if "venue" in matches.columns:
        matches["venue"] = _apply_venue_map(matches["venue"])
    if "season" in matches.columns:
        matches["season"] = matches["season"].astype("Int64")

    return matches, deliveries


def sync_cricsheet(
    *,
    zip_path: Path | None = None,
    processed_dir: Path = PROCESSED_DIR,
    retrain: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download (or load) Cricsheet IPL zip, validate, write Parquet, and optionally retrain."""
    if zip_path is not None:
        raw_bytes = Path(zip_path).read_bytes()
    else:
        print(f"Downloading {CRICSHEET_IPL_JSON_URL} ...")
        with urllib.request.urlopen(CRICSHEET_IPL_JSON_URL, timeout=60) as resp:
            raw_bytes = resp.read()

    matches, deliveries = parse_cricsheet_zip(raw_bytes)
    if len(matches) == 0 or len(deliveries) == 0:
        raise ValueError("Parsed Cricsheet archive is empty.")

    innings = build_innings_totals(deliveries, matches, include_super_overs=False)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(processed_dir / "matches_clean.parquet", index=False)
    deliveries.to_parquet(processed_dir / "deliveries_clean.parquet", index=False)
    innings.to_parquet(processed_dir / "innings_totals.parquet", index=False)
    print(f"Synced {len(matches):,} matches and {len(deliveries):,} deliveries to {processed_dir}.")

    if retrain:
        build_and_save_all(force_rebuild_data=False, processed_dir=processed_dir)

    return matches, deliveries, innings


def main():
    parser = argparse.ArgumentParser(description="Sync latest IPL data from Cricsheet.org.")
    parser.add_argument("--zip-path", type=Path, default=None, help="Optional local Cricsheet zip file.")
    parser.add_argument("--retrain", action="store_true", help="Retrain all models after syncing data.")
    args = parser.parse_args()
    sync_cricsheet(zip_path=args.zip_path, retrain=args.retrain)


if __name__ == "__main__":
    main()
