"""Check the fixed 20-match WSL model on its 16 validation fixtures."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from getpass import getpass
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd

import calibrate
import calibration
import online_data
import online_parquet
import run
from pass_check import pass_check
from pressing_core import pipeline
from pressing_core.space import press_kit as pk


WINDOW_S = 1.0
RANK_RULES = (5, 100, 20, .8)
MODEL = calibrate.OUT / "wsl20.npz"
OUT = run.HERE / "outputs" / "validation16"
save = calibrate.save


def validation_fixtures(root, meta, model_hash):
    calendar = pipeline.decisions.read_matches(root)
    calendar["split"] = calendar.match_id.map(pipeline.press.split_matches(calendar))
    league = calendar[calendar.edition.eq(meta["edition"])]
    fixtures = league[league.split.eq("val")].sort_values(["date", "match_id"]).copy()
    if (len(fixtures) != 16 or fixtures.match_id.nunique() != 16
            or not fixtures.edition_id.eq(892).all()
            or set(meta["training_ids"]) != set(calibrate.training_list(root).match_id)
            or set(meta["training_ids"]) & set(fixtures.match_id)):
        raise ValueError("Expected the 16 WSL validation games and the locked 20-game model")
    return fixtures.assign(model_sha256=model_hash).reset_index(drop=True)


def score_match(root, row, columns, fit, out):
    mid = row["match_id"]
    row["tracking_data"] = online_parquet.as_tracking_jsonl(columns)
    game = pk.load_match(row, causal_velocity=True)
    events = pk.load_events(row)
    if game.match_id != mid or not events.match_id.eq(mid).all() or not {1, 2}.issubset(game.period):
        raise ValueError(f"Missing half or mismatched data for {mid}")
    samples = pipeline.training_game(root, row, True, game=game, ev=events)
    metrics = calibrate.diagnostics(mid, fit, {mid: game}, {mid: events}, {mid: samples})
    results = run.match_presses(root, row, fit, WINDOW_S, game=game, events=events)
    presses = pd.DataFrame(results).reindex(columns=run.PRESS_FIELDS)
    if (presses.empty or presses.episode.duplicated().any()
            or not presses.match_id.eq(mid).all() or not presses.split.eq("val").all()):
        raise ValueError(f"Invalid pressing rows for {mid}")
    save(presses, out / f"{mid}_full.csv")
    # Written last so an incomplete match can be retried.
    save(pd.DataFrame([metrics]), out / f"{mid}_diagnostics.csv")
    print(f"{mid} | {len(presses)} pressing episodes", flush=True)


def read_fixture(row, auth):
    mid = row["match_id"]
    if not row["events"].is_file():
        print(f"{mid} | reading events from SkillCorner", flush=True)
        row["events"] = online_data.read_events(mid, auth)
    return calibrate.fetch(mid, auth)


def rank_sensitivity(presses, teams):
    scores = []
    subsets = [(f"without_match_{mid}", presses[presses.match_id.ne(mid)])
               for mid in sorted(presses.match_id.unique())]
    subset = presses.loc[presses.second_rate.lt(-1)]
    for episode in subset.episode:
        subsets.append((f"without_episode_{episode}", presses[presses.episode.ne(episode)]))
    for scenario, rows in subsets:
        rank = run.team_ranking(rows, *RANK_RULES).merge(
            teams[["defending_team", "rank", "second_impact_per_100"]], on="defending_team",
            how="right", suffixes=("", "_baseline"), validate="one_to_one")
        scores.append(rank.assign(scenario=scenario)[[
            "scenario", "defending_team", "matches", "rank", "rank_baseline",
            "second_impact_per_100", "second_impact_per_100_baseline"]])
    return pd.concat(scores, ignore_index=True)


def summarize(fixtures, out):
    ids = fixtures.match_id.to_list()
    directory = out / "matches"
    metrics = pd.concat([pd.read_csv(directory / f"{mid}_diagnostics.csv") for mid in ids],
                        ignore_index=True)
    if metrics.match_id.to_list() != ids:
        raise ValueError("Diagnostic files do not match validation fixtures")
    summary = calibrate.summarize_errors(metrics)
    if not np.isfinite(list(summary.values())).all():
        raise ValueError("Invalid validation errors")
    save(metrics, out / "diagnostics_by_match.csv")
    save(pd.DataFrame([summary]), out / "diagnostics.csv")
    presses = pd.concat([pd.read_csv(directory / f"{mid}_full.csv") for mid in ids],
                        ignore_index=True).sort_values(["match_id", "start_frame", "episode"])
    if (set(presses.match_id) != set(ids) or presses.episode.duplicated().any()
            or not presses.split.eq("val").all() or not presses.window_s.between(0., WINDOW_S).all()):
        raise ValueError("Invalid one-second validation summary")
    teams = run.team_ranking(presses, *RANK_RULES)
    tables = {"presses": presses, "teams": teams, "regain_check": run.regain_check(presses),
              "pass_check": pass_check(presses), "pass_by_match": pass_check(presses, by=["match_id"]),
              "rank_sensitivity": rank_sensitivity(presses, teams),
              "extreme_scores": presses.loc[presses.second_rate.lt(-1)]}
    for artifact, table in tables.items():
        save(table, out / f"full_{artifact}.csv")
    calibrate.pass_stability(out, ids, windows=("full",))
    save(fixtures, out / "analyzed_fixtures.csv")
    print(f"Validated {len(ids)} fixtures | {len(presses)} pressing episodes | 1 s window", flush=True)


def validate(root, model, out, check_only, allow_incomplete=False):
    digest = sha256(model.read_bytes()).hexdigest()
    meta, fit = calibration.load_fit(model)
    fixtures = validation_fixtures(root, meta, digest)
    manifest = out / "fixtures.csv"
    directory = out / "matches"
    if manifest.is_file():
        prior = pd.read_csv(manifest)
        pd.testing.assert_frame_equal(fixtures, prior, check_dtype=False)
    elif check_only:
        raise FileNotFoundError(manifest)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        save(fixtures, manifest)
    pending = []
    for row in fixtures.to_dict("records"):
        calibration.check_target(meta, row)
        mid = row["match_id"]
        if all((directory / f"{mid}_{name}.csv").is_file() for name in ("diagnostics", "full")):
            continue
        for key in ("match", "events"):
            folder, ext = pipeline.PRODUCTS[key]
            row[key] = root / folder / f"{mid}{ext}"
        if not row["match"].is_file():
            raise FileNotFoundError(row["match"])
        pending.append(row)
    if pending and check_only:
        missing = [row["match_id"] for row in pending]
        if not allow_incomplete:
            raise ValueError(f"Missing completed results for {len(missing)} validation games: {missing}")
        available = fixtures[~fixtures.match_id.isin(missing)]
        if len(available) < 2:
            raise ValueError("At least two completed games are needed for a partial summary")
        print(f"Partial validation | {len(available)} of {len(fixtures)} fixtures | missing {missing}", flush=True)
        summarize(available, out)
        return
    if pending:
        print(f"Locked WSL model | {len(pending)} of {len(fixtures)} fixtures remaining", flush=True)
        user = os.environ.get("SKILLCORNER_USERNAME") or getpass("SkillCorner username: ").strip()
        password = os.environ.get("SKILLCORNER_PASSWORD") or getpass("SkillCorner password: ")
        auth = user, password
        failures = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            jobs = {pool.submit(read_fixture, row, auth): row for row in pending}
            try:
                for completed in as_completed(jobs):
                    row = jobs.pop(completed)
                    mid = row["match_id"]
                    try:
                        columns = completed.result()
                    except RuntimeError as exc:
                        failures.append(mid)
                        print(f"{mid} | {exc}", flush=True)
                        continue
                    score_match(root, row, columns, fit, directory)
            finally:
                for job in jobs:
                    job.cancel()
        if failures:
            raise SystemExit(f"Incomplete validation. Retry the saved run for matches {failures}")
    summarize(fixtures, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=calibrate.DATA)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check-only", action="store_true", help="Rebuild the summaries offline")
    parser.add_argument("--allow-incomplete", action="store_true", help="Include only completed games in the offline summaries")
    args = parser.parse_args()
    if args.allow_incomplete and not args.check_only:
        parser.error("--allow-incomplete requires --check-only")
    validate(args.data_dir, args.model, args.out, args.check_only, args.allow_incomplete)
