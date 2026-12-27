"""Review double presses and rank teams by the second defender's escape-space impact."""
import argparse
from functools import partial
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from pass_check import PASS_FIELDS, pass_check, possession_passes
from pressing_core import pipeline
from pressing_core.space import coordination, movement, pair_models, press_kit as pk

MIN_REFERENCE_SPACE = 1.0


def lane_type(farthest_start, width):
    """One newly covered route is enough, even if another route was covered at t0."""
    if pd.isna(farthest_start):
        return None
    return "new" if farthest_start > width else "maintained"


def label_press(initial, records):
    active = [r for r in records if r["player"] not in initial and (r["double"] or r["cut"])]
    uncertain = any(r["player"] not in initial and r["uncertain"] for r in records)
    count = len(initial) + len(active)
    result = {"classification": "3+" if count >= 3 else "unknown" if uncertain
              else "double" if count == 2 else "single",
              "pressers_confirmed": count,
              "support_ids": ",".join(str(r["player"]) for r in active)}
    if result["classification"] == "double":
        result["score_status"] = "simultaneous" if len(initial) == 2 else "pending"
        if len(initial) == 1:
            b = active[0]
            result["second_defender"] = b["player"]
            result["second_action"] = (
                "both" if b["double"] and b["cut"] else "double_on_ball" if b["double"] else "cut_lane")
    return result


def second_gain(b, p0, v0, p1, v1, reference, e_actual, evaluate):
    """Change only the second defender, including her endpoint velocity."""
    pos, vel = p1.copy(), v1.copy()
    pos[b], vel[b] = p0[b] + reference[:2], reference[2:]
    e_reference = evaluate(pos, vel)["E"]
    gain = e_reference - e_actual
    return {"E_first_only": e_reference, "second_gain": gain,
            "second_rate": gain / e_reference if e_reference >= MIN_REFERENCE_SPACE else np.nan,
            "score_status": "scored" if e_reference >= MIN_REFERENCE_SPACE else "small_reference"}


def inspect_press(*, m, ep, t1, c, mates, mp, defenders, outfield, p0, v0, p1, v1,
                  vs, sv, start, measured, observed_end, carrier_velocity, rules, motion,
                  choice, on_second=None, **_):
    if measured is None:
        return {"reason": "tracking_gap"}
    t0 = ep["t0"]
    frames = t1 - t0
    if frames < rules.sustain_frames:
        return {"reason": "short_window"}

    initial = {int(i) for i in ep["initial_ids"].split(",")}
    field = defenders[outfield]
    if not initial.issubset(m.pid[field]):
        return {"reason": "initial_unavailable"}
    carrier = m.col(ep["carrier"])
    first = m.col(ep["first_defender"])
    path = m.xy[t0:t1 + 1].astype(float) * m.sign(ep["att_team"], ep["period"])
    detected = m.det[t0:t1 + 1]
    onside = ~pk.offside_mask(mp, p0, c[0])
    forward = mp[onside, 0] - c[0] >= rules.min_forward
    targets, weights = [], []
    if forward.any():
        _, _, _, cols, _, top, weights, _ = coordination.ranked_routes(
            m, c, carrier_velocity, mates, mp, p0, outfield, onside, forward,
            start, vs, sv, {m.match_id: choice})
        targets = cols[top]
    if not np.isfinite(path[:, [carrier, *defenders, *targets]]).all():
        return {"reason": "tracking_gap"}

    records = movement.participants(path, field, first, None, carrier, targets, weights,
                                    m.pid, detected, rules, defenders, details=True)
    result = label_press(initial, records)
    if result["classification"] == "unknown":
        return dict(result, reason="uncertain_action")
    if "second_defender" not in result:
        return result

    b = int(np.flatnonzero(m.pid[defenders] == result["second_defender"])[0])
    action = next(r for r in records if r["player"] == result["second_defender"])
    if action["cut"]:
        # Only inspect routes already confirmed by participants. Never add a presser here.
        start_distances = [
            movement.distances(path[:1, defenders[b]], path[:1, carrier], path[:1, m.col(pid)])[0]
            for pid in action["cut_targets"]
        ]
        result["lane_type"] = lane_type(max(start_distances), rules.lane_width)
    involved = [carrier, first, defenders[b]]
    if not detected[[0, -1]][:, involved].all():
        return dict(result, score_status="endpoint_unseen")

    fit = pair_models.coefficients(motion, m.match_id, frames)
    context = pair_models.contextual_motion(motion, m, ep, defenders[[b]], frames, fit)
    if context is not None:
        reference, name = context[0], "similar_situations"
    else:
        alpha, beta = fit[:2] if fit is not None else (frames / pk.FPS, 1.)
        reference = np.r_[alpha * v0[b], beta * v0[b]]
        name = "velocity_fit" if fit is not None else "constant_velocity"
    gain = second_gain(b, p0, v0, p1, v1, reference, measured["E"], observed_end)
    if on_second is not None:
        on_second(m=m, ep=ep, b=b, defenders=defenders, p0=p0, v0=v0, p1=p1, v1=v1,
                  path=path, detected=detected, rules=rules, carrier=carrier, first=first,
                  action=action,
                  e_actual=measured["E"], evaluate=observed_end)
    return {**result, **gain, "reference_run": name}


def first_engagement_ends(events):
    active = events[events.event_type.eq("on_ball_engagement")
                    & events.event_subtype.isin(pipeline.DEFS["press_types"])].dropna(subset=["player_id"])
    active = active.sort_values(["frame_start", "player_id"])
    keys = ["associated_player_possession_event_id", "frame_start", "player_id"]
    spells = active.groupby(keys, sort=False, as_index=False).frame_end.max()
    return spells.drop_duplicates(keys[0]).set_index(keys[0]).frame_end


def match_presses(root, row, fit, window, *, on_second=None, game=None, events=None):
    if events is None:
        events = pk.load_events(row)
    episodes, _ = pipeline.episodes(root, row, event_data=events)
    episodes = episodes.drop_duplicates("episode")
    m = pk.load_match(row, causal_velocity=True) if game is None else game
    ends = first_engagement_ends(events)
    passes = possession_passes(events, row["match_id"]).to_dict(orient="index")
    names = m.players.short_name.to_dict()
    surface, structure, phys, motion, choice = fit
    grid = pk.Grid(m.pitch_length, m.pitch_width, 1.)
    weights, gk = surface.cell_weights(grid), pk.goalkeeper_columns(m)
    rules = coordination.Rules(double_radius=pipeline.DEFS["double_radius_m"],
                               lane_width=pipeline.DEFS["lane_half_width_m"])
    review = partial(inspect_press, rules=rules, motion=motion, choice=choice, on_second=on_second)
    mode = "structure" if structure is not None else "location" if surface.n else "geometric"
    rows = []
    for ep in episodes.to_dict("records"):
        end = ends.loc[ep["pp_event_id"]]
        observed_frames = pk.observation_frames(ep, round(window * pk.FPS))
        if pd.notna(end):
            observed_frames = max(0, min(observed_frames, int(end) - ep["t0"]))
        data = pk.evaluate_press(m, dict(ep, _instant=True), grid, surface, phys, structure, gk,
                                 observed_frames / pk.FPS, weights, review)
        result = {
            "match_id": ep["match_id"], "edition": ep["edition"], "split": ep["split"],
            "episode": ep["episode"], "period": ep["period"], "start_frame": ep["t0"],
            "defending_team": ep["def_team_name"], "press_type": ep["press_type"],
            "initial_ids": ep["initial_ids"], "window_s": observed_frames / pk.FPS,
            "first_defender": None if ep["simultaneous"] else ep["first_defender"],
            "classification": "unknown", "reason": "tracking_gap", "score_status": None,
            "regain_5s": ep["regain5_start"], "space_weights": mode,
        }
        if data is not None:
            if observed_frames >= rules.sustain_frames and data.get("reason") is None:
                result["reason"] = None
            result.update({k: data[k] for k in PRESS_FIELDS if k in data and k not in result})
            for key in ("classification", "reason", "score_status"):
                if key in data:
                    result[key] = data[key]
            if observed_frames == 0:
                result.pop("E_actual", None)
        for key in ("first_defender", "second_defender"):
            result[key + "_name"] = names.get(result.get(key))
        result.update(passes[ep["episode"]])
        rows.append(result)
    return rows


BASE_PRESS_FIELDS = [
    "edition", "split", "match_id", "episode", "period", "start_frame", "defending_team", "press_type",
    "initial_ids", "first_defender", "first_defender_name", "window_s", "classification",
    "pressers_confirmed", "support_ids", "reason", "second_defender", "second_defender_name",
    "second_action", "score_status", "E0", "E_actual", "E_first_only", "second_gain", "second_rate",
    "reference_run", "space_weights", "regain_5s",
]
PRESS_FIELDS = [*BASE_PRESS_FIELDS, "lane_type", *PASS_FIELDS]


def team_ranking(presses, min_matches, min_presses, min_doubles, min_coverage):
    rows = []
    for (league, team), group in presses.groupby(["edition", "defending_team"], dropna=False):
        classes = group.classification
        doubles = group[classes.eq("double")]
        simultaneous = doubles.score_status.eq("simultaneous")
        scored = doubles.score_status.eq("scored")
        classifiable = int(classes.ne("unknown").sum())
        n_ordered = int((~simultaneous).sum())
        n_scored = int(scored.sum())
        coverage = n_scored / n_ordered if n_ordered else np.nan
        # Simultaneous pairs count towards frequency but have no distinct second mover.
        included = classes.eq("single") | classes.eq("3+") | group.score_status.isin(["scored", "simultaneous"])
        denominator = int(included.sum())
        matches = group.loc[included, "match_id"].nunique()
        net = doubles.loc[scored, "second_rate"].sum()
        enough = (matches >= min_matches and denominator >= min_presses and n_scored >= min_doubles
                  and coverage >= min_coverage)
        rows.append({
            "edition": league, "defending_team": team, "matches": matches, "presses": len(group),
            "classifiable": classifiable, "unknown": int(classes.eq("unknown").sum()),
            "single": int(classes.eq("single").sum()), "double": len(doubles),
            "simultaneous_double": int(simultaneous.sum()), "three_plus": int(classes.eq("3+").sum()),
            "double_share_pct": 100 * len(doubles) / classifiable if classifiable else np.nan,
            "ordered_doubles_scored": n_scored, "ordered_double_coverage_pct": 100 * coverage,
            "mean_second_compression_pct": 100 * doubles.loc[scored, "second_rate"].mean(),
            "ranking_presses": denominator,
            "second_impact_per_100": 100 * net / denominator if denominator and n_scored else np.nan,
            "rank_eligible": enough,
        })
    teams = pd.DataFrame(rows)
    scores = teams.second_impact_per_100.where(teams.rank_eligible)
    teams["rank"] = scores.groupby(teams.edition).rank(method="min", ascending=False).astype("Int64")
    return teams.sort_values(["edition", "rank", "second_impact_per_100", "defending_team"],
                             ascending=[True, True, False, True])


def regain_check(presses):
    scored = presses[presses.score_status.eq("scored")].copy()
    scored["impact"] = np.where(scored.second_gain.gt(0), "closed_space", "no_space_reduction")
    return scored.groupby(["edition", "impact"]).agg(
        matches=("match_id", "nunique"), doubles=("episode", "size"),
        regain_5s_pct=("regain_5s", lambda x: 100 * x.mean())).reset_index()


def local_runs(data, matches):
    for _, league in matches.groupby("edition"):
        prepared = {}
        # A league with no local training files can still be reviewed with default weights.
        folds = (pipeline.calibration_groups(league) if league.split.eq("train").any()
                 else [(league.iloc[:0], league)])
        for train, group in folds:
            fit = pipeline.fit_space(data, train, prepared)
            for row in group.to_dict("records"):
                yield row, fit


def online_runs(data, match_ids, *, parquet=False, calibration_path=None):
    import online_data
    import calibration
    if parquet:
        import online_parquet

    calendar = pipeline.decisions.read_matches(data)
    calendar["split"] = calendar.match_id.map(pipeline.press.split_matches(calendar))
    requested = calendar[calendar.match_id.isin(match_ids)]
    if len(requested) != len(set(match_ids)):
        raise ValueError("Some requested match IDs are absent from matches.csv")
    rows = requested.to_dict("records")
    frozen = None
    if calibration_path is not None:
        if not parquet:
            raise ValueError("The fitted model expects SkillCorner 4.0 tracking at 10 Hz")
        meta, frozen = calibration.load_fit(calibration_path)
        for row in rows:
            calibration.check_target(meta, row)
        print(f"Using {calibration_path.name} | {len(meta['training_ids'])} calibration matches", flush=True)
    for row in rows:
        for field, (folder, ext) in pipeline.PRODUCTS.items():
            row[field] = data / folder / f"{row['match_id']}{ext}"
            if field == "match" and not row[field].is_file():
                raise ValueError(f"Match {row['match_id']} needs the local {folder} file")
    if frozen is None:
        try:
            local = pipeline.schedule(data)
        except ValueError as exc:
            if str(exc) != "No complete matches in the selected editions and dates.":
                raise
            local = calendar.iloc[:0]
    auth = None
    prepared, fits = {}, {}
    for row in rows:
        mid, edition = row["match_id"], row["edition"]
        missing_events = not row["events"].is_file()
        missing_tracking = not row["tracking"].is_file()
        if (missing_events or missing_tracking or parquet) and auth is None:
            auth = online_data.credentials()
        if missing_events:
            print(f"{mid} | reading events from SkillCorner", flush=True)
            row["events"] = online_data.read_events(mid, auth)
        if parquet:
            columns = online_parquet.read_columns(mid, auth)
            row["tracking_data"] = online_parquet.as_tracking_jsonl(columns)
        elif missing_tracking:
            print(f"{mid} | reading tracking from SkillCorner", flush=True)
            partial = row["tracking"].with_suffix(".gz.part")
            row["tracking_data"] = online_data.read_tracking(mid, auth, partial)
        fit = frozen
        if fit is None:
            train = local[local.edition.eq(edition) & local.split.eq("train") & local.match_id.ne(mid)]
            key = (edition, tuple(train.match_id))
            if key not in fits:
                fits[key] = pipeline.fit_space(data, train, prepared)
            fit = fits[key]
        yield row, fit
        row.pop("tracking_data", None)


def run(args):
    data = args.data_dir.resolve()
    if args.online:
        jobs = online_runs(data, args.online, parquet=args.parquet, calibration_path=args.calibration)
    else:
        matches = pipeline.schedule(data, args.league, args.limit, not args.development_only)
        jobs = local_runs(data, matches)
    records = []
    for row, fit in jobs:
        print(f"{row['edition']} | {row['match_id']}", flush=True)
        records.extend(match_presses(data, row, fit, args.window))
    if not records:
        raise SystemExit("No pressing episodes found in the selected matches.")
    presses = pd.DataFrame(records).reindex(columns=PRESS_FIELDS)
    if presses.episode.duplicated().any():
        raise ValueError("Duplicate pressing episode")
    presses = presses.sort_values(["edition", "match_id", "start_frame", "episode"])
    teams = team_ranking(presses, args.min_matches, args.min_presses, args.min_doubles, args.min_coverage)
    args.out.mkdir(exist_ok=True, parents=True)
    tables = {"presses": presses, "teams": teams, "regain_check": regain_check(presses),
              "pass_check": pass_check(presses), "pass_by_match": pass_check(presses, by=["match_id"])}
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"{len(presses)} presses | {presses.score_status.eq('scored').sum()} scored doubles | "
          f"{teams['rank'].count()} ranked teams")
    print(args.out.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--league", default="")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--online", type=int, nargs="+", metavar="MATCH_ID",
                        help="Read missing events or tracking into memory for explicit match IDs")
    parser.add_argument("--parquet", action="store_true",
                        help="Use only required columns of official v4.0 Parquet tracking at 10 Hz")
    parser.add_argument("--calibration", type=Path, metavar="MODEL.npz",
                        help="Apply a frozen model to new games from its league and season (implies --parquet)")
    parser.add_argument("--window", type=float, choices=[0.5, 1.0], default=1.0)
    parser.add_argument("--min-matches", type=int, default=5)
    parser.add_argument("--min-presses", type=int, default=100)
    parser.add_argument("--min-doubles", type=int, default=20)
    parser.add_argument("--min-coverage", type=float, default=.8)
    args = parser.parse_args()
    counts = [args.min_matches, args.min_presses, args.min_doubles]
    if any(n < 1 for n in counts) or (args.limit is not None and args.limit < 1):
        parser.error("Match and press counts must be positive")
    if not 0 <= args.min_coverage <= 1:
        parser.error("--min-coverage must be between 0 and 1")
    if not (args.data_dir / "matches.csv").is_file():
        parser.error("Use --data-dir to point to the local folder with matches.csv")
    if args.online and (args.limit is not None or args.league or args.development_only):
        parser.error("--online selects matches by ID. Use it without league, limit or development filters")
    if args.calibration is not None:
        if not args.online or not args.calibration.is_file():
            parser.error("--calibration needs an existing model file and --online match IDs")
        args.parquet = True
    if args.parquet and not args.online:
        parser.error("--parquet requires --online and explicit match IDs")
    if args.out is None:
        args.out = HERE / ("outputs/calibrated" if args.calibration else
                           "outputs/online" if args.online else "outputs")
    run(args)


if __name__ == "__main__":
    main()
