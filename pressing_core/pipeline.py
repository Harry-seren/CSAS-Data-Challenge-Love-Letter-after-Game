"""One calendar, one press clock, and two separate observational units."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from .coop import labels, press
from .coop.contract import DEFS
from .pressing import decisions
from .space import coordination as co, observed, pair_models, press_kit as pk, routes

PRIMARY = DEFS["lag_s"]
LAGS = DEFS["lags_checked_s"]
PRODUCTS = {"match": ("match_info", ".json.gz"), "events": ("events_v3", ".csv.gz"),
            "tracking": ("tracking_v3.0", ".jsonl.gz")}


def schedule(root, league="", limit=None, include_test=False):
    index = decisions.read_matches(root)
    if index.match_id.duplicated().any():
        raise ValueError("Repeated match IDs in matches.csv")
    index["split"] = index.match_id.map(press.split_matches(index))
    if league:
        index = index[index.edition.str.contains(league, case=False, regex=False)].copy()
    if not include_test:
        index = index[index.split.ne("test")].copy()
    # Split the full calendar before looking at local availability. Ignore incomplete .part files.
    for field, (folder, ext) in PRODUCTS.items():
        index[field] = [root / folder / f"{mid}{ext}" for mid in index.match_id]
        index = index[index[field].map(lambda f: f.is_file() and f.stat().st_size > 0)].copy()
    if limit:
        index = index.groupby("edition", sort=False).head(limit)
    if index.empty:
        raise ValueError("No complete matches in the selected editions and dates.")
    return index.reset_index(drop=True)


def cache_id(matches):
    digest = hashlib.sha256()
    here = Path(__file__).parent
    sources = [here / "pipeline.py", here / "pressing/decisions.py", here / "coop/definitions.json",
               here / "coop/press.py", here / "coop/contract.py", here / "coop/labels.py"]
    for path in sources + sorted((here / "space").glob("*.py")):
        digest.update(path.read_bytes())
    for r in matches.to_dict("records"):
        digest.update(str((r["match_id"], r["date"], r["edition"], r["split"])).encode())
        for field in PRODUCTS:
            path = r[field]
            digest.update(str((path.resolve(), path.stat().st_size, path.stat().st_mtime_ns)).encode())
    return digest.hexdigest()[:16]


def episodes(root, row, *, event_data=None):
    rows, scenes, _ = press.cut_match((row["match_id"], row["edition"]), root,
                                     event_data=event_data, tracking_data=row.get("tracking_data"))
    table = pd.DataFrame(rows)
    if table.empty:
        raise ValueError(f"No eligible pressing episodes in match {row['match_id']}")
    table["first_defender"] = table.presser
    table["subtype"] = table.press_type
    table["elapsed_min"] = table.minute
    table["date"], table["split"] = row["date"], row["split"]
    return table, scenes


def fit_physics(train):
    if len(train) < 5:
        return pk.Physics()
    sample = train.head(8)
    tau, speed, _ = pk.fit_motion(pk.displacement_samples(sample, step=6, causal_velocity=True))
    events = [pk.load_events(r) for r in sample.to_dict("records")]
    ball = np.concatenate([pk.pass_speeds(e) for e in events])
    phys = pk.Physics(tau=tau, v=speed, v_ball=float(np.median(ball)))
    margins = pd.concat([pk.pass_margins(pk.load_match(row, causal_velocity=True), ev, phys)
                         for row, ev in zip(sample.to_dict("records"), events)], ignore_index=True)
    a, b = pk.fit_lanes(margins)
    return replace(phys, lane_a=a, lane_b=b)


def training_game(root, row, with_structure, *, game=None, ev=None):
    """Sufficient statistics for one game, reused when another fold scores it."""
    mid = row["match_id"]
    if game is None:
        game = pk.load_match(row, causal_velocity=True)
    if ev is None:
        ev = pk.load_events(row)
    eps, _ = episodes(root, row, event_data=ev)
    bank = pair_models.MotionBank()
    bank[mid] = pair_models.background_stats(game, ev, eps[eps.lag.eq(PRIMARY)], bank=bank)
    points = pk.value_samples(ev, game.pitch_length, game.pitch_width).assign(match_id=mid)
    spots = pk.structure_samples(row, game, ev) if with_structure else None
    return bank, points, spots


def fit_space(root, train, prepared, *, physics=None):
    """Assemble each fold from allowed games. No fitted parameter crosses folds."""
    bank = pair_models.MotionBank()
    values, structure = [], []
    for row in train.to_dict("records"):
        mid = row["match_id"]
        use_shape = len(train) >= 5
        if mid not in prepared or (use_shape and prepared[mid][2] is None):
            prepared[mid] = training_game(root, row, use_shape)
        sample, pos, spots = prepared[mid]
        bank.update(sample)
        bank.choices.update(sample.choices)
        bank.context.update(sample.context)
        values.append(pos)
        if use_shape:
            structure.append(spots)
    if not values:
        surface = pk.ValueSurface(0., np.ones((68, 105)), 1., 0)
    else:
        pos = pd.concat(values, ignore_index=True)
        if not pos.shot.any():
            surface = pk.ValueSurface(0., np.ones((68, 105)), 1., 0)
        elif len(train) == 1:
            # A fixed bandwidth avoids selecting a smoothing parameter on the match being scored.
            rate = float(pos.shot.mean())
            p = pk._surface(pos.u.to_numpy(), pos.w.to_numpy(), pos.shot.to_numpy(), 8., rate)
            surface = pk.ValueSurface(8., p, rate, len(pos))
        else:
            surface = pk.fit_value(pos, pos.match_id.to_numpy(), folds=min(5, len(train)))
    shape = pk.fit_structure(pd.concat(structure), surface) if structure and surface.n else None
    if physics is None:
        physics = fit_physics(train)
    return surface, shape, physics, bank, routes.fit(bank.choices, None)


def calibration_groups(matches):
    """Out-of-match calibration on train. Both validation and test use the training bank."""
    train = matches[matches.split.eq("train")]
    for ids in np.array_split(train.match_id.to_numpy(), max(1, min(5, len(train)))):
        if len(ids):
            yield train[~train.match_id.isin(ids)], train[train.match_id.isin(ids)]
    rest = matches[matches.split.ne("train")]
    if len(rest):
        if train.empty:
            raise ValueError("No training matches for this league. Check the data directory.")
        yield train, rest


def early_release(m, ep, grid, surface, phys, structure, gk, weights):
    """Keep early releases, but do not mix unequal durations into fixed-window estimates."""
    stop = pk.observation_frames(ep, round(ep["lag"] * pk.FPS))
    at_release = pk.evaluate_press(m, dict(ep, _instant=True), grid, surface, phys, structure, gk,
                                   stop / pk.FPS, weights, lambda **_: {})
    row = dict(pair_status="short_window", review_status="short_window", release_s=stop / pk.FPS)
    if at_release:
        for key in ("E0", "E0_loc", "E0_carry", "E0_forward", "E0_backward", "D0"):
            row[key] = at_release[key]
        if stop > 0 and "E_actual" in at_release:
            row["E_release"] = at_release["E_actual"]
            row["release_drop"] = row["E0"] - row["E_release"]
    return row


def space_changes(d):
    """Positive differences indicate compression. Undefined endpoints stay missing."""
    for col in ("E0", "E1", "E_actual", "E0_forward", "E_actual_forward", "E0_carry",
                "E_actual_carry", "E_reference", "group_gain", "group_synergy", "E_release",
                "release_drop", "active_n", "uncertain_n", "initial_n", "D0", "D_actual"):
        if col not in d:
            d[col] = np.nan
    for col in ("players_json", "active_ids", "group_action", "credit_status", "reference"):
        if col not in d:
            d[col] = None
    d["space_complete"] = d.alive & d.E0.notna() & d.E_actual.notna()
    d["space_drop"] = d.E0 - d.E_actual
    d["space_rate"] = d.space_drop / d.E0.where(d.E0 >= 1)
    d["forward_drop"] = d.E0_forward - d.E_actual_forward
    d["carry_drop"] = d.E0_carry - d.E_actual_carry
    d["squeeze"] = np.log1p(d.E0) - np.log1p(d.E1)
    d["squeeze_actual"] = np.log1p(d.E0) - np.log1p(d.E_actual)
    d["other_change"] = d.E0 - d.E_reference
    return d


def score_match(root, row, calibration):
    surface, structure, phys, bank, choice = calibration
    mid, edition = row["match_id"], row["edition"]
    if mid in bank:
        raise ValueError("A match cannot calibrate its own space model.")
    passes = decisions.decisions_for_match(root, mid, edition)
    passes = passes[~passes.already_pressed].copy()
    passes["date"], passes["split"] = row["date"], row["split"]
    table, scenes = episodes(root, row)
    m = pk.load_match(row, causal_velocity=True)
    if m.match_id != mid:
        raise ValueError("Match metadata does not match the file name")
    grid = pk.Grid(m.pitch_length, m.pitch_width, 1.)
    gk, weights = pk.goalkeeper_columns(m), surface.cell_weights(grid)
    rules = co.Rules(double_radius=DEFS["double_radius_m"], lane_width=DEFS["lane_half_width_m"])
    evaluate = partial(observed.analyze, rules=rules, motion=bank, choice_models={mid: choice})
    records = []
    for ep in table.to_dict("records"):
        lag = ep["lag"]
        if not ep["alive"]:
            pair = early_release(m, ep, grid, surface, phys, structure, gk, weights)
        else:
            pair = pk.evaluate_press(m, ep, grid, surface, phys, structure, gk, lag, weights, evaluate)
            if pair is None:
                pair = {"pair_status": "tracking_gap"}
        if pair["pair_status"] == "ok":
            pair.update(labels.describe(scenes[ep["episode"]], lag, pair))
        pair.setdefault("review_status", "tracking_gap")
        records.append({**ep, **pair})
    d = pd.DataFrame(records)
    for column in ("action", "action_type", "second_defender", "selected_active", "support_group"):
        if column not in d:
            d[column] = None
    d["confirmed_B"] = d.second_defender.where(d.selected_active.eq(True))
    d["eligible"] = d.alive & d.dv10.notna() & d.pair_status.eq("ok") & d.action.notna()
    d["calibration_matches"], d["structure_fitted"] = len(bank), structure is not None
    d["value_mode"] = "geometric" if not surface.n else "location" if structure is None else "structure"
    return passes, space_changes(d)


def save_table(frame, path):
    tmp = path.with_suffix(".part")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def extract(root, matches, work, rebuild=False):
    games, pairs = [], []
    for edition, league in matches.groupby("edition"):
        folder = work / "cache" / cache_id(league)
        folder.mkdir(exist_ok=True, parents=True)
        prepared = {}
        for train, group in calibration_groups(league):
            fit = None
            for row in group.to_dict("records"):
                mid = row["match_id"]
                p, q = folder / f"passes_{mid}.parquet", folder / f"pairs_{mid}.parquet"
                if not rebuild and p.exists() and q.exists():
                    print(f"{edition} {mid} cached", flush=True)
                    ps, ds = pd.read_parquet(p), pd.read_parquet(q)
                else:
                    print(f"{edition} {mid} scoring both windows", flush=True)
                    if fit is None:
                        fit = fit_space(root, train, prepared)
                    ps, ds = score_match(root, row, fit)
                    save_table(ps, p)
                    save_table(ds, q)
                games.append(ps)
                pairs.append(ds)
    all_pairs = pd.concat(pairs, ignore_index=True)
    if all_pairs.duplicated(["episode", "lag"]).any():
        raise ValueError("Duplicate observation window")
    return pd.concat(games, ignore_index=True), all_pairs


def attach(passes, pairs):
    """Add the primary-window columns only after the decision model has been fitted."""
    primary = pairs[pairs.lag.eq(PRIMARY)]
    fields = ["episode", "pair_status", "eligible", "action", "action_type", "second_defender",
              "confirmed_B", "marginal_B", "synergy", "space_taken", "regain5", "dv10", "t0",
              "group_action", "group_gain", "group_synergy", "space_drop", "active_ids"]
    extra = primary.reindex(columns=fields).add_prefix("coop_")
    keys = passes.match_id.astype(str) + ":" + passes.recv_event.astype(str)
    result = passes.assign(episode=keys).merge(extra, how="left", left_on="episode",
                                              right_on="coop_episode", validate="one_to_one")
    if result.loc[result.get("ever_pressed", result["T"]).eq(0), "coop_episode"].notna().any():
        raise ValueError("A no-press decision was labelled as a press")
    return result.drop(columns="coop_episode")
