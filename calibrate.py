"""Fit the 20 WSL development fixtures and check five held-out groups by match."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from getpass import getpass
import json
import os
from pathlib import Path
import time

import run
import numpy as np
import pandas as pd

import calibration
import online_parquet
from pass_check import pass_check
from pressing_core import pipeline
from pressing_core.space import pair_models as pm, press_kit as pk

OUT = run.HERE / "outputs" / "calibration20"
DATA = run.HERE / "data"
PILOT = (1728546, 1731498, 1732596, 1733661, 1754030, 1769156, 1771387, 1785009, 1805098, 1852643)
EXTRA = (1805097, 1863388, 1836366, 1876896, 1864016, 1862047, 1771386, 1751877, 1850170, 1751878)


def save(table, path):
    """Write a complete CSV before replacing one that already exists."""
    temporary = path.with_suffix(".part")
    table.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def training_list(root):
    calendar = pipeline.decisions.read_matches(root)
    calendar["split"] = calendar.match_id.map(pipeline.press.split_matches(calendar))
    ids = set(PILOT + EXTRA)
    selected = calendar[calendar.match_id.isin(ids)].sort_values(["date", "match_id"]).copy()
    if (len(ids) != 20 or set(selected.match_id) != ids or len(selected) != 20 or
            not selected.edition_id.eq(892).all() or not selected.split.eq("train").all()):
        raise ValueError("Expected exactly the 20 previously reviewed WSL training games")
    for key in ("match", "events"):
        folder, ext = pipeline.PRODUCTS[key]
        selected[key] = [root / folder / f"{mid}{ext}" for mid in selected.match_id]
        for path in selected[key]:
            if not path.is_file():
                raise FileNotFoundError(path)
    return selected.reset_index(drop=True)


def fetch(mid, auth):
    for attempt in range(3):
        try:
            return online_parquet.read_columns(mid, auth, workers=3)
        except RuntimeError as exc:
            if attempt == 2 or "HTTP 40" in str(exc):
                raise
            time.sleep(5 * (attempt + 1))


def prepare(root, fixtures, out):
    user = os.environ.get("SKILLCORNER_USERNAME") or getpass("SkillCorner username: ").strip()
    password = os.environ.get("SKILLCORNER_PASSWORD") or getpass("SkillCorner password: ")
    rows = {r["match_id"]: r for r in fixtures.to_dict("records")}
    games, events, prepared, progress = {}, {}, {}, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(fetch, mid, (user, password)): mid for mid in rows}
        for task in as_completed(jobs):
            mid = jobs.pop(task)
            row = rows[mid]
            row["tracking_data"] = online_parquet.as_tracking_jsonl(task.result())
            m = games[mid] = pk.load_match(row, causal_velocity=True)
            ev = events[mid] = pk.load_events(row)
            if mid != m.match_id or not ev.match_id.eq(mid).all() or not {1, 2}.issubset(m.period):
                raise ValueError(f"Missing half or mismatched data for {mid}")
            bank, points, spots = prepared[mid] = pipeline.training_game(
                root, row, True, game=m, ev=ev)
            progress.append(dict(match_id=mid, possessions=len(points), structure_n=len(spots),
                                 shots=int(points.shot.sum()), receiver_samples=int(bank.choices[mid][:, -1].sum()),
                                 runs_05=int(bank.context[mid][5, 0, 0]), runs_10=int(bank.context[mid][10, 0, 0])))
            save(pd.DataFrame(progress).sort_values("match_id"), out / "coverage.csv")
            print(f"Prepared {len(progress)}/{len(rows)} | {mid}", flush=True)
    return rows, games, events, prepared


def fit_group(root, train, games, events, prepared, path):
    # Use every training match, including for speeds. The pilot's fast path sampled only eight.
    ids = list(train.match_id)
    samples = pk.displacement_samples(train, step=6, causal_velocity=True, loaded=games)
    tau, speed, _ = pk.fit_motion(samples)
    speeds = np.concatenate([pk.pass_speeds(events[mid]) for mid in ids])
    phys = pk.Physics(tau=tau, v=speed, v_ball=float(np.median(speeds)))
    margins = pd.concat([pk.pass_margins(games[mid], events[mid], phys) for mid in ids])
    a, b = pk.fit_lanes(margins)
    phys = replace(phys, lane_a=a, lane_b=b)
    if min(speed, phys.v_ball, b) <= 0:
        raise ValueError("Invalid fitted speed or passing parameters")
    fit = pipeline.fit_space(root, train, prepared, physics=phys)
    meta = calibration.save_fit(path, fit, train.edition.iloc[0])
    loaded_meta, loaded = calibration.load_fit(path)
    if meta != loaded_meta or set(meta["training_ids"]) != set(ids):
        raise ValueError("Saved model does not match its training group")
    for h in range(3, 11):
        np.testing.assert_allclose(pm.contextual_coefficients(fit[3], -1, h),
                                   pm.contextual_coefficients(loaded[3], -1, h), rtol=1e-8, atol=1e-10)
    stats = dict(model=path.stem, games=len(ids), possessions=fit[0].n, sigma=fit[0].sigma,
                 structure_n=fit[1].n, hinge=fit[1].hinge, tau=tau, v=speed, v_ball=phys.v_ball,
                 lane_a=a, lane_b=b, passes=len(margins), pass_speeds=len(speeds),
                 motion_1s=len(samples["all", 1.0]), runs_1s=sum(int(t[10,0,0]) for t in fit[3].context.values()))
    print(f"{path.stem} | {len(ids)} training games | {stats['possessions']} possessions", flush=True)
    return loaded_meta, loaded, stats


def motion_errors(sample, bank, mid, h):
    # X'X, X'Y and sum(Y^2) give the squared position error before the speed cap.
    block = sample.context[mid][h]
    n, q = int(block[0, 0]), len(block)
    coef = pm.contextual_coefficients(bank, mid, h)[:, :2]
    straight = np.zeros_like(coef)
    straight[1:3] = np.eye(2) * (4 * h / pk.FPS)
    def sse(beta):
        return float(sample.displacement_sq[mid][h] +
                     np.sum(beta * (block[:, :q] @ beta - 2 * block[:, q:q+2])))
    return {f"runs_{h}": n, f"fitted_sse_{h}": sse(coef), f"straight_sse_{h}": sse(straight)}


def diagnostics(mid, fit, games, events, prepared):
    surface, shape, phys, bank, choice = fit
    sample, _, points = prepared[mid]
    x, y, k, shot = [points[c].to_numpy(float) for c in ("x", "y", "k", "shot")]
    def loss(actual, probability):
        p = np.clip(probability, 1e-8, 1 - 1e-8)
        return float(-(actual * np.log(p) + (1 - actual) * np.log1p(-p)).sum())
    lane = pk.pass_margins(games[mid], events[mid], phys)
    comp = lane.complete.to_numpy(float)
    base = pk.pass_margins(games[mid], events[mid], pk.Physics())
    if not np.array_equal(comp, base.complete.to_numpy(float)):
        raise ValueError("Different evaluation passes for lane models")
    return dict(match_id=mid, shot_n=len(shot), shot_sum=int(shot.sum()),
                location_loss=loss(shot, surface.at(x, y, 105., 68.)),
                structure_loss=loss(shot, shape.at(x, y, k, 105., 68.)),
                lane_n=len(comp), lane_loss=loss(comp, phys.p_open(lane.margin)),
                default_lane_loss=loss(comp, pk.Physics().p_open(base.margin)),
                **motion_errors(sample, bank, mid, 5), **motion_errors(sample, bank, mid, 10))


def summarize_errors(rows):
    """Pool totals before dividing, since the games have unequal sample sizes."""
    s = rows.sum(numeric_only=True)
    result = dict(games=len(rows), shot_n=int(s.shot_n), shot_rate=s.shot_sum/s.shot_n,
                  location=s.location_loss/s.shot_n, structure=s.structure_loss/s.shot_n,
                  lane_n=int(s.lane_n), default_pass=s.default_lane_loss/s.lane_n,
                  fit_pass=s.lane_loss/s.lane_n)
    for h in (5, 10):
        n = int(s[f"runs_{h}"])
        result[f"n_{h}"] = n
        for key in ("straight", "fitted"):
            result[f"{key}_{h}"] = np.sqrt(s[f"{key}_sse_{h}"] / n)
    return result


def check_saved(out):
    games = pd.read_csv(out / "fixtures.csv").set_index("match_id", verify_integrity=True)
    held = pd.read_csv(out / "heldout.csv").set_index("match_id", verify_integrity=True)
    if (set(games.index) != set(PILOT + EXTRA) or not games.split.eq("train").all()
            or not games.edition_id.eq(892).all() or not games.tracking_version.eq(4.).all()
            or not games.tracking_hz.eq(10).all() or not games.events_version.eq(3).all()
            or games.fold.value_counts().to_dict() != {i: 4 for i in range(1, 6)}
            or not games.fold.sort_index().equals(held.fold.sort_index())):
        raise ValueError("Incomplete or inconsistent held-out match list")
    for fold in range(6):
        path = out / ("wsl20.npz" if not fold else f"fold_{fold}.npz")
        meta, _ = calibration.load_fit(path)
        if (set(meta["training_ids"]) != set(games.index[games.fold.ne(fold)])
                or not games.edition.eq(meta["edition"]).all()):
            raise ValueError(f"Training IDs or league do not match {path.name}")
    groups = [dict(group=f"fold_{i}", **summarize_errors(rows)) for i, rows in held.groupby("fold")]
    table = pd.DataFrame([*groups, dict(group="all", **summarize_errors(held))])
    if not np.isfinite(table.drop(columns="group")).all().all():
        raise ValueError("Invalid calibration errors")
    save(table, out / "diagnostics.csv")
    print(table.tail(1).to_string(index=False))


def pass_stability(out, match_ids=None, *, windows=("full", "half")):
    """Keep each game's two groups together when resampling the scored passes."""
    results = []
    measures = {"mean_pass_epv": "epv_n", "forward_pct": "direction_n",
                "sideways_pct": "direction_n", "backward_pct": "direction_n"}
    if match_ids is None:
        match_ids = pd.read_csv(out / "fixtures.csv").match_id
    ids = sorted(match_ids)
    n = len(ids)
    draws = np.random.default_rng(2027).multinomial(n, [1 / n] * n, size=10000)
    for window in windows:
        table = pd.read_csv(out / f"{window}_pass_by_match.csv")
        for measure, count in measures.items():
            def paired(column):
                return table.pivot(index="match_id", columns="impact", values=column).reindex(
                    index=ids, columns=["closed_space", "no_space_reduction"]).to_numpy()
            values = paired(measure)
            weights = np.nan_to_num(paired(count), nan=0.)
            has_samples = weights > 0
            if not np.isfinite(values[has_samples]).all() or (weights < 0).any():
                raise ValueError(f"Invalid pass summary for {window} {measure}")
            totals = np.where(has_samples, values, 0.) * weights

            def gaps(selection):
                numer = selection @ totals
                denom = selection @ weights
                means = np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)
                return means[:, 0] - means[:, 1]

            leave = gaps(1 - np.eye(n))
            leave = leave[np.isfinite(leave)]
            boot = gaps(draws)
            boot = boot[np.isfinite(boot)]
            low, high = np.quantile(boot, [.025, .975]) if len(boot) else (np.nan, np.nan)
            results.append(dict(window=window, measure=measure,
                                compression_minus_other=gaps(np.ones((1, n)))[0],
                                lower_in_games=int((values[:, 0] < values[:, 1]).sum()),
                                paired_games=int(has_samples.all(axis=1).sum()),
                                leave_valid=len(leave), boot_valid=len(boot),
                                leave_min=leave.min() if len(leave) else np.nan,
                                leave_max=leave.max() if len(leave) else np.nan,
                                boot_025=low, boot_975=high))
    save(pd.DataFrame(results), out / "pass_stability.csv")


def run_calibration(root, out, review):
    fixtures = training_list(root)
    out.mkdir(exist_ok=True, parents=True)
    groups = list(pipeline.calibration_groups(fixtures))
    plan = {int(mid): i for i, (_, block) in enumerate(groups, 1) for mid in block.match_id}
    if len(plan) != 20 or any(len(tr) != 16 or len(te) != 4 or set(tr.match_id) & set(te.match_id)
                              for tr, te in groups):
        raise ValueError("Invalid 16/4 split")
    manifest = fixtures.drop(columns=["match", "events"]).assign(fold=fixtures.match_id.map(plan))
    save(manifest.assign(tracking_version="4.0", tracking_hz=10, events_version=3), out / "fixtures.csv")
    rows, games, events, prepared = prepare(root, fixtures, out)
    params, checks, models = [], [], {}
    for fold, train in [(0, fixtures), *((i, tr) for i, (tr, _) in enumerate(groups, 1))]:
        path = out / ("wsl20.npz" if not fold else f"fold_{fold}.npz")
        meta, fit, stats = fit_group(root, train, games, events, prepared, path)
        params.append(stats)
        save(pd.DataFrame(params), out / "parameters.csv")
        if not fold:
            (out / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            continue
        for mid in groups[fold-1][1].match_id:
            calibration.check_target(meta, rows[mid])
            models[mid] = fit
            checks.append(dict(fold=fold, **diagnostics(mid, fit, games, events, prepared)))
        save(pd.DataFrame(checks), out / "heldout.csv")
    check_saved(out)
    if not review:
        return
    for name, window in [("full", 1.), ("half", .5)]:
        records = []
        for i, mid in enumerate(fixtures.match_id, 1):
            presses = run.match_presses(root, rows[mid], models[mid], window)
            records.extend(dict(p, fold=plan[mid]) for p in presses)
            print(f"Review {name} {i}/20 | {mid} | {len(presses)}", flush=True)
        df = pd.DataFrame(records).reindex(columns=[*run.PRESS_FIELDS, "fold"])
        if df.episode.duplicated().any() or set(df.match_id) != set(plan):
            raise ValueError("Incomplete or duplicate review results")
        save(df, out / f"{name}_presses.csv")
        save(run.team_ranking(df, 5, 100, 20, .8), out / f"{name}_teams.csv")
        save(pass_check(df), out / f"{name}_pass_check.csv")
        save(pass_check(df, by=["match_id"]), out / f"{name}_pass_by_match.csv")
        save(run.regain_check(df), out / f"{name}_regain_check.csv")
    pass_stability(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true", help="Score each training game with the other 16 only")
    mode.add_argument("--check-only", action="store_true", help="Check saved folds and errors offline")
    args = parser.parse_args()
    if args.check_only:
        check_saved(args.out)
        if all((args.out / f"{w}_pass_by_match.csv").is_file() for w in ("full", "half")):
            pass_stability(args.out)
    else:
        run_calibration(args.data_dir, args.out, args.review)
