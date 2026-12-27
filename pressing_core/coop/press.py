"""Cut the first pressure on a possession in build-up or creation.

The clock starts when pressure and possession are both active. Compute outcomes
from each observation landmark, only for carriers still on the ball. Keep
recoveries in the audit table. Split each league by date before filtering files.
"""

import numpy as np
import pandas as pd
from scipy.signal import savgol_coeffs

from io import BytesIO

from ..pressing.decisions import find_file, load_match, read_frames, read_matches

from .contract import DEFS, key

CONTEXT = ["x", "y", "goal_dist", "presser_d0", "presser_v0", "third_d0", "n_def10", "n_def20", "n_mate10",
           "n_options", "lanes_closed_others", "press_lead", "is_pressing", "is_counter", "is_recovery", "received",
           "pass_dist", "high_pass", "epv_for", "epv_against", "score_diff", "minute", "period"]
OUTCOMES = {"dv10": "Net value for the defending team, 10 s", "regain5": "Regain within 5 s",
            "space10": "Extra value the attack reaches, 10 s"}


# speed from the last 0.9 s only (press_kit.smooth_velocity with causal=True): a centred window would let the
# second defender's action leak into what is measured before it
PAST = savgol_coeffs(9, 2, deriv=1, pos=8, use="dot") * DEFS["fps"]


def num(v, default=np.nan):
    return float(v) if pd.notna(v) else default


def split_matches(index):
    """match_id -> 'train' | 'val' | 'test'. The latest matches of each league are the test set."""
    out = {}
    for _, g in index.sort_values(["date", "match_id"]).groupby("edition"):
        n = len(g)
        a, b = (round(n * q) for q in DEFS["split"])
        for i, m in enumerate(g.match_id):
            out[m] = "train" if i < a else "val" if i < b else "test"
    return out


def cut_match(row, data_dir, defs=DEFS, *, event_data=None, tracking_data=None):
    """One match -> (episode rows, scenes, possession table for the press-definition check)."""
    match_id, edition = row
    fps, lags = defs["fps"], defs["lags_checked_s"]
    info, ev = load_match(data_dir, match_id, event_data=event_data)
    team_of = {p["id"]: p["team_id"] for p in info["players"]}
    keepers = {p["id"] for p in info["players"] if (p.get("player_role") or {}).get("acronym") == "GK"}
    names = {info[k]["id"]: info[k]["short_name"] for k in ("home_team", "away_team")}

    pos = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    eng = ev[ev.event_type == "on_ball_engagement"]
    active = eng[eng.event_subtype.isin(defs["press_types"])].dropna(subset=["player_id"])
    active = active.sort_values(["frame_start", "player_id"])
    engaged = {eid: list(zip(g.frame_start, g.player_id)) for eid, g in
               active.groupby("associated_player_possession_event_id")}
    first = (active
             .groupby("associated_player_possession_event_id").first())
    together = (eng.groupby("associated_player_possession_event_id")
                .simultaneous_defensive_engagement_same_target.any())
    scope = pos[pos.team_in_possession_phase_type.isin(defs["phases"])]

    starts, wanted = {}, set()
    for i, q in scope.iterrows():
        a, b = int(q.frame_start), int(q.frame_end)
        wanted |= set(range(a, min(b, a + 30) + 1, 3)) | {f - 3 for f in range(a, min(b, a + 30) + 1, 3)}
        if q.event_id in first.index:
            t0 = max(a, int(first.frame_start[q.event_id]))
            starts[i] = t0
            for t in [t0] + [t0 + int(l * fps) for l in lags]:
                wanted |= set(range(t - 8, t + 1))
    tracking = (BytesIO(tracking_data) if tracking_data is not None
                else find_file(data_dir, "tracking_v", match_id, ".jsonl.gz"))
    frames = read_frames(tracking, wanted)

    f_all, t_all, p_all = pos.frame_start.values, pos.team_id.values, pos.period.values
    for_all = pos.possession_epv_for_start.values
    net_all = for_all - pos.possession_epv_against_start.values

    def outcomes(k, t1):
        att, last, regain, space = t_all[k], k, False, 0.0
        for j in range(k + 1, len(pos)):
            gap = (f_all[j] - t1) / fps
            if p_all[j] != p_all[k] or gap > defs["value_window_s"]:
                break
            if gap < 0:
                continue
            last = j
            if t_all[j] != att:
                regain = regain or gap <= defs["regain_window_s"]
            elif np.isfinite(for_all[j]) and np.isfinite(for_all[k]):
                space = max(space, float(for_all[j] - for_all[k]))
        end = net_all[last] if t_all[last] != att else -net_all[last]
        return {"dv10": float(end + net_all[k]), "regain5": float(regain), "space10": space}

    # every carrier possession in scope: provider label vs a tracking-only rule
    poss = []
    for i, q in scope.iterrows():
        best = []
        for f in range(int(q.frame_start), min(int(q.frame_end), int(q.frame_start) + 30) + 1, 3):
            now, was, c = frames.get(f, {}), frames.get(f - 3, {}), q.player_id
            if c not in now or c not in was:
                continue
            for pid, (x, y) in now.items():
                if team_of.get(pid) not in (None, q.team_id) and pid not in keepers and pid in was:
                    d = np.hypot(x - now[c][0], y - now[c][1])
                    if d <= 10:
                        v = (np.hypot(was[pid][0] - was[c][0], was[pid][1] - was[c][1]) - d) / 0.3
                        best.append((d, v))
        poss.append({"match_id": match_id, "press": q.event_id in first.index, "pairs": best})

    rows, scenes = [], {}
    for k, t0 in starts.items():
        q, e = pos.loc[k], first.loc[pos.event_id[k]]
        snap, before = frames.get(t0, {}), frames.get(t0 - 5, {})
        c, pr, att = int(q.player_id), int(e.player_id), q.team_id
        if c not in snap or pr not in snap or pr in keepers:
            continue
        s = 1.0 if q.attacking_side == "left_to_right" else -1.0
        eid = f"{match_id}:{q.event_id}"
        players = {str(p): {"team": "A" if team_of[p] == att else "D", "gk": p in keepers}
                   for p in snap if p in team_of}
        turn = lambda fr: {str(p): [round(s * x, 2), round(s * y, 2)] for p, (x, y) in fr.items() if p in team_of}
        times = {0.0: t0, -0.5: t0 - 5, **{l: t0 + int(l * fps) for l in lags}}
        speed = {}
        for t in [0.0, *lags]:
            past = [frames.get(times[t] + i, {}) for i in range(-8, 1)]
            here = [p for p in past[-1] if p in team_of and all(p in f for f in past)]
            speed[key(t)] = {str(p): (s * PAST @ np.array([f[p] for f in past])).round(2).tolist() for p in here}
        scenes[eid] = {"id": eid, "carrier": str(c), "presser": str(pr), "players": players,
                       "pitch": [float(info["pitch_length"]), float(info["pitch_width"])], "vel": speed,
                       "frames": {key(t): turn(frames[f]) for t, f in times.items() if f in frames}}

        cx, cy = s * snap[c][0], s * snap[c][1]
        ds = sorted((float(np.hypot(s * x - cx, s * y - cy)), p) for p, (x, y) in snap.items()
                    if team_of.get(p) not in (None, att) and p not in keepers)
        ms = [(s * x, s * y) for p, (x, y) in snap.items() if team_of.get(p) == att and p != c]
        rest = [p for _, p in ds if p != pr]
        if len(rest) < 4:
            continue
        pd0 = next(d for d, p in ds if p == pr)
        pv0 = 0.0
        if pr in before and c in before:
            pv0 = (float(np.hypot(before[pr][0] - before[c][0], before[pr][1] - before[c][1])) - pd0) / 0.5
        opts = [np.array(m) for m in ms if np.hypot(m[0] - cx, m[1] - cy) <= defs["option_range_m"]]
        prev = k - 3 if k >= 3 and p_all[k - 3] == p_all[k] else None
        pre = np.nan
        if prev is not None:     # what the value did BEFORE the press: the action cannot have caused it
            pre = float((net_all[prev] if t_all[prev] == att else -net_all[prev]) - net_all[k])
        sequence = engaged[q.event_id]
        simultaneous = any(f == sequence[0][0] and pid != pr for f, pid in sequence)
        next_up = [(f, pid) for f, pid in sequence if pid != pr and f <= min(t0 + fps, int(q.frame_end))]
        clear = not simultaneous and (not next_up or next_up[0][0] > t0)
        unique = {pid for f, pid in next_up if f == next_up[0][0]}
        initial = sorted({int(pid) for f, pid in sequence if f == sequence[0][0]})
        at_start = outcomes(k, t0)
        base = dict(
            initial_ids=",".join(map(str, initial)),
            regain5_start=at_start["regain5"], dv10_start=at_start["dv10"],
            t0=t0, pp_event_id=str(q.event_id), pp_end=int(q.frame_end), carrier=c,
            att_team=int(att), phase=q.team_in_possession_phase_type, simultaneous=simultaneous,
            joined=float(bool(next_up)) if clear else np.nan,
            next_presser=int(next_up[0][1]) if clear and len(unique) == 1 else np.nan,
            episode=eid, match_id=match_id, edition=edition, period=int(q.period), minute=float(q.minute_start),
            def_team=int(e.team_id), def_team_name=names.get(e.team_id), presser=pr,
            press_type=e.event_subtype, provider_together=bool(together.get(q.event_id, False)),
            ball_left=(int(q.frame_end) - t0) / fps, x=cx, y=abs(cy), goal_dist=float(np.hypot(52.5 - cx, cy)),
            presser_d0=pd0, presser_v0=pv0,
            n_def10=sum(d < 10 for d, _ in ds), n_def20=sum(d < 20 for d, _ in ds),
            n_mate10=sum(np.hypot(m[0] - cx, m[1] - cy) < 10 for m in ms), n_options=len(opts),
            press_lead=(int(q.frame_start) - int(e.frame_start)) / fps,
            is_pressing=float(e.event_subtype == "pressing"), is_counter=float(e.event_subtype == "counter_press"),
            is_recovery=float(e.event_subtype == "recovery_press"),
            received=float(k > 0 and t_all[k - 1] == att and p_all[k - 1] == p_all[k]),
            pass_dist=num(pos.pass_distance[k - 1]) if k > 0 and t_all[k - 1] == att else np.nan,
            high_pass=float(k > 0 and t_all[k - 1] == att and str(pos.high_pass[k - 1]) == "True"),
            epv_for=num(q.possession_epv_for_start), epv_against=num(q.possession_epv_against_start),
            score_diff=num(q.opponent_team_score, 0) - num(q.team_score, 0), pre_dv=pre)
        for l in lags:
            t1 = t0 + int(l * fps)
            after = frames.get(t1, {})
            pd1 = float(np.hypot(after[pr][0] - after[c][0], after[pr][1] - after[c][1])) if pr in after and c in after else np.nan
            alive = t1 <= int(q.frame_end)
            result = outcomes(k, t1) if alive else dict.fromkeys(OUTCOMES, np.nan)
            rows.append({**base, "lag": l, "alive": alive,
                         "presser_d1": pd1 if alive else np.nan, **result})
    return rows, scenes, poss


def tracking_rule(poss, split, check="test"):
    """How well a tracking-only rule ('a defender within D metres closing at V m/s, or within
    2 m') reproduces the provider's press label. D and V are tuned on the training matches."""
    def score(items, D, V):
        y = np.array([p["press"] for p in items])
        h = np.array([any((d <= D and v >= V) or d <= 2 for d, v in p["pairs"]) for p in items])
        tp = (y & h).sum()
        prec, rec = tp / max(h.sum(), 1), tp / max(y.sum(), 1)
        return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                "agreement": float((y == h).mean())}
    train = [p for p in poss if split[p["match_id"]] == "train"]
    test = [p for p in poss if split[p["match_id"]] == check]
    D, V = max(((D, V) for D in range(3, 10) for V in (0.5, 1, 1.5, 2, 3)), key=lambda a: score(train, *a)["f1"])
    return {"D": D, "V": V, "possessions": len(poss), "labelled_press_share": float(np.mean([p["press"] for p in poss])),
            "test": score(test, D, V)}
