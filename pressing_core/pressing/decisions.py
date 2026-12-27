"""Build the decision table: one row per completed opponent pass in build-up or create.

T records pressure already started by reception. Later starts are retained separately.
Use only features measured at pass release for the optional adjusted comparison.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

_D = json.loads((Path(__file__).parent.parent / "coop" / "definitions.json").read_text())
ACTIVE = set(_D["press_types"])
PHASES = set(_D["phases"])
FPS = _D["fps"]
LANE_WIDTH = _D["lane_half_width_m"]     # metres: a defender this close to a passing lane closes it
OPTION_RANGE = _D["option_range_m"]      # metres: teammates this close to the receiver count as passing options
def read_matches(data_dir):
    index = pd.read_csv(Path(data_dir) / "matches.csv")
    return index.sort_values(["edition", "date", "match_id"]).reset_index(drop=True)


def find_file(data_dir, prefix, match_id, suffix):
    product = {"events_v": "events_v3", "tracking_v": "tracking_v3.0", "match_info": "match_info"}.get(prefix)
    if product:
        return Path(data_dir) / product / f"{match_id}{suffix}"
    hits = sorted(Path(data_dir).glob(f"{prefix}*/{match_id}{suffix}"))
    return hits[-1] if hits else None


def load_match(data_dir, match_id, *, event_data=None):
    with gzip.open(find_file(data_dir, "match_info", match_id, ".json.gz"), "rt") as handle:
        info = json.load(handle)
    events = event_data
    if events is None:
        events = pd.read_csv(find_file(data_dir, "events_v", match_id, ".csv.gz"), low_memory=False)
    if "possession_epv_for_start" not in events:
        raise ValueError("these dynamic events have no EPV columns: download version 3 "
                         "(python download_data.py events --events-version 3)")
    return info, events


def read_frames(path, wanted):
    """Return {frame: {player_id: (x, y)}} for the wanted frames only."""
    frames = {}
    with gzip.open(path, "rb") as handle:
        for line in handle:
            j = line.find(b'"frame"')
            frame = int(line[j + 8:line.find(b",", j)].strip(b": "))
            if frame in wanted:
                players = json.loads(line).get("player_data") or []
                frames[frame] = {p["player_id"]: (p["x"], p["y"]) for p in players
                                 if p.get("x") is not None}
    return frames


def lane_closed(a, b, defenders):
    """Is the straight lane a->b within LANE_WIDTH of any defender (ignoring its ends)?"""
    if len(defenders) == 0:
        return False
    d = b - a
    length2 = float(d @ d)
    if length2 < 1:
        return False
    t = np.clip(((defenders - a) @ d) / length2, 0.1, 0.9)
    closest = a + t[:, None] * d
    return bool((np.hypot(*(defenders - closest).T) < LANE_WIDTH).any())


def decisions_for_match(data_dir, match_id, edition):
    info, ev = load_match(data_dir, match_id)
    team_of = {p["id"]: p["team_id"] for p in info["players"]}
    keepers = {p["id"] for p in info["players"]
               if ((p.get("player_role") or {}).get("acronym") == "GK")}
    team_name = {info["home_team"]["id"]: info["home_team"]["short_name"],
                 info["away_team"]["id"]: info["away_team"]["short_name"]}
    player_name = {p["id"]: p.get("short_name") or f'{p.get("first_name", "")} {p.get("last_name", "")}'.strip()
                   for p in info["players"]}

    pos = ev[ev.event_type == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    eng = ev[ev.event_type == "on_ball_engagement"]
    active = eng[eng.event_subtype.isin(ACTIVE)]
    first_press = active.groupby("associated_player_possession_event_id").frame_start.min()
    presser = (active.sort_values("frame_start")
               .groupby("associated_player_possession_event_id").player_id.first())
    other = (active[active.event_subtype != "recovery_press"]
             .groupby("associated_player_possession_event_id").frame_start.min())

    nxt = pos.shift(-1)
    is_pass = ((pos.end_type == "pass") & (pos.pass_outcome == "successful")
               & (nxt.team_id == pos.team_id) & (nxt.period == pos.period)
               & (nxt.player_id == pos.player_targeted_id))
    cand = pos[is_pass].copy()
    cand["recv_idx"] = cand.index + 1
    cand = cand[cand.team_in_possession_phase_type.isin(PHASES)]

    pass_frames = set(cand.frame_end.astype(int))
    wanted = pass_frames | {f - 5 for f in pass_frames}
    frames = read_frames(find_file(data_dir, "tracking_v", match_id, ".jsonl.gz"), wanted)

    # possession sequence for outcomes
    f_all = pos.frame_start.values
    t_all = pos.team_id.values
    p_all = pos.period.values
    net_all = (pos.possession_epv_for_start - pos.possession_epv_against_start).values
    for_all = pos.possession_epv_for_start.values

    rows = []
    for _, q in cand.iterrows():
        r = pos.loc[q.recv_idx]
        fd = int(q.frame_end)
        snap, before = frames.get(fd), frames.get(fd - 5, {})
        rid, att = int(r.player_id), int(q.team_id)
        if not snap or rid not in snap:
            continue
        sign = 1.0 if q.attacking_side == "left_to_right" else -1.0
        rx, ry = snap[rid]
        rec = np.array([rx, ry])
        defs, mates = [], []
        for pid, (x, y) in snap.items():
            tm = team_of.get(pid)
            if tm is None:
                continue
            if tm != att and pid not in keepers:
                dist = float(np.hypot(x - rx, y - ry))
                close = np.nan
                if pid in before and rid in before:
                    bx, by = before[pid]
                    close = (float(np.hypot(bx - rx, by - ry)) - dist) / 0.5
                defs.append((dist, pid, x, y, close))
            elif tm == att and pid != rid:
                mates.append((pid, x, y))
        if len(defs) < 3:
            continue
        defs.sort()
        d1, owner, ox, oy, v1 = defs[0]
        others = np.array([[x, y] for _, pid, x, y, _ in defs[1:]])
        options = [np.array([x, y]) for _, x, y in mates if np.hypot(x - rx, y - ry) <= OPTION_RANGE]
        closed = sum(lane_closed(rec, o, others) for o in options)
        goal = np.array([sign * 52.5, 0.0])
        cover = sum(1 for d, _, x, y, _ in defs if sign * (x - rx) > 0)   # defenders goal-side

        # outcomes, counted from the reception
        k = q.recv_idx
        regain = {3: False, 5: False, 8: False}
        disrupt, space = 0.0, 0.0   # best value the defenders win / the attackers reach within 10 s
        last = {5: k, 10: k, 15: k}
        for j in range(k + 1, len(pos)):
            if p_all[j] != p_all[k] or f_all[j] - f_all[k] > 150:
                break
            gap = (f_all[j] - f_all[k]) / FPS
            if t_all[j] != att:
                for w in regain:
                    if gap <= w:
                        regain[w] = True
            for w in last:
                if gap <= w:
                    last[w] = j
            if gap <= 10 and np.isfinite(for_all[j]):
                if t_all[j] != att:
                    disrupt = max(disrupt, float(for_all[j]))
                elif np.isfinite(for_all[k]):
                    space = max(space, float(for_all[j] - for_all[k]))

        def delta(j):   # change in the DEFENDING team's net EPV from reception to possession j
            end = net_all[j] if t_all[j] != att else -net_all[j]
            return end + net_all[k]

        press_frame = first_press.get(r.event_id, np.nan)
        arrival = int(r.frame_start)
        immediate = bool(pd.notna(press_frame) and press_frame <= arrival)
        rows.append(dict(
            reception_frame=arrival, press_delay_s=(press_frame - arrival) / FPS,
            ever_pressed=int(pd.notna(press_frame)), delayed=bool(pd.notna(press_frame) and not immediate),
            edition=edition, match_id=match_id, period=int(q.period), frame=fd,
            minute=float(q.minute_start), pass_event=q.event_id, recv_event=r.event_id,
            att_team=att, def_team=[t for t in team_name if t != att][0],
            def_team_name=team_name.get([t for t in team_name if t != att][0]),
            receiver=rid, owner=int(owner), owner_name=player_name.get(int(owner), str(owner)),
            phase=q.team_in_possession_phase_type, direction=sign,
            x=sign * rx, y=abs(ry), goal_dist=float(np.hypot(*(rec - goal))),
            passer_x=sign * float(q.x_end) if pd.notna(q.x_end) else np.nan,
            pass_dist=float(q.pass_distance) if pd.notna(q.pass_distance) else np.nan,
            high_pass=str(q.high_pass) == "True",
            xpass=float(q.player_targeted_xpass_completion) if pd.notna(q.player_targeted_xpass_completion) else np.nan,
            d1=d1, v1=v1, d2=defs[1][0], d3=defs[2][0],
            n_def10=sum(d < 10 for d, *_ in defs), n_def20=sum(d < 20 for d, *_ in defs),
            n_mate10=sum(np.hypot(x - rx, y - ry) < 10 for _, x, y in mates),
            n_options=len(options), lanes_closed=closed,
            lanes_closed_share=closed / len(options) if options else np.nan,
            cover=cover,
            score_diff=float(r.opponent_team_score - r.team_score) if pd.notna(r.team_score) else 0.0,
            epv_for=float(q.possession_epv_for_end) if pd.notna(q.possession_epv_for_end) else np.nan,
            epv_against=float(q.possession_epv_against_end) if pd.notna(q.possession_epv_against_end) else np.nan,
            already_pressed=bool(pd.notna(press_frame) and press_frame < fd - 3),
            T=int(immediate),
            presser=int(presser.get(r.event_id)) if r.event_id in presser.index else -1,
            recovery_only=bool(immediate and other.get(r.event_id, np.inf) > arrival),
            regain3=regain[3], regain5=regain[5], regain8=regain[8],
            dv5=delta(last[5]), dv10=delta(last[10]), dv15=delta(last[15]),
            disrupt10=disrupt, space10=space,
        ))
    return pd.DataFrame(rows)
