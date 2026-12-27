"""Use one selected defender consistently in the adjustment variables and the action."""
import numpy as np

from .contract import DEFS, key


def lane_distance(a, b, point):
    delta = b - a
    if delta @ delta < 1:
        return np.inf
    edge = DEFS["lane_end_ignored"]
    t = np.clip((point - a) @ delta / (delta @ delta), edge, 1 - edge)
    return float(np.linalg.norm(point - a - t * delta))


def options(scene, frame):
    c = np.array(frame[scene["carrier"]])
    return c, [np.array(frame[i]) for i, p in scene["players"].items()
               if p["team"] == "A" and i != scene["carrier"] and i in frame
               and np.linalg.norm(np.asarray(frame[i]) - c) <= DEFS["option_range_m"]]


def position(scene, lag, second):
    """The old single-frame rule, retained solely as a comparison."""
    f = scene["frames"][key(lag)]
    b = np.array(f[str(int(second))])
    c, mates = options(scene, f)
    lanes = [lane_distance(c, m, b) for m in mates if m[0] > c[0]]
    cut = sum(d < DEFS["lane_half_width_m"] for d in lanes)
    distance = float(np.linalg.norm(b - c))
    action = "double" if distance <= DEFS["double_radius_m"] else "cover" if cut else "hold"
    return dict(position_action=action, second_d1=distance, second_lane1=min(lanes + [30.]), lanes_cut=cut)


def context(scene, sid):
    """t0 only. The remaining defenders must exclude BOTH A and method three's B."""
    b = str(int(sid))
    if b == scene["presser"] or scene["players"][b] != {"team": "D", "gk": False}:
        raise ValueError("Expected a distinct outfield teammate")
    f = scene["frames"][key(0)]
    c, mates = options(scene, f)
    remaining = [np.array(f[i]) for i, p in scene["players"].items()
                 if p["team"] == "D" and not p["gk"] and i in f and i not in (scene["presser"], b)]
    closed = sum(any(lane_distance(c, m, p) < DEFS["lane_half_width_m"] for p in remaining)
                 for m in mates)
    point = np.array(f[b])
    dist = float(np.linalg.norm(point - c))
    before = scene["frames"].get(key(-.5), {})
    approach = np.nan
    if b in before and scene["carrier"] in before:
        approach = (np.linalg.norm(np.array(before[b]) - before[scene["carrier"]]) - dist) / .5
    lanes = [lane_distance(c, m, point) for m in mates if m[0] > c[0]]
    return dict(second=int(sid), second_d0=dist, second_v0=approach, second_lane0=min(lanes + [30.]),
                second_goalside0=point[0] - c[0], third_d0=min(np.linalg.norm(p - c) for p in remaining),
                lanes_closed_others=closed / len(mates) if mates else 0.)


def action(row):
    """Pool the three routes. Keep the primary-route and shape tags in action_type."""
    if row.get("pair_status") != "ok" or not row.get("support_group") or row.get("selected_uncertain"):
        return None
    if row.get("selected_double"):
        return "double"
    if row.get("selected_cover"):
        return "cover"
    if row.get("live_keep"):
        return "cover" if row.get("path_detected") else None
    return "hold"


def describe(scene, lag, pair):
    sid = pair["second_defender"]
    lab = context(scene, sid)
    lab.update(position(scene, lag, sid))
    lab["nearest_action"] = position(scene, lag, pair["nearest_candidate"])["position_action"]
    lab["action"] = action(pair)
    lab["escape0"], lab["escape1"] = pair["E0"], pair["E_actual"]
    if pair["space_taken"] < -1e-8:
        raise ValueError("Removing reach with fixed offside line reduced escape space")
    return lab
