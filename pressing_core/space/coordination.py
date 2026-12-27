"""Who can help the first presser, and what changes when she does?"""

from dataclasses import dataclass

import numpy as np

from . import press_kit as pk
from . import routes
from . import movement
from . import pair_models as models


@dataclass(frozen=True)
class Rules:
    close_speed: float = 1.0     # metres gained towards the carrier per second
    double_radius: float = 4.0   # must also finish within this distance
    lane_speed: float = 1.0
    lane_width: float = 1.5      # as in version0
    min_forward: float = 1.0
    baseline: str = "fitted"
    role: str = "support"     # support: three destinations, pressure: carrier only
    lookahead: float = 1.0    # seconds at the current speed, for unfinished runs
    mark_radius: float = 2.0
    sustain_frames: int = 3
    adaptive: bool = True


def _lane(c, target):
    # Keep the middle of the pass separate from the two players' feet.
    delta = target - c
    count = max(2, int(np.ceil(0.8 * np.linalg.norm(delta) / 0.5)) + 1)
    return c + np.linspace(0.1, 0.9, count)[:, None] * delta


def choose_second(ids, first, outfield, p, v, carrier, target, phys, role="support", route_weights=None):
    """Make both forecasts at t0. Only one player enters each simulation."""
    if role not in ("support", "pressure"):
        raise ValueError("role must be support or pressure")
    candidates = np.flatnonzero(outfield & (ids != first))
    if not len(candidates):
        return None
    if target is None:
        direct = pk.arrival(carrier[None], p[candidates], v[candidates], phys, phys.reach)[:, 0]
        order = np.lexsort((ids[candidates], direct))
        i = order[0]
        gap = direct[order[1]] - direct[i] if len(order) > 1 else np.nan
        near = np.lexsort((ids[candidates], np.linalg.norm(p[candidates] - carrier, axis=1)))
        return int(candidates[i]), dict(pressure_candidate=int(ids[candidates[i]]), pressure_eta=direct[i],
            pressure_gap=gap, pressure_close_race=gap < 1 / pk.FPS,
            nearest_candidate=int(ids[candidates[near[0]]]),
            pressure_runner_up=int(ids[candidates[order[1]]]) if len(order) > 1 else None)
    goals = np.atleast_2d(target)
    weights = np.asarray(route_weights if route_weights is not None else [1.])
    lanes = [_lane(carrier, dest) for dest in goals]
    times = pk.arrival(np.vstack([carrier, goals, *lanes]), p[candidates], v[candidates], phys, phys.reach)
    edge = 1 + len(goals)
    starts = edge + np.cumsum([0] + [len(line) for line in lanes[:-1]])
    lane_times = np.minimum.reduceat(times, starts, axis=1)
    eta = np.column_stack([times[:, 0], lane_times @ weights, times[:, 1:edge] @ weights])
    mean = eta.mean(axis=1)
    player = ids[candidates]
    support = np.lexsort((player, mean))
    pressure = np.lexsort((player, eta[:, 0]))
    nearest = np.lexsort((player, np.linalg.norm(p[candidates] - carrier, axis=1)))
    order, score = (support, mean) if role == "support" else (pressure, eta[:, 0])
    i = order[0]
    gap = score[order[1]] - score[i] if len(order) > 1 else np.nan
    pressure_gap = eta[pressure[1], 0] - eta[pressure[0], 0] if len(order) > 1 else np.nan
    # Vary the weight on each destination before observing any movement.
    weights = np.array([[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]])
    votes = [np.lexsort((player, eta @ w))[0] for w in weights]
    return int(candidates[i]), dict(
        eta_carrier=eta[i, 0], eta_lane=eta[i, 1], eta_receiver=eta[i, 2],
        eta_mean=mean[i], eta_gap=gap, role=role, close_race=gap < 1 / pk.FPS,
        runner_up=int(player[order[1]]) if len(order) > 1 else None,
        support_candidate=int(player[support[0]]), pressure_candidate=int(player[pressure[0]]),
        pressure_eta=eta[pressure[0], 0], pressure_gap=pressure_gap,
        pressure_runner_up=int(player[pressure[1]]) if len(pressure) > 1 else None,
        support_stability=votes.count(support[0]) / len(votes),
        pressure_close_race=bool(pressure_gap < 1 / pk.FPS),
        nearest_candidate=int(player[nearest[0]]))


def lane_distance(point, carrier, target):
    d = target - carrier
    a = np.clip((point - carrier) @ d / (d @ d), 0.1, 0.9)
    return float(np.linalg.norm(point - (carrier + a * d)))


def classify_action(b0, b1, carrier, target, dt, rules=Rules(), *, run=None, receiver_end=None):
    """Use a fixed carrier and a fixed lane. The ball moving towards B earns no credit."""
    finish = np.linalg.norm(b1 - carrier)
    closing = np.linalg.norm(b0 - carrier) - finish
    d0 = lane_distance(b0, carrier, target)
    d1 = lane_distance(b1, carrier, target)
    double = closing >= dt * rules.close_speed and finish <= rules.double_radius
    cover = d0 - d1 >= dt * rules.lane_speed and d1 <= rules.lane_width
    if double and cover:
        action = "combined"
    elif double:
        action = "double"
    elif cover:
        action = "cover"
    elif d0 <= rules.lane_width and d1 <= rules.lane_width:
        action = "keep_cover"
    elif np.linalg.norm(b1 - b0) < dt:
        action = "hold"
    else:
        action = "other"
    # Keep the original six labels for a like-for-like comparison. For unassigned
    # runs check the direction over the last 0.4 s, without looking past t1.
    out = dict(action_v1=action, closing_distance=float(closing), lane_distance0=d0,
               lane_distance1=d1, carrier_distance1=float(finish), already_covering=d0 <= rules.lane_width)
    if run is not None and len(run) >= 2:
        n = min(len(run) - 1, round(0.4 * pk.FPS))
        velocity = (run[-1] - run[-1 - n]) * pk.FPS / n
        future = b1 + np.arange(1, round(rules.lookahead * pk.FPS) + 1)[:, None] * velocity / pk.FPS
        ball_min = min([finish, *np.linalg.norm(future - carrier, axis=1)])
        lane_min = min([d1, *(lane_distance(x, carrier, target) for x in future)])
        out.update(projected_ball_min=float(ball_min), projected_lane_min=float(lane_min))
        ball_run = closing >= dt * rules.close_speed and finish > rules.double_radius >= ball_min
        lane_run = d0 - d1 >= dt * rules.lane_speed and d1 > rules.lane_width >= lane_min
        if action == "other":
            if (receiver_end is not None and np.linalg.norm(b1 - receiver_end) <= rules.mark_radius
                    and np.linalg.norm(b0 - target) - np.linalg.norm(b1 - target) >= dt * rules.close_speed):
                action = "close_receiver"
            elif ball_run and lane_run:
                action = "approach_both"
            elif ball_run:
                action = "approach_ball"
            elif lane_run:
                action = "approach_lane"
    return dict(out, action_type=action)


def _values(targets, def_x, m, vs, sv):
    x, y = targets.T
    if sv is None:
        return vs.at(x, y, m.pitch_length, m.pitch_width)
    k = (def_x[:, None] > x).sum(axis=0)
    return sv.at(x, y, k, m.pitch_length, m.pitch_width)


def simulate_pair(a, b, p0, v0, p1, v1, dt, actual, at_end, baseline="brake", motion=None, context=None):
    """Keep both players on the pitch. Only A and B can change between runs."""
    if baseline == "fitted" and motion is not None:
        alpha, beta, _ = motion
        base_p, base_v = p0 + alpha * v0, beta * v0
    elif baseline == "brake":
        base_p, base_v = p0 + 0.5 * dt * v0, np.zeros_like(v0)
    elif baseline in ("coast", "fitted"):
        base_p, base_v = p0 + dt * v0, v0
    else:
        raise ValueError("Unknown motion baseline")
    if context is not None and baseline == "fitted":
        base_p[[a, b]] = p0[[a, b]] + context[:, :2]
        base_v[[a, b]] = context[:, 2:]
    worlds = {"11": actual}
    for key, replace in (("00", [a, b]), ("10", [b]), ("01", [a])):
        p, v = p1.copy(), v1.copy()
        p[replace], v[replace] = base_p[replace], base_v[replace]
        worlds[key] = at_end(p, v)
    out = dict(baseline_used="coast_fallback" if baseline == "fitted" and motion is None else baseline)
    if context is not None and baseline == "fitted":
        out["baseline_used"] = "context"
    if baseline == "fitted" and motion is not None:
        out.update(motion_alpha=alpha, motion_beta=beta, motion_n=motion[2])
    for suffix in ("", "_forward"):
        e = {key: r["E" + suffix] for key, r in worlds.items()}
        out.update({"E" + key + suffix: value for key, value in e.items()})
        out["marginal_B" + suffix] = e["10"] - e["11"]
        out["synergy" + suffix] = e["10"] + e["01"] - e["11"] - e["00"]
        out["joint" + suffix] = e["00"] - e["11"]
        out["solo_A" + suffix] = e["00"] - e["10"]
        out["solo_B" + suffix] = e["00"] - e["01"]
        # Average each player's contribution over the two possible orders.
        for who in ("A", "B"):
            out["share_" + who + suffix] = out["solo_" + who + suffix] + out["synergy" + suffix] / 2
    if "cells" in actual:
        # A negative interaction can include duplicate coverage. Count only the
        # part both solo runs would have removed in the same grid cell.
        base, a_only, b_only, both = (worlds[key]["cells"] for key in ("00", "10", "01", "11"))
        interaction = a_only + b_only - both - base
        loss = np.maximum(-interaction, 0)
        common = np.maximum(base - np.maximum(a_only, b_only), 0)
        overlap = np.minimum(common, loss)
        out["extra"] = float(np.maximum(interaction, 0).sum())
        out["overlap"] = float(overlap.sum())
        out["other_loss"] = float((loss - overlap).sum())
    out["relative_B"] = out["marginal_B"] / out["E10"] if out["E10"] >= 1 else np.nan
    out["relative_synergy"] = out["synergy"] / out["E00"] if out["E00"] >= 1 else np.nan
    return out


def ranked_routes(m, c, cv, mates, mp, p0, outfield, onside, forward, start, vs, sv, choice_models):
    """Rank the passing options before any supporting defender has been selected."""
    targets = mp[onside][forward]
    prob = start["p_open"][forward]
    values = _values(targets, p0[outfield, 0], m, vs, sv)
    cols = mates[onside][forward]
    beta = choice_models.get(m.match_id) if choice_models else None
    top, weights, choice = routes.rank(c, cv, mp[onside], p0, forward, prob, values, beta)
    return targets, prob, values, cols, beta, top, weights, choice


def evaluate_pair(*, m, ep, t1, c, mates, mp, defenders, outfield, p0, v0, p1, v1,
                  phys, vs, sv, start, actual, at_end, rules=Rules(), motion=None,
                  measured=None, observed_end=None, carrier_velocity=None, choice_models=None):
    t0 = ep["t0"]
    dt = (t1 - t0) / pk.FPS
    if ep["simultaneous"]:
        return {"pair_status": "simultaneous"}
    if ep["subtype"] == "recovery_press":
        return {"pair_status": "recovery"}
    ids = m.pid[defenders]
    first = np.flatnonzero((ids == ep["first_defender"]) & outfield)
    if not len(first):
        return {"pair_status": "first_unavailable"}
    a = int(first[0])

    direct = choose_second(ids, ids[a], outfield, p0, v0, c, None, phys)
    if direct is None:
        return {"pair_status": "no_candidate"}
    i, pressure = direct
    cv = np.zeros(2) if carrier_velocity is None else carrier_velocity
    toward = c - p0
    unit = toward / np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-6)
    onside = ~pk.offside_mask(mp, p0, c[0])
    forward = mp[onside, 0] - c[0] >= rules.min_forward
    situation = dict(approach_A=v0[a] @ unit[a], approach_B=v0[i] @ unit[i],
                     angle_cos=unit[a] @ unit[i], sideline_m=m.pitch_width/2 - abs(c[1]),
                     carrier_dx=cv[0], carrier_toward_B=-cv @ unit[i],
                     behind=int((outfield & (p0[:, 0] > c[0])).sum()),
                     forward_options=int(forward.sum()), period_number=ep.get("period", 1),
                     elapsed_min=ep.get("elapsed_min", t0 / (60 * pk.FPS)), build_up=int(ep.get("phase") == "build_up"))
    if not forward.any():
        return dict(pressure, **situation, pair_status="no_forward_lane")
    targets, prob, values, cols, beta, top, weights, choice = ranked_routes(
        m, c, cv, mates, mp, p0, outfield, onside, forward, start, vs, sv, choice_models)
    j = top[0]
    target, target_col = targets[j], cols[j]
    b, out = choose_second(ids, ids[a], outfield, p0, v0, c, targets[top], phys, rules.role, weights)
    out.update(situation, original_target=int(m.pid[cols[np.argmax(prob * values)]]),
               route_count=len(top), choice_fitted=beta is not None)
    for slot, (k, w) in enumerate(zip(top, weights), 1):
        out[f"route_{slot}"] = int(m.pid[cols[k]])
        out[f"weight_{slot}"] = float(w)
        out[f"choice_{slot}"] = float(choice[k])
    out.update(second_defender=int(ids[b]), target_player=int(m.pid[target_col]),
               target_p_open=prob[j], target_value=values[j],
               pair_detected=bool(m.det[[t0, t1]][:, defenders[[a, b]]].all()),
               target_detected=bool(m.det[t0, target_col]))
    if t1 - t0 < rules.sustain_frames:
        return dict(out, pair_status="too_short")
    if (ep["pp_end"] < t1 or ep.get("regain_time_s", np.inf) <= dt
            or ep.get("shot_time_s", np.nan) <= dt):
        return dict(out, pair_status="ended_early")
    if not np.isfinite(m.xy[t0:t1+1, defenders[[a, b]]]).all():
        return dict(out, pair_status="tracking_gap")

    sign = m.sign(ep["att_team"], ep["period"])
    run = m.xy[t0:t1+1, defenders[b]].astype(float) * sign
    out.update(classify_action(p0[b], p1[b], c, target, dt, rules, run=run,
                               receiver_end=m.xy[t1, target_col] * sign))
    carrier_col = m.col(ep["carrier"])
    path = m.xy[t0:t1+1].astype(float) * sign
    if not np.isfinite(path[:, [carrier_col, target_col]]).all() or not np.isfinite(path[:, defenders]).all():
        return dict(out, pair_status="tracking_gap")
    out["fixed_action"] = out.pop("action_type")
    out.update(movement.live_action(run, path[:, carrier_col], path[:, target_col], path[:, defenders, 0], rules))
    out.update(movement.support_flags(path, defenders[b], defenders[a], path[:, carrier_col],
                                      mates, defenders[outfield], m.pid, m.pitch_length, rules))
    out["action_type"] = movement.label(out)
    out["path_detected"] = bool(m.det[t0:t1+1, [defenders[a], defenders[b], carrier_col, target_col]].all())
    # Move just B. Recomputing offside or the receiver's value here would change the question.
    p, v = p0.copy(), v0.copy()
    p[b], v[b] = p1[b], v1[b]
    after = np.array([phys.p_open(pk.lane_margins(c, q, p, v, phys).min()) for q in targets])
    out["target_p_open_after"] = after[j]
    out["lane_impact"] = float((prob - after) @ values)
    out["weighted_lane_gain"] = float(weights @ (prob[top] - after[top]))
    route_paths = path[:, cols[top]]
    if np.isfinite(route_paths).all():
        out.update(movement.participants(path, defenders[outfield], defenders[a], defenders[b],
                   carrier_col, cols[top], weights, m.pid, m.det[t0:t1+1], rules, defenders))
    fit = models.coefficients(motion or {}, m.match_id, t1 - t0) if rules.baseline == "fitted" else None
    context = models.contextual_motion(motion, m, ep, defenders[[a,b]], t1-t0, fit)
    out.update(simulate_pair(a, b, p0, v0, p1, v1, dt, actual, at_end, rules.baseline, fit, context))
    if measured is not None:
        # Keep x, the offside line and the defensive weights fixed. Only remove B's reach.
        absent = p1.copy()
        absent[b, 1] = 1e6
        out["escape1_without"] = observed_end(absent, v1)["E"]
        out["space_taken"] = out["escape1_without"] - measured["E"]
        observed = simulate_pair(a, b, p0, v0, p1, v1, dt, measured, observed_end, rules.baseline, fit, context)
        for key in ("E00", "E10", "E01", "E11", "joint", "marginal_B", "synergy", "relative_B"):
            out[key + "_actual"] = observed[key]
    return dict(out, pair_status="ok")
