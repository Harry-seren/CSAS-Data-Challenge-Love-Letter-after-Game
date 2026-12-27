"""Review an actual press, then vary only the runs of its observed participants."""
from itertools import combinations
import json
from math import comb

import numpy as np

from . import coordination, movement, pair_models, press_kit as pk


def allocate(players, space):
    """Exact Shapley allocation. Evaluate each distinct group of runs only once."""
    n = len(players)
    if n < 1 or len(set(players)) != n:
        raise ValueError("Provide distinct participants")
    values = {frozenset(g): space(frozenset(g))
              for k in range(n + 1) for g in combinations(players, k)}
    base = values[frozenset()]
    gain = base - values[frozenset(players)]
    solo = {i: base - values[frozenset([i])] for i in players}
    shares = {}
    for i in players:
        shares[i] = sum((e - values[group | {i}]) / (n * comb(n - 1, len(group)))
                        for group, e in values.items() if i not in group)
    if not np.isclose(sum(shares.values()), gain, atol=1e-8):
        raise ArithmeticError("Player contributions do not add up")
    return base, gain, gain - sum(solo.values()), solo, shares


def credit(players, m, ep, frames, defenders, p0, v0, p1, v1, measured, observed_end, motion):
    """Other players, including the carrier, stay at their tracked endpoint."""
    index = {int(m.pid[col]): i for i, col in enumerate(defenders)}
    loc = np.array([index[i] for i in players])
    fit = pair_models.coefficients(motion or {}, m.match_id, frames)
    context = pair_models.contextual_motion(motion, m, ep, defenders[loc], frames, fit)
    pos, vel = p1.copy(), v1.copy()
    if context is None:
        alpha, beta = fit[:2] if fit is not None else (frames / pk.FPS, 1.)
        pos[loc], vel[loc] = p0[loc] + alpha * v0[loc], beta * v0[loc]
        reference = "fitted" if fit is not None else "coast"
    else:
        pos[loc], vel[loc] = p0[loc] + context[:, :2], context[:, 2:]
        reference = "context"

    def space(actual):
        if len(actual) == len(players):
            return measured["E"]
        p, v = pos.copy(), vel.copy()
        use = [index[i] for i in actual]
        p[use], v[use] = p1[use], v1[use]
        return observed_end(p, v)["E"]

    base, gain, synergy, solo, shares = allocate(players, space)
    result = dict(E_reference=base, group_gain=gain, group_size=len(players),
                  group_synergy=synergy if len(players) > 1 else None, reference=reference)
    return result, solo, shares


def action(records):
    """A single play can have both a double and a cut by different people."""
    extra = [r for r in records if not r["initial"]]
    double = any(r["double"] for r in extra)
    cut = any(r["cut"] for r in extra)
    if double and cut:
        return "combined"
    if double or cut:
        return "double" if double else "cover"
    if any(r["uncertain"] for r in extra):
        return "uncertain"
    if any(r["keep"] for r in extra):
        return "keep_cover"
    return "none_observed"


def review(*, m, ep, t1, c, mates, mp, defenders, outfield, p0, v0, p1, v1,
           vs, sv, start, measured, observed_end, carrier_velocity, rules, motion,
           choice_models, **_):
    t0 = ep["t0"]
    frames = t1 - t0
    if measured is None or frames < rules.sustain_frames:
        return {"review_status": "tracking_gap" if measured is None else "short_window"}
    initial = {int(i) for i in ep["initial_ids"].split(",")}
    field = defenders[outfield]
    if not initial.issubset(m.pid[field]):
        return {"review_status": "first_unavailable"}
    carrier = m.col(ep["carrier"])
    a = m.col(ep["first_defender"])
    path = m.xy[t0:t1+1].astype(float) * m.sign(ep["att_team"], ep["period"])
    detected = m.det[t0:t1+1]
    onside = ~pk.offside_mask(mp, p0, c[0])
    forward = mp[onside, 0] - c[0] >= rules.min_forward
    targets, weights = [], []
    if forward.any():
        _, _, _, cols, _, top, weights, _ = coordination.ranked_routes(
            m, c, carrier_velocity, mates, mp, p0, outfield, onside, forward,
            start, vs, sv, choice_models)
        targets = cols[top]
    if not np.isfinite(path[:, [carrier, *defenders, *targets]]).all():
        return {"review_status": "tracking_gap"}
    records = movement.participants(path, field, a, None, carrier, targets, weights,
                                    m.pid, detected, rules, defenders, details=True)
    for row in records:
        row["initial"] = row["player"] in initial
        if row["initial"]:
            continue
        b = m.col(row["player"])
        # Auxiliary positioning cues may coexist. Require tracked runs for individual labels.
        if row["visible"]:
            near = mates[detected[:, mates].all(0)]
            flags = movement.support_flags(path, b, a, path[:, carrier], near,
                                           field, m.pid, m.pitch_length, rules)
            row.update(marking=flags["marking"], marked_player=flags["marked_player"],
                       depth_cover=flags["depth_cover"] if len(initial) == 1 and detected[:, a].all() else None,
                       compacting=flags["compacting"])
    records.insert(0, dict(player=int(ep["first_defender"]), initial=True,
                           visible=bool(detected[:, [carrier, a]].all())))
    support = [r for r in records if not r["initial"]]
    active = [r["player"] for r in support if r["double"] or r["cut"]]
    uncertain = sum(r["uncertain"] for r in support)
    participants = sorted(initial.union(active))
    info = dict(review_status="ok", group_action=action(records),
                active_ids=",".join(map(str, active)), active_n=len(active),
                uncertain_n=uncertain, initial_n=len(initial), routes_checked=len(targets))
    # The ball and all attributed defenders must be detected at both endpoints.
    cols = [carrier, *(m.col(i) for i in participants)]
    if not detected[[0, -1]][:, cols].all():
        info["credit_status"] = "endpoint_unseen"
    elif uncertain:
        info["credit_status"] = "uncertain"
    else:
        result, solos, shares = credit(participants, m, ep, frames, defenders, p0, v0, p1, v1,
                                       measured, observed_end, motion)
        info.update(result, credit_status="ok")
        for r in records:
            if r["player"] in shares:
                r.update(solo=float(solos[r["player"]]), credit=float(shares[r["player"]]))
    info["players_json"] = json.dumps(records, separators=(",", ":"), allow_nan=False)
    return info


def analyze(**kwargs):
    # Compute the review without any selected B. Keep the preselected pair in separate columns.
    observed = review(**kwargs)
    comparison = coordination.evaluate_pair(**kwargs)
    return {**comparison, **observed}
