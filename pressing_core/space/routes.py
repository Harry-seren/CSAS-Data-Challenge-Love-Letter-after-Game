"""Choice of receiver conditional on attempting a pass to an available teammate."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from . import press_kit as pk


def features(c, velocity, mates, defenders):
    delta = mates - c
    length = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(length[:, None], 0.1)
    free = np.linalg.norm(mates[:, None] - defenders, axis=2).min(axis=1)
    return np.column_stack((length / 20, (length / 20)**2, direction[:, 0],
                            np.abs(direction[:, 1]), direction @ velocity / 5,
                            np.minimum(free, 12) / 5, delta[:, 0] / 20,
                            np.abs(mates[:, 1]) / 30, c[0] * direction[:, 0] / 50))


def samples(m, events, episodes):
    targets = events.loc[events.event_type.eq("player_possession")
                         & events.end_type.eq("pass")].set_index("event_id").player_targeted_id
    rows = []
    for p in episodes.itertuples():
        t = p.t0
        target = targets.get(p.pp_event_id, np.nan)
        if not np.isfinite(target) or t >= m.n_frames or p.carrier not in m.pid:
            continue
        sign = m.sign(p.att_team, p.period)
        xy = m.xy[t].astype(float) * sign
        cv = m.vel[t, m.col(p.carrier)].astype(float) * sign
        c = xy[m.col(p.carrier)]
        ready = np.isfinite(xy).all(1) & np.isfinite(m.vel[t]).all(1)
        defenders = xy[ready & (m.team == p.def_team)]
        mates = np.flatnonzero(ready & (m.team == p.att_team) & (m.pid != p.carrier))
        if not ready[m.col(p.carrier)] or len(defenders) < 9 or len(mates) < 8:
            continue
        mates = mates[~pk.offside_mask(xy[mates], defenders, c[0])]
        chosen = m.pid[mates] == target
        if chosen.any() and len(mates) >= 2:
            rows.append(np.column_stack((features(c, cv, xy[mates], defenders), chosen,
                                         np.arange(len(mates)) == 0)))
    return np.vstack(rows) if rows else np.empty((0, 11))


def fit(bank, exclude):
    sources = [s for mid, s in bank.items() if mid != exclude and len(s)]
    if not sources:
        return None
    table = np.vstack(sources)
    x, y = table[:, :-2], table[:, -2]
    first = np.flatnonzero(table[:, -1])
    if len(first) < 30:
        return None
    group = np.cumsum(table[:, -1].astype(int)) - 1

    def loss(beta):
        scores = x @ beta
        scores -= np.maximum.reduceat(scores, first)[group]
        prob = np.exp(scores)
        prob /= np.add.reduceat(prob, first)[group]
        return -np.log(prob[y > 0]).sum() + beta @ beta, x.T @ (prob - y) + 2 * beta

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    return fit.x if fit.success else None


def rank(c, velocity, mates, defenders, forward, p_open, value, beta):
    choice = (softmax(features(c, velocity, mates, defenders) @ beta)[forward]
              if beta is not None else np.full(len(value), np.nan))
    base = p_open * value
    danger = base * choice if beta is not None else base
    top = np.argsort(-danger, kind="stable")[:3]
    w = danger[top]
    weights = w / w.sum() if w.sum() > 0 else np.full(len(top), 1 / len(top))
    return top, weights, choice


def validate(pairs, events):
    """Official passing options are a comparison, not labels of tactical intent."""
    options = events[events.event_type.eq("passing_option")]
    by_event = {key: d for key, d in options.groupby("associated_player_possession_event_id")}
    targets = events[events.event_type.eq("player_possession")].set_index("event_id").player_targeted_id
    rows = []
    for p in pairs.itertuples():
        opts = by_event.get(p.pp_event_id)
        seen = set()
        if opts is not None:
            seen = set(opts.loc[(opts.frame_start <= p.t0) & (opts.frame_end >= p.t0), "player_id"])
        target = targets.get(p.pp_event_id, np.nan)
        rows.append(dict(pp_event_id=p.pp_event_id, listed_at_start=p.target_player in seen,
                         old_listed_at_start=p.original_target in seen,
                         top3_listed=any(getattr(p, f"route_{j}", None) in seen for j in range(1,4)),
                         actual_pass_hit=p.target_player == target if np.isfinite(target) else np.nan,
                         old_pass_hit=p.original_target == target if np.isfinite(target) else np.nan))
    return rows
