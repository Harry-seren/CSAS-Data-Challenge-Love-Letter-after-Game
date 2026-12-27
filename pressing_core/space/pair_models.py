"""Match-held-out estimates for a second on-ball engagement and background motion."""
import numpy as np
import pandas as pd
from scipy.special import expit

from . import press_kit as pk
from . import routes

FEATURES = ["pressure_eta", "pressure_gap", "x0", "y0", "n_def_5m", "d_min0"]


CONTEXT = ["approach_A", "approach_B", "angle_cos", "sideline_m", "carrier_dx",
           "carrier_toward_B", "behind", "forward_options", "elapsed_min", "score_diff", "build_up"]


def predict(x, y, train):
    """Ridge logistic regression, with scaling learned only on the training games."""
    mean, spread = x[train].mean(axis=0), x[train].std(axis=0)
    spread[spread < 1e-6] = 1
    z = np.column_stack((np.ones(len(x)), (x - mean) / spread))
    a = z[train]
    beta = np.zeros(a.shape[1])
    penalty = np.diag([0] + [1] * (len(beta) - 1))
    for _ in range(40):
        p = expit(a @ beta)
        h = a.T @ ((p * (1 - p))[:, None] * a) + penalty
        step = np.linalg.solve(h, a.T @ (p - y[train]) + penalty @ beta)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return expit(z[~train] @ beta)


def join_cutoff(ref, features=FEATURES, estimate=predict):
    """Maximise F1 on held-out training matches. Keep ties together."""
    matches = np.sort(ref.match_id.unique())
    if len(matches) < 2:
        return np.nan
    x = ref[features].to_numpy(float)
    y = ref.joined.to_numpy(float)
    p = np.zeros(len(ref))
    for fold in np.array_split(matches, min(5, len(matches))):
        train = ~ref.match_id.isin(fold).to_numpy()
        if len(np.unique(y[train])) < 2:
            return np.nan
        p[~train] = estimate(x, y, train)
    order = np.argsort(-p)
    ends = np.flatnonzero(np.r_[np.diff(p[order]) != 0, True])
    hits = np.cumsum(y[order])[ends]
    f1 = 2 * hits / (ends + 1 + y.sum())
    return float(p[order[ends[f1.argmax()]]])


def score_join(pairs, reference=None, *, features=None, estimate=predict):
    """Score with t0 variables only. Never fit a prediction on its own match."""
    if features is None:
        pool = pairs if reference is None else reference
        basic = score_join(pairs, reference, features=FEATURES)
        if not set(CONTEXT).issubset(pairs) or not set(CONTEXT).issubset(pool):
            return basic
        result = score_join(pairs, reference, features=FEATURES + CONTEXT)
        result["join_probability_basic"] = basic.join_probability
        result["join_model"] = np.where(result.join_probability.notna(), "context", "unavailable")
        fallback = result.join_probability.isna() & basic.join_probability.notna()
        if fallback.any():
            result.loc[fallback, "join_model"] = "basic"
            for field in ["join_probability", "join_base_rate", "join_cutoff", "identity_confidence",
                          "identity_n", "predict_join", "predicted_presser"]:
                result.loc[fallback, field] = basic.loc[fallback, field]
        return result
    result = pairs.copy()
    for field in ("join_probability", "join_base_rate", "identity_confidence", "identity_n", "join_cutoff"):
        result[field] = np.nan
    pool = pairs if reference is None else reference
    required = set(features) | {"match_id", "joined", "pressure_candidate"}
    if result.empty or not required.issubset(result) or not (required | {"next_presser"}).issubset(pool):
        result["predict_join"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
        result["predicted_presser"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
        return result
    pool = pool.dropna(subset=features + ["joined"])
    cutoffs = {}
    eligible = pairs.dropna(subset=features)
    # A different defender already pressuring at t0 is outside this forecast.
    eligible = eligible[eligible.joined.notna()]
    for mid, block in eligible.groupby("match_id"):
        ref = pool[pool.match_id.ne(mid)]
        if reference is None and "edition" in ref:
            ref = ref[ref.edition.eq(block.edition.iloc[0])]
        if ref.joined.nunique() != 2:
            continue
        x = np.vstack([ref[features].to_numpy(float), block[features].to_numpy(float)])
        y = np.r_[ref.joined.to_numpy(float), np.zeros(len(block))]
        train = np.arange(len(y)) < len(ref)
        result.loc[block.index, "join_probability"] = estimate(x, y, train)
        result.loc[block.index, "join_base_rate"] = ref.joined.mean()
        key = tuple(sorted(ref.match_id.unique()))
        if key not in cutoffs:
            cutoffs[key] = join_cutoff(ref, features, estimate)
        result.loc[block.index, "join_cutoff"] = cutoffs[key]
        # Conditional accuracy for a unique second presser, smoothed by one hit and one miss.
        known = ref.dropna(subset=["next_presser"])
        for close in (True, False):
            sample = known[known.pressure_gap.lt(1 / pk.FPS).eq(close)]
            if sample.empty:
                continue
            idx = block.index[block.pressure_gap.lt(1 / pk.FPS).eq(close)]
            hits = sample.pressure_candidate.eq(sample.next_presser).sum()
            result.loc[idx, "identity_confidence"] = (hits + 1) / (len(sample) + 2)
            result.loc[idx, "identity_n"] = len(sample)
    result["predict_join"] = result.join_probability.astype("Float64").ge(result.join_cutoff.astype("Float64"))
    result["predicted_presser"] = result.pressure_candidate.where(result.predict_join.eq(True))
    return result


class MotionBank(dict):
    def __init__(self):
        super().__init__()
        self.choices = {}
        self.context = {}
        self.displacement_sq = {}
        self.fitted = {}


def motion_features(m, ep, cols):
    t = ep["t0"]
    sign = m.sign(ep["att_team"], ep["period"])
    xy = m.xy[t].astype(float) * sign
    pos = xy[cols]
    vel = m.vel[t, cols].astype(float) * sign
    ball = xy[m.col(ep["carrier"])]
    team = m.team == ep["def_team"]
    team &= np.isfinite(xy).all(1) & np.isfinite(m.vel[t]).all(1)
    centre = xy[team].mean(0)
    drift = m.vel[t, team].mean(0) * sign
    role = m.players.loc[m.pid[cols], "position_group"].fillna("")
    n = len(pos)
    return np.column_stack((np.ones(n), vel / 4, pos / [50, 33], (ball - pos) / 10,
                            (centre - pos) / 20, np.tile(drift / 3, (n, 1)),
                            role.str.contains("Defender|Back").to_numpy(float),
                            role.str.contains("Midfield").to_numpy(float),
                            np.full(n, ep.get("phase") == "build_up"),
                            np.full(n, ep.get("phase") == "finish")))


def background_stats(m, ev, episodes, horizon=10, bank=None):

    """Sufficient statistics for a velocity-only projection at each 0.1 s horizon."""
    stats = np.zeros((horizon + 1, 4))
    keep = ev[ev.event_type.eq("on_ball_engagement")]
    involved = keep.groupby("associated_player_possession_event_id").player_id.agg(set).to_dict()
    outfield = ~pk.goalkeeper_columns(m)
    if bank is not None:
        bank.choices[m.match_id] = routes.samples(m, ev, episodes)
    for ep in episodes.to_dict("records"):
        t = ep["t0"]
        if ep["simultaneous"] or ep["subtype"] == "recovery_press" or t >= m.n_frames:
            continue
        n = min(pk.observation_frames(ep, horizon), m.n_frames - t - 1)
        if n < 1 or ep["carrier"] not in m.pid:
            continue
        start = m.xy[t]
        nearby = np.linalg.norm(start - start[m.col(ep["carrier"])], axis=1) <= 15
        cols = np.flatnonzero(nearby & outfield & (m.team == ep["def_team"]))
        excluded = involved.get(ep["pp_event_id"], set())
        cols = [i for i in cols if m.pid[i] not in excluded]
        if not cols or not np.isfinite(m.vel[t, cols]).all(1).any():
            continue
        window = slice(t, t+n+1)
        v = m.vel[window][:, cols].astype(float)
        xy = m.xy[window][:, cols].astype(float)
        observed = np.logical_and.accumulate(m.det[window][:, cols], axis=0)
        ok = observed & (m.period[window, None] == ep["period"])
        ok &= np.isfinite(xy).all(2) & np.isfinite(v).all(2) & np.isfinite(v[0]).all(1)
        if bank is not None:
            x = motion_features(m, ep, cols)
            q = x.shape[1]
            if m.match_id not in bank.context:
                bank.context[m.match_id] = np.zeros((horizon+1, q, q+4))
                bank.displacement_sq[m.match_id] = np.zeros(horizon+1)
            cross = bank.context[m.match_id]
            sign = m.sign(ep["att_team"], ep["period"])
            for h in range(1, n+1):
                mask = ok[h] & np.isfinite(x).all(1)
                if mask.any():
                    target = np.column_stack((xy[h] - xy[0], v[h])) * sign
                    cross[h] += x[mask].T @ np.column_stack((x[mask], target[mask]))
                    bank.displacement_sq[m.match_id][h] += np.square(target[mask, :2]).sum()
        terms = [np.ones_like(ok), np.broadcast_to((v[0]**2).sum(1), ok.shape),
                 ((xy - xy[0]) * v[0]).sum(2), (v * v[0]).sum(2)]
        for j, term in enumerate(terms):
            stats[1:n+1, j] += np.where(ok[1:], term[1:], 0).sum(1)
    return stats


def contextual_coefficients(bank, match_id, frames):
    if not getattr(bank, "context", None):
        return None
    key = (match_id if match_id in bank else None, frames)
    if key not in bank.fitted:
        parts = [s[frames] for game, s in bank.context.items() if game != match_id and frames < len(s)]
        if not parts:
            return None
        stats = np.sum(parts, axis=0)
        q = len(stats)
        if stats[0, 0] < max(100, 10*q):
            return None
        penalty = np.diag([0.] + [8.] * (q-1))
        bank.fitted[key] = np.linalg.solve(stats[:, :q] + penalty, stats[:, q:])
    return bank.fitted[key]


def contextual_motion(bank, m, ep, cols, frames, fallback):
    """Predict both defenders using only t0, excluding the current game from every fit."""
    if fallback is None:
        return None
    coef = contextual_coefficients(bank, m.match_id, frames)
    if coef is None:
        return None
    output = motion_features(m, ep, cols) @ coef
    if not np.isfinite(output).all():
        return None
    # Limit extreme extrapolations for players outside the training neighbourhood.
    for vec, cap in ((output[:, :2], frames * 10 / pk.FPS), (output[:, 2:], 10)):
        vec *= np.minimum(1., cap / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-6))
    return output


def coefficients(bank, mid, frames):
    samples = [s[frames] for game, s in bank.items() if game != mid and frames < len(s)]
    if not samples:
        return None
    n, den, disp, vel = np.sum(samples, axis=0)
    if n < 30 or den <= 0:
        return None
    return float(disp / den), float(vel / den), int(n)
