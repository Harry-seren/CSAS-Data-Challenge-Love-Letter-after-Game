"""Measure movement in the attacker's frame, with both ends of the pass moving."""
import numpy as np

from . import press_kit as pk


def longest(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, dtype=int), 0])
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1), initial=0))


def required_width(distance, gain, speed, dt, frames):
    """Smallest radius containing an entire streak with the required active gain."""
    elapsed = np.arange(1, len(gain)) / pk.FPS
    values = np.where(gain[1:] + 1e-8 >= speed * elapsed, distance[1:], np.inf)
    if len(values) < frames:
        return np.inf
    return float(np.lib.stride_tricks.sliding_window_view(values, frames).max(1).min())


def distances(player, carrier, receiver):
    delta = receiver - carrier
    den = np.maximum((delta * delta).sum(axis=1), 1e-12)
    t = np.clip(((player - carrier) * delta).sum(axis=1) / den, .1, .9)
    return np.linalg.norm(player - carrier - t[:, None] * delta, axis=1)


def live_action(run, carrier, target, defenders_x, rules):
    """Distance gained by B versus standing still, measured against the same live endpoints."""
    n = rules.sustain_frames
    dt = (len(run) - 1) / pk.FPS
    second_last = np.sort(defenders_x, axis=1)[:, -2]
    allowed = ((target[:, 0] - carrier[:, 0] >= rules.min_forward)
               & (target[:, 0] <= np.maximum(0, second_last)))
    lane = distances(run, carrier, target)
    lane_gain = distances(run[0], carrier, target) - lane
    ball = np.linalg.norm(run - carrier, axis=1)
    ball_gain = np.linalg.norm(run[0] - carrier, axis=1) - ball
    inside = allowed & (lane <= rules.lane_width)
    elapsed = np.arange(len(run)) / pk.FPS
    pressing = (ball <= rules.double_radius) & (ball_gain + 1e-8 >= rules.close_speed * elapsed)
    cutting = inside & (lane_gain + 1e-8 >= rules.lane_speed * elapsed)
    # Count post-start frames only. A moving carrier cannot turn a stationary B into a presser.
    double = longest(pressing[1:]) >= n
    cover = longest(cutting[1:]) >= n
    maintained = bool(inside.all())
    sweep = {}
    for speed in (.5, 1., 1.5):
        sweep[f"ball_width_{speed:g}"] = required_width(ball, ball_gain, speed, dt, n)
        sweep[f"lane_width_{speed:g}"] = required_width(np.where(allowed, lane, np.inf), lane_gain, speed, dt, n)
    return dict(live_double=double, live_cover=cover, live_keep=maintained, **sweep,
                lane_available_s=allowed[1:].sum() / pk.FPS,
                lane_covered_s=inside[1:].sum() / pk.FPS,
                lane_longest_s=longest(inside[1:]) / pk.FPS,
                lane_at_end=bool(inside[-1]), live_ball_end=ball[-1],
                live_lane_end=lane[-1] if allowed[-1] else np.nan,
                live_lane_gain=lane_gain[-1] if allowed[-1] else np.nan)


def support_flags(path, b, a, carrier, attackers, defenders, ids, length, rules):
    """Geometric cues. A player can protect depth and narrow the block at once."""
    n = rules.sustain_frames
    dt = (len(path) - 1) / pk.FPS
    run = path[:, b]
    marks = []
    for j in attackers:
        other = path[:, j]
        if not np.isfinite(other).all():
            continue
        dist = np.linalg.norm(run - other, axis=1)
        gain = np.linalg.norm(run[0] - other, axis=1) - dist
        shadow = (dist[0] <= rules.mark_radius and np.linalg.norm(other[-1] - other[0]) >= dt
                  and np.linalg.norm((run[-1] - run[0]) - (other[-1] - other[0])) < dt)
        near = dist[1:] <= rules.mark_radius
        if longest(near & (gain[1:] + 1e-8 >= np.arange(1, len(path)) / pk.FPS * rules.close_speed)) >= n or (shadow and near.all()):
            marks.append((dist[1:].mean(), int(ids[j])))

    # The centre of the other outfield defenders does not move with B.
    mates = defenders[defenders != b]
    centre = path[:, mates].mean(1)
    gain = np.linalg.norm(run[0] - centre[-1]) - np.linalg.norm(run[-1] - centre[-1])
    radius = np.linalg.norm(path[:, defenders] - path[:, defenders].mean(1, keepdims=True), axis=2).mean(1)
    compact = gain >= dt * rules.close_speed and radius[-1] < radius[0]
    first = path[:, a]
    goal = np.array([length / 2, 0.])
    direction = goal - carrier
    direction /= np.maximum(1e-6, np.linalg.norm(direction, axis=1, keepdims=True))
    along = ((run - first) * direction).sum(1)
    side = np.linalg.norm(run - first - along[:, None] * direction, axis=1)
    behind = (along >= 2) & (along <= 12) & (side <= 4) & (run[:, 0] > carrier[:, 0])
    return dict(marked_player=min(marks)[1] if marks else None, marking=bool(marks),
                depth_cover=bool(behind[-n:].all()), compacting=bool(compact),
                centre_gain=float(gain), radius_change=float(radius[-1] - radius[0]))


def participants(path, defenders, first, selected, carrier, targets, weights, ids, detected, rules, back_line=None, details=False):
    """Count observed contributors independently of the starting forecast."""
    cols = np.asarray([j for j in defenders if j != first], dtype=int)
    elapsed = np.arange(1, len(path))[:, None] / pk.FPS
    n = rules.sustain_frames
    runs = path[:, cols]
    ball = path[:, carrier, None]
    visible = detected[:, cols] & detected[:, carrier, None]
    chosen = None if selected is None else np.flatnonzero(cols == selected)[0]

    def sustained(mask):
        return np.lib.stride_tricks.sliding_window_view(mask, n, axis=0).all(-1).any(0)

    distance = np.linalg.norm(runs - ball, axis=2)
    gain = np.linalg.norm(runs[0] - ball, axis=2) - distance
    surge = (distance[1:] <= rules.double_radius) & (gain[1:] + 1e-8 >= rules.close_speed * elapsed)
    active = sustained(surge & visible[1:] & visible[0])
    possible = sustained(surge)
    coverage = np.zeros(len(cols))
    cut = np.zeros(len(cols), dtype=bool)
    kept = np.zeros_like(cut)
    cut_ids = [[] for _ in cols]
    out = {}
    line = defenders if back_line is None else back_line
    offside = np.maximum(0, np.sort(path[:, line, 0], axis=1)[:, -2])
    for i, (target, weight) in enumerate(zip(targets, weights), 1):
        end = path[:, target, None]
        delta = end - ball
        ok = (delta[:, 0, 0] >= rules.min_forward) & (end[:, 0, 0] <= offside)
        def lane_dist(run):
            diff = run - ball
            frac = np.sum(diff * delta, axis=2) / np.maximum(1e-9, np.sum(delta**2, axis=2))
            return np.linalg.norm(diff - np.clip(frac, .1, .9)[:, :, None] * delta, axis=2)
        lane = lane_dist(runs)
        inside = ok[1:, None] & (lane[1:] <= rules.lane_width)
        advance = (lane_dist(runs[0]) - lane)[1:]
        cutting = inside & (advance + 1e-8 >= rules.lane_speed * elapsed)
        seen = visible & detected[:, target, None]
        confirmed = sustained(cutting & seen[1:] & seen[0])
        cut |= confirmed
        kept |= (ok[0] & (lane[0] <= rules.lane_width) & inside.all(0) & seen.all(0))
        for k in np.flatnonzero(confirmed):
            cut_ids[k].append(int(ids[target]))
        possible |= sustained(cutting)
        coverage += weight * (inside & seen[1:]).mean(0)
        if chosen is not None:
            out[f"covered_s_{i}"] = inside[:, chosen].sum() / pk.FPS
    participants = active | cut
    if details:
        return [dict(player=int(ids[j]), double=bool(active[k]), cut=bool(cut[k]),
                     keep=bool(kept[k]), cut_targets=cut_ids[k],
                     uncertain=bool(possible[k] and not participants[k]),
                     visible=bool(visible[:, k].all()), coverage=float(coverage[k]) if len(targets) else None)
                for k, j in enumerate(cols)]
    count = int(participants.sum())
    unconfirmed = int((possible & ~participants).sum())
    group = ("multiple" if count >= 2 else "uncertain" if unconfirmed else
             "one" if count else "none_observed")
    out.update(support_group=group, observed_support_n=count, unconfirmed_n=unconfirmed,
               observed_support_ids=",".join(map(str, ids[cols[participants]])),
               selected_active=bool(participants[chosen]), selected_double=bool(active[chosen]),
               selected_cover=bool(cut[chosen]), selected_uncertain=bool(possible[chosen] and not participants[chosen]),
               weighted_coverage=coverage[chosen],
               support_evidence=",".join(f"{ids[col]}:{int(a)}:{int(b)}:{w:.3f}"
                                         for col, a, b, w in zip(cols, active, cut, coverage)))
    return out


def label(row):
    if row["live_double"] and row["live_cover"]:
        return "combined"
    if row["live_double"]:
        return "double"
    if row["live_cover"]:
        return "cover"
    if row["live_keep"]:
        return "keep_cover"
    for flag in ("marking", "depth_cover", "compacting"):
        if row.get(flag):
            return flag
    old = row["fixed_action"]
    if old in ("double", "cover", "combined", "keep_cover", "close_receiver"):
        return "original_only"
    return old
