"""Outcomes of the ball carrier's own possession, evaluated after scoring."""
import numpy as np
import pandas as pd


PASS_FIELDS = ["pass_outcome", "pass_direction", "pass_epv_total"]
EVENT_COLUMNS = ["event_id", "event_type", "match_id", *PASS_FIELDS]
DIRECTIONS = {"forward": "forward", "backward": "backward",
              "sideway_left": "sideways", "sideway_right": "sideways"}


def possession_passes(events, match_id):
    """Match on possession ID within a game. A teammate's next pass belongs to another episode."""
    rows = events.loc[events.event_type.eq("player_possession"), EVENT_COLUMNS].copy()
    if not rows.match_id.eq(match_id).all() or rows.event_id.isna().any():
        raise ValueError(f"Invalid possession identifiers for match {match_id}")
    rows["episode"] = str(match_id) + ":" + rows.event_id.astype(str)
    return rows.set_index("episode", verify_integrity=True)[PASS_FIELDS]


def pass_check(presses, *, by=()):
    """Direction and value use separate available-case counts among successful passes."""
    scored = presses.loc[presses.score_status.eq("scored")].copy()
    if scored.episode.duplicated().any() or scored.second_gain.isna().any():
        raise ValueError("Expected one measured gain per scored episode")
    scored["impact"] = np.where(scored.second_gain.gt(0), "closed_space", "no_space_reduction")
    success = scored.pass_outcome.eq("successful").fillna(False)
    direction = scored.pass_direction.where(success).map(DIRECTIONS)
    scored["success"] = success
    scored["known_direction"] = direction.notna()
    for name in ("forward", "sideways", "backward"):
        scored[name] = direction.eq(name)
    scored["epv"] = pd.to_numeric(scored.pass_epv_total.where(success), errors="coerce")
    scored["epv"] = scored.epv.where(np.isfinite(scored.epv))
    groups = scored.groupby(["edition", *by, "impact"], dropna=False)
    table = groups.agg(
        matches=("match_id", "nunique"), doubles=("episode", "size"),
        successful_passes=("success", "sum"), direction_n=("known_direction", "sum"),
        forward_n=("forward", "sum"), sideways_n=("sideways", "sum"), backward_n=("backward", "sum"),
        epv_n=("epv", "count"), mean_pass_epv=("epv", "mean"), median_pass_epv=("epv", "median"),
    ).reset_index()
    denom = table.direction_n.where(table.direction_n.gt(0))
    for name in ("forward", "sideways", "backward"):
        table[name + "_pct"] = 100 * table[name + "_n"] / denom
    return table
