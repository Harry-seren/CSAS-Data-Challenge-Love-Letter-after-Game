import numpy as np
import pandas as pd
import pytest

from pass_check import pass_check, possession_passes
from run import lane_type


def test_new_lane_requires_start_outside_the_boundary():
    assert lane_type(1.5, 1.5) == "maintained"
    assert lane_type(1.501, 1.5) == "new"
    assert lane_type(np.nan, 1.5) is None


def test_pass_belongs_to_the_same_possession_in_the_same_game():
    events = pd.DataFrame({
        "event_id": ["8_1", "8_2", "9_1"],
        "event_type": ["player_possession", "player_possession", "on_ball_engagement"],
        "match_id": 5, "pass_outcome": [None, "successful", None],
        "pass_direction": [None, "forward", None], "pass_epv_total": [np.nan, .03, np.nan],
    })
    result = possession_passes(events, 5)
    assert result.index.tolist() == ["5:8_1", "5:8_2"]
    assert result.loc["5:8_1"].isna().all()
    assert result.at["5:8_2", "pass_epv_total"] == .03
    with pytest.raises(ValueError):
        possession_passes(events, 6)
    with pytest.raises(ValueError):
        possession_passes(pd.concat([events, events]), 5)


def test_direction_and_epv_use_available_successful_passes():
    df = pd.DataFrame([
        (1, "successful", "forward", .2),
        (1, "successful", "sideway_left", np.nan),
        (1, "successful", "sideway_right", -.2),
        (1, "successful", "backward", .1),
        (1, "successful", None, 0.),
        (1, "unsuccessful", "forward", 4.),
        (0, "successful", "forward", np.nan),
        (-1, "offside", None, -1.),
        (np.nan, "successful", "backward", 1.),
    ], columns=["second_gain", "pass_outcome", "pass_direction", "pass_epv_total"])
    df = df.assign(episode=df.index, match_id=1, edition="L",
                   score_status=np.where(df.second_gain.notna(), "scored", "simultaneous"))
    result = pass_check(df).set_index("impact")
    pos = result.loc["closed_space"]
    assert (pos.doubles, pos.successful_passes, pos.direction_n) == (6, 5, 4)
    assert (pos.forward_pct, pos.sideways_pct, pos.backward_pct) == (25., 50., 25.)
    assert pos.epv_n == 4 and pos.mean_pass_epv == pytest.approx(.025)
    other = result.loc["no_space_reduction"]
    assert other.doubles == 2 and other.forward_pct == 100.
    assert other.epv_n == 0 and pd.isna(other.mean_pass_epv)
    no_passes = pass_check(df[df.pass_outcome.eq("offside")])
    assert no_passes.direction_n.item() == 0 and pd.isna(no_passes.forward_pct.item())
    assert pass_check(df[df.score_status.eq("simultaneous")]).empty
