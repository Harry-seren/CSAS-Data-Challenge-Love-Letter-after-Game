import gzip
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from run import first_engagement_ends, label_press, second_gain, team_ranking
import online_data


def runner(player, double=False, cut=False, uncertain=False):
    return dict(player=player, double=double, cut=cut, uncertain=uncertain)


def test_classifies_observed_double_and_keeps_ties_unordered():
    single = label_press({1}, [runner(2)])
    double = label_press({1}, [runner(2, cut=True), runner(3)])
    tie = label_press({1, 2}, [runner(2, double=True), runner(3)])
    triple = label_press({1}, [runner(2, double=True), runner(3, cut=True)])
    unknown = label_press({1}, [runner(2, cut=True), runner(3, uncertain=True)])
    assert single["classification"] == "single"
    assert (double["classification"], double["second_defender"], double["second_action"]) == ("double", 2, "cut_lane")
    assert tie["classification"] == "double"
    assert tie["score_status"] == "simultaneous"
    assert "second_defender" not in tie
    assert triple["classification"] == "3+"
    assert unknown["classification"] == "unknown"


def test_first_engagement_ends_before_a_later_replacement():
    entries = [(10, 13, 4), (10, 15, 4), (15, 23, 2), (25, 33, 4)]
    events = pd.DataFrame(entries, columns=["frame_start", "frame_end", "player_id"]).assign(
        associated_player_possession_event_id="8_1", event_type="on_ball_engagement", event_subtype="pressure")
    assert first_engagement_ends(events).loc["8_1"] == 15


def test_comparison_changes_only_the_second_player():
    p0, v0 = np.zeros((3, 2)), np.zeros((3, 2))
    p1, v1 = np.arange(6.).reshape(3, 2), np.ones((3, 2))
    def evaluate(pos, vel):
        np.testing.assert_array_equal(pos[[0, 2]], p1[[0, 2]])
        np.testing.assert_array_equal(vel[[0, 2]], v1[[0, 2]])
        np.testing.assert_array_equal(pos[1], [7, 8])
        np.testing.assert_array_equal(vel[1], [9, 10])
        return {"E": 100}
    result = second_gain(1, p0, v0, p1, v1, [7, 8, 9, 10], 120, evaluate)
    assert result["second_gain"] == -20
    assert result["second_rate"] == pytest.approx(-.2)
    small = second_gain(1, p0, v0, p1, v1, [0.] * 4, 10, lambda *_: {"E": .5})
    assert small["score_status"] == "small_reference"
    assert np.isnan(small["second_rate"])


def test_rank_combines_frequency_and_effect_without_imputing_missing():
    rows = [
        ("A", "double", "scored", .5),
        ("A", "double", "scored", -.1),
        ("A", "double", "endpoint_unseen", np.nan),
        ("A", "double", "simultaneous", np.nan),
        ("A", "single", None, np.nan),
        ("A", "3+", None, np.nan),
        ("A", "unknown", None, np.nan),
        ("B", "double", "scored", .05),
        ("B", "single", None, np.nan),
    ]
    d = pd.DataFrame(rows, columns=["defending_team", "classification", "score_status", "second_rate"])
    d = d.assign(edition="L", match_id=1)
    teams = team_ranking(d, 1, 1, 1, .5).set_index("defending_team")
    assert teams.loc["A", "classifiable"] == 6
    assert teams.loc["A", "ranking_presses"] == 5
    assert teams.loc["A", "second_impact_per_100"] == pytest.approx(8)
    assert teams.loc["A", "rank"] == 1
    assert teams.loc["B", "rank"] == 2
    assert pd.isna(team_ranking(d, 1, 1, 1, .8).set_index("defending_team").loc["A", "rank"])


def test_online_events_keeps_credentials_off_the_signed_request(monkeypatch):
    raw = b"event_type,frame_start,possession_epv_for_start\nplayer_possession,10,0.02\n"
    match = MagicMock(status_code=302, headers={"Location": "https://skcr-data.s3.amazonaws.com/example"})
    stored = MagicMock(status_code=200, content=gzip.compress(raw))
    match.__enter__.return_value = match
    stored.__enter__.return_value = stored
    get = MagicMock(side_effect=[match, stored])
    monkeypatch.setattr(online_data.requests, "get", get)
    assert online_data.read_events(123, ("user", "password")).read() == raw
    assert get.call_args_list[0].kwargs["auth"] == ("user", "password")
    assert "auth" not in get.call_args_list[1].kwargs


def test_online_events_rejects_a_redirect_to_an_unexpected_host(monkeypatch):
    match = MagicMock(status_code=302, headers={"Location": "https://example.org/data"})
    match.__enter__.return_value = match
    get = MagicMock(return_value=match)
    monkeypatch.setattr(online_data.requests, "get", get)
    with pytest.raises(RuntimeError, match="unexpected file host"):
        online_data.read_events(123, ("user", "password"))
    assert get.call_count == 1


def test_online_tracking_uses_the_same_gzip_stream_for_scoring(monkeypatch):
    raw = b'{"frame": 0, "player_data": []}\n{"frame": 1, "player_data": []}\n'
    monkeypatch.setattr(online_data, "read_product", lambda *args: raw)
    assert gzip.decompress(online_data.read_tracking(123, ("user", "password"))) == raw
    compressed = gzip.compress(raw)
    monkeypatch.setattr(online_data, "read_product", lambda *args: compressed)
    assert online_data.read_tracking(123, ("user", "password")) == compressed


def test_online_tracking_resumes_at_the_verified_local_offset(monkeypatch):
    remote = b"a" * 65536 + b"b" * 65536 + b"missing tail"
    prefix = remote[:-12]
    read = MagicMock(side_effect=lambda _, a, b: (remote[a:b + 1], len(remote)))
    monkeypatch.setattr(online_data, "byte_range", read)
    assert online_data.resume_tracking("signed link", prefix) == remote
    assert read.call_args_list[-1].args[1] == len(prefix)
    assert online_data.resume_tracking("signed link", prefix[:-1] + b"d") is None


def test_expired_byte_range_retries_with_a_new_signed_link(monkeypatch):
    prefix = b"x" * 65536
    source = prefix + b"tail"

    def get(link, start, end):
        if start == len(prefix) and link == "expired":
            raise online_data.RetryableRange("expired")
        return source[start:end + 1], len(source)

    monkeypatch.setattr(online_data, "byte_range", get)
    refresh = MagicMock(return_value="fresh")
    assert online_data.resume_tracking("expired", prefix, refresh) == source
    refresh.assert_called_once()
