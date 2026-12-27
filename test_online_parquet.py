import gzip
import json

import pyarrow as pa
import pyarrow.parquet as pq

import online_parquet


def test_reads_needed_columns_and_adapts_original_frame_numbers(monkeypatch):
    table = pa.table({
        "frame": [1, 1, 3],
        "period": [1, 1, 1],
        "entity_type": ["player", "ball", "player"],
        "entity_id": [42, None, 42],
        "x": [1.1, 2.2, 3.3],
        "y": [2.0, 3.0, 4.0],
        "z": [None, 0.5, None],
        "is_detected": [True, True, False],
        "possession_player_id": [None, 42, None],
        "unused": ["big column", "other", "third"],
    })
    blob = pa.BufferOutputStream()
    pq.write_table(table, blob, row_group_size=2)
    payload = blob.getvalue().to_pybytes()
    monkeypatch.setattr(online_parquet.MatchRanges, "read",
                        lambda self, start, end: (payload[start:end + 1], len(payload)))
    columns = online_parquet.read_columns(1, ("user", "password"))
    assert columns.equals(table.select(list(online_parquet.COLUMNS)))
    data = online_parquet.as_tracking_jsonl(columns)
    frames = [json.loads(line) for line in gzip.decompress(data).splitlines()]
    assert [frame["frame"] for frame in frames] == [0, 1, 2, 3]
    assert frames[0]["player_data"] == frames[2]["player_data"] == []
    assert frames[1]["ball_data"] == {"x": 2.2, "y": 3.0, "z": 0.5}
    assert frames[1]["possession"]["player_id"] == 42
    assert frames[3]["player_data"] == [{"player_id": 42, "x": 3.3, "y": 4.0, "is_detected": False}]
