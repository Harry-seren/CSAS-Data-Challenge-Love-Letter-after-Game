"""Read just the SkillCorner Parquet columns used by the pressing model."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from io import BytesIO
from itertools import groupby
from threading import Lock, local
import time

import orjson
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from online_data import RetryableRange, byte_range, storage_link


COLUMNS = ("frame", "period", "entity_type", "entity_id", "x", "y", "z",
           "is_detected", "possession_player_id")


class MatchRanges:
    def __init__(self, match_id, auth):
        self.match_id = int(match_id)
        self.auth = auth
        self.location = None
        self.renew_at = 0
        self.lock = Lock()
        self.connections = local()

    def link(self):
        with self.lock:
            if time.monotonic() < self.renew_at:
                return self.location
            url = f"https://skillcorner.com/api/match/{self.match_id}/tracking/"
            params = {"file_format": "parquet", "data_version": "4.0", "frame_rate": "10"}
            with requests.get(url, params=params, auth=self.auth, allow_redirects=False,
                              timeout=(10, 45)) as response:
                if response.status_code not in (302, 303, 307, 308):
                    raise RuntimeError(f"Match {self.match_id} Parquet source HTTP {response.status_code}")
                self.location = storage_link(response.headers.get("Location"))
                self.renew_at = time.monotonic() + 120
        return self.location

    def read(self, start, end):
        reason = "unexpected byte range"
        for attempt in range(5):
            try:
                location = self.link()
                if not hasattr(self.connections, "session"):
                    self.connections.session = requests.Session()
                result = byte_range(location, start, end, session=self.connections.session)
                if result is not None:
                    return result
            except RetryableRange as exc:
                reason = str(exc)
                with self.lock:
                    self.renew_at = 0
            except requests.RequestException as exc:
                reason = type(exc).__name__
                if hasattr(self.connections, "session"):
                    self.connections.session.close()
                    del self.connections.session
            if attempt < 4:
                time.sleep(2 ** attempt)
        raise RuntimeError(f"Match {self.match_id} failed to return byte range {start}-{end} ({reason})")


def column_ranges(metadata, columns):
    spans = []
    for index in range(metadata.num_row_groups):
        group = metadata.row_group(index)
        for i in range(group.num_columns):
            col = group.column(i)
            if col.path_in_schema in columns:
                start = min(off for off in (col.data_page_offset, col.dictionary_page_offset)
                            if off is not None and off > 0)
                spans.append((start, start + col.total_compressed_size))
    merged = []
    for left, right in sorted(spans):
        if merged and left <= merged[-1][1] + 16384:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    limit = 768 * 1024
    return [(a, min(a + limit, right)) for left, right in merged for a in range(left, right, limit)]


def read_columns(match_id, auth, columns=COLUMNS, workers=5):
    reader = MatchRanges(match_id, auth)
    head, size = reader.read(0, 65535)
    magic = head[:4]
    if magic != b"PAR1":
        raise ValueError(f"Match {match_id} did not start with a Parquet header")
    tail, total = reader.read(max(4, size - 65536), size - 1)
    if total != size or tail[-4:] != b"PAR1":
        raise ValueError(f"Match {match_id} returned an invalid Parquet footer")
    footer_size = int.from_bytes(tail[-8:-4], "little") + 8
    if footer_size > len(tail):
        tail, total = reader.read(size - footer_size, size - 1)
        if total != size:
            raise ValueError(f"Match {match_id} size changed during the read")
    meta = pq.read_metadata(pa.BufferReader(magic + tail[-footer_size:]))
    if missing := set(columns) - set(meta.schema.names):
        raise ValueError(f"Match {match_id} is missing tracking columns {sorted(missing)}")
    spans = column_ranges(meta, columns)
    print(f"{match_id} | reading {sum(right-left for left,right in spans) / 1e6:.1f} MB "
          f"of {size / 1e6:.1f} MB", flush=True)
    buffer = bytearray(size)
    buffer[:len(head)], buffer[-len(tail):] = head, tail

    def fetch(span):
        left, right = span
        payload, total = reader.read(left, right - 1)
        if total != size:
            raise ValueError(f"Match {match_id} size changed during the read")
        return left, right, payload

    unread = [(max(left, len(head)), right) for left, right in spans if right > len(head)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for left, right, payload in pool.map(fetch, unread):
            buffer[left:right] = payload
    return pq.ParquetFile(pa.BufferReader(pa.py_buffer(buffer)), pre_buffer=False).read(columns=list(columns))


def as_tracking_jsonl(table):
    """Adapt the official frame rows to the unchanged model's tracking input."""
    table = table.select(list(COLUMNS)).sort_by("frame")
    cols = [table[col].to_pylist() for col in COLUMNS]
    out = BytesIO()
    absent_ball = dict(x=None, y=None, z=None)
    next_frame = 0
    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1) as gz:
        for frame, entities in groupby(zip(*cols), key=lambda entry: entry[0]):
            while next_frame < frame:
                empty = dict(frame=next_frame, period=None, player_data=[], ball_data=absent_ball)
                gz.write(orjson.dumps(empty, option=orjson.OPT_APPEND_NEWLINE))
                next_frame += 1
            scene = dict(frame=frame, period=None, player_data=[], ball_data=absent_ball)
            for _, period, entity, pid, x, y, z, seen, possession in entities:
                scene["period"] = period
                if entity == "player" and pid is not None and x is not None and y is not None:
                    scene["player_data"].append(dict(player_id=int(pid), x=x, y=y, is_detected=bool(seen)))
                elif entity == "ball":
                    scene["ball_data"] = dict(x=x, y=y, z=z)
                    scene["possession"] = {"player_id": possession}
            gz.write(orjson.dumps(scene, option=orjson.OPT_APPEND_NEWLINE))
            next_frame = frame + 1
    return out.getvalue()
