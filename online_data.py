"""Read SkillCorner products into memory for a selected match."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import getpass
import gzip
from io import BytesIO
import os
import re
from urllib.parse import urlsplit
import zlib

import requests


def credentials():
    user = os.environ.get("SKILLCORNER_USERNAME") or input("SkillCorner username: ").strip()
    password = os.environ.get("SKILLCORNER_PASSWORD") or getpass.getpass("SkillCorner password: ")
    if not user or not password:
        raise ValueError("Both SkillCorner credentials are required")
    return user, password


class RetryableRange(RuntimeError):
    pass


def byte_range(location, start, end, *, session=None):
    get = requests.get if session is None else session.get
    with get(location, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
             allow_redirects=False, timeout=(10, 60), stream=True) as response:
        if response.status_code in (408, 429, 500, 502, 503, 504):
            raise RetryableRange(f"Storage returned HTTP {response.status_code} for a byte range")
        if response.status_code == 403:
            error = response.raw.read(4096)
            if any(b in error for b in (b"Request has expired", b"ExpiredToken", b"RequestExpired")):
                raise RetryableRange("The signed storage link expired")
            raise RuntimeError("SkillCorner storage returned HTTP 403 for a byte range")
        interval = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not interval:
            return None
        left, right, size = map(int, interval.groups())
        data = response.content
        if left != start or right != min(end, size - 1) or len(data) != right - left + 1:
            raise RuntimeError("SkillCorner storage returned an incomplete byte range")
        return data, size


def resume_tracking(location, prefix, refresh=None):
    """Check overlap with the source before using local JSONL bytes."""
    check = 65536
    if len(prefix) < check:
        return None
    first = byte_range(location, 0, check - 1)
    if not first or first[0] != prefix[:check] or len(prefix) >= first[1]:
        return None
    end = len(prefix) - 1
    last = byte_range(location, end - check + 1, end)
    if not last or last != (prefix[-check:], first[1]):
        return None
    size = first[1]
    chunk = 1024 * 1024
    starts = list(range(len(prefix), size, chunk))

    def read_chunk(start):
        stop = min(size, start + chunk) - 1
        try:
            result = byte_range(location, start, stop)
        except (RetryableRange, requests.RequestException):
            if refresh is None:
                raise
            result = byte_range(refresh(), start, stop)
        if result is None or result[1] != size:
            raise RuntimeError(f"Storage did not return the requested span {start}-{stop}")
        return result[0]

    print(f"  Local prefix verified. Reading {(size - len(prefix)) / 1e6:.1f} MB from SkillCorner.", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(read_chunk, start): start for start in starts}
        parts = {}
        for job in as_completed(jobs):
            parts[jobs[job]] = job.result()
            if len(parts) % 8 == 0 or len(parts) == len(starts):
                print(f"  Verified {len(parts)}/{len(starts)} byte ranges.", flush=True)
    return b"".join([prefix, *(parts[start] for start in starts)])


def storage_link(location):
    link = urlsplit(location or "")
    if link.scheme != "https" or link.netloc != "skcr-data.s3.amazonaws.com":
        raise RuntimeError("SkillCorner returned an unexpected file host")
    return location


def read_product(match_id, path, params, auth, prefix=None):
    url = f"https://skillcorner.com/api/match/{int(match_id)}/{path}/"
    try:
        with requests.get(url, params=params, auth=auth, allow_redirects=False, timeout=(10, 60)) as response:
            status = response.status_code
            if status == 200:
                data = response.content
            elif status in (302, 303, 307, 308):
                location = response.headers.get("Location")
            else:
                raise RuntimeError(f"SkillCorner {path} for {match_id} returned HTTP {status}")
        if status != 200:
            location = storage_link(location)
            if prefix:
                def refresh():
                    with requests.get(url, params=params, auth=auth, allow_redirects=False,
                                      timeout=(10, 60)) as response:
                        if response.status_code not in (302, 303, 307, 308):
                            raise RuntimeError(f"SkillCorner could not refresh the file link for {match_id}")
                        return storage_link(response.headers.get("Location"))
                combined = resume_tracking(location, prefix, refresh)
                if combined is not None:
                    return combined
            # The signed link authorizes this request on its own.
            with requests.get(location, allow_redirects=False, timeout=(10, 60)) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"Storage for {match_id} returned HTTP {response.status_code}")
                data = response.content
    except requests.RequestException as exc:
        raise RuntimeError(f"SkillCorner {path} for {match_id}: {type(exc).__name__}") from None
    return data


def read_events(match_id, auth):
    data = read_product(match_id, "dynamic_events", {"file_format": "csv", "data_version": "3"}, auth)
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    header, _, body = data.partition(b"\n")
    expected = (b"event_type", b"frame_start", b"possession_epv_for_start")
    if not body.strip() or not all(col in header for col in expected):
        raise RuntimeError(f"SkillCorner events for {match_id} did not contain a v3 CSV")
    return BytesIO(data)


def read_tracking(match_id, auth, partial=None):
    prefix = None
    if partial is not None and partial.is_file():
        try:
            prefix = zlib.decompressobj(31).decompress(partial.read_bytes())
        except zlib.error:
            pass
    data = read_product(match_id, "tracking", {"file_format": "jsonl", "data_version": "3.0"}, auth, prefix)
    if data[:2] == b"\x1f\x8b":
        return data
    first, _, remainder = data.partition(b"\n")
    if not remainder or b'"frame"' not in first or b'"player_data"' not in first:
        raise RuntimeError(f"SkillCorner tracking for {match_id} did not contain JSONL frames")
    return gzip.compress(data, compresslevel=1)
