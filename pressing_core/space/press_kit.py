"""Tracking, player motion, pass completion and escape value."""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_coeffs, savgol_filter

try:
    import orjson

    _loads = orjson.loads
except ImportError:  # pragma: no cover - the standard library is slower but gives the same result
    _loads = json.loads

FPS = 10

# --------------------------------------------------------------------------------- 1. match files

def _read_bytes(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


SG_WINDOW = 9      # frames: a 0.9 s quadratic Savitzky-Golay window for velocity
SG_ORDER = 2
CLIP_MARGIN = 2.0  # metres outside the touchlines an extrapolated player may be placed


@dataclass
class Match:
    match_id: int
    date: str
    pitch_length: float
    pitch_width: float
    home_id: int
    away_id: int
    team_names: dict
    players: pd.DataFrame          # index player_id: team_id, short_name, number, position_group, role
    period: np.ndarray             # (N,) 1 or 2, 0 outside the periods
    pid: np.ndarray                # (P,) player id of each column
    team: np.ndarray               # (P,) team id of each column
    xy: np.ndarray                 # (N, P, 2) float32, NaN when the frame has no player data
    det: np.ndarray                # (N, P) bool: detected in the video (False = extrapolated)
    vel: np.ndarray                # (N, P, 2) float32, m/s, NaN near gaps
    ball: np.ndarray               # (N, 3) float32: x, y, z
    poss_pid: np.ndarray           # (N,) player in possession per the tracking feed, -1 if none
    sides: dict = field(default_factory=dict)

    @property
    def n_frames(self) -> int:
        return len(self.period)

    def col(self, player_id: int) -> int:
        hit = np.flatnonzero(self.pid == player_id)
        if len(hit) == 0:
            raise KeyError(player_id)
        return int(hit[0])

    def sign(self, team_id: int, period: int) -> int:
        """+1 if the team attacks towards +x in that period, else -1: multiply positions and velocities by it to
        put a scene in the team's attacking frame."""
        return self.sides[(int(team_id), int(period))]

    def opponent(self, team_id: int) -> int:
        return self.away_id if team_id == self.home_id else self.home_id


def smooth_velocity(xy: np.ndarray, window: int = SG_WINDOW, order: int = SG_ORDER, causal: bool = False
                    ) -> np.ndarray:
    """Velocity (m/s) of a (N, ..., 2) position array, on each run of finite frames; NaN on runs shorter than the
    window. causal=False: the centred filter (uses 0.4 s of the future; fine for describing what happened).
    causal=True: the same quadratic fitted to the last 0.9 s only (what could be known at that frame)."""
    out = np.full(xy.shape, np.nan, dtype=np.float32)
    flat = xy.reshape(xy.shape[0], -1, 2)
    oflat = out.reshape(out.shape[0], -1, 2)
    c = savgol_coeffs(window, order, deriv=1, pos=window - 1, use="dot") if causal else None
    for i in range(flat.shape[1]):
        ok = np.isfinite(flat[:, i, 0])
        edges = np.diff(np.r_[0, ok.astype(np.int8), 0])
        for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            if e - s < window:
                continue
            seg = flat[s:e, i]
            if causal:
                win = np.lib.stride_tricks.sliding_window_view(seg.astype(np.float64), window, axis=0)  # (n-w+1, 2, w)
                oflat[s + window - 1:e, i] = (win @ c) * FPS
            else:
                oflat[s:e, i] = savgol_filter(seg, window, order, deriv=1, axis=0) * FPS
    return out


def _sides(meta: dict) -> dict:
    out = {}
    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    for k, side in enumerate(meta["home_team_side"], start=1):
        s = 1 if side == "left_to_right" else -1
        out[(home, k)] = s
        out[(away, k)] = -s
    return out


def load_match(row, causal_velocity: bool = False) -> Match:
    """One match's tracking as arrays. Input paths come from the shared match calendar.
    Extrapolated players far outside the pitch are clipped to 2 m beyond the lines."""
    meta = json.loads(_read_bytes(row["match"]))
    mid = int(meta["id"])
    L, W = float(meta["pitch_length"]), float(meta["pitch_width"])
    rows = []
    for p in meta["players"]:
        role = p.get("player_role") or {}
        rows.append({"player_id": p["id"], "team_id": p["team_id"], "short_name": p.get("short_name"),
                     "number": p.get("number"), "position_group": role.get("position_group"),
                     "role": role.get("name")})
    players = pd.DataFrame(rows).set_index("player_id")
    if row.get("tracking_data") is not None:
        lines = gzip.decompress(row["tracking_data"]).splitlines()
    elif row.get("preview", False):
        import zlib
        path = Path(row["tracking"])
        if not path.name.startswith(f"{mid}.") or path.suffix != ".part":
            raise ValueError("Preview requires a matching partial tracking file.")
        raw = zlib.decompressobj(31).decompress(path.read_bytes())
        if b"\n" not in raw:
            raise ValueError("No complete frames in preview.")
        lines = raw[:raw.rindex(b"\n")].splitlines()
        del raw
    else:
        lines = _read_bytes(row["tracking"]).splitlines()
    N = len(lines)
    pids = sorted(players.index)
    col = {p: i for i, p in enumerate(pids)}
    P = len(pids)
    xy = np.full((N, P, 2), np.nan, dtype=np.float32)
    det = np.zeros((N, P), dtype=bool)
    ball = np.full((N, 3), np.nan, dtype=np.float32)
    period = np.zeros(N, dtype=np.int8)
    poss = np.full(N, -1, dtype=np.int64)
    for k, line in enumerate(lines):
        f = _loads(line)
        if f["frame"] != k:
            raise ValueError(f"match {mid}: frame {f['frame']} at line {k}")
        period[k] = f["period"] or 0
        for q in f["player_data"]:
            i = col[q["player_id"]]
            xy[k, i, 0], xy[k, i, 1] = q["x"], q["y"]
            det[k, i] = bool(q["is_detected"])
        b = f["ball_data"]
        if b["x"] is not None:
            ball[k] = (b["x"], b["y"], b["z"] if b["z"] is not None else np.nan)
        pp = (f.get("possession") or {}).get("player_id")
        if pp is not None:
            poss[k] = pp
    del lines
    seen = np.isfinite(xy[..., 0]).any(axis=0)          # keep only players who appear in the tracking
    xy, det = xy[:, seen], det[:, seen]
    pids = [p for p, s in zip(pids, seen) if s]
    xy[..., 0] = np.clip(xy[..., 0], -L / 2 - CLIP_MARGIN, L / 2 + CLIP_MARGIN)
    xy[..., 1] = np.clip(xy[..., 1], -W / 2 - CLIP_MARGIN, W / 2 + CLIP_MARGIN)
    team = np.array([players.loc[p, "team_id"] if p in players.index else -1 for p in pids])
    name = {t["id"]: t.get("short_name") or t["name"] for t in (meta["home_team"], meta["away_team"])}
    return Match(match_id=mid, date=str(meta.get("date_time", ""))[:10], pitch_length=L, pitch_width=W,
                 home_id=meta["home_team"]["id"], away_id=meta["away_team"]["id"], team_names=name,
                 players=players, period=period, pid=np.array(pids), team=team, xy=xy, det=det,
                 vel=smooth_velocity(xy, causal=causal_velocity), ball=ball, poss_pid=poss, sides=_sides(meta))


def load_events(row) -> pd.DataFrame:
    return pd.read_csv(row["events"], low_memory=False)


def _true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


@dataclass(frozen=True)
class Physics:
    """The defaults are the values fitted on the first half of NWSL 2025 (80 matches); refit them on your own
    matches with `fit_motion` and `fit_lanes`."""
    tau: float = 0.6         # s: a player keeps her current velocity this long (reaction) ...
    v: float = 6.84          # m/s: ... then runs straight at this speed
    reach: float = 1.0       # m: a defender closes a point within this distance (a leg's reach; assumed)
    v_ball: float = 10.95    # m/s: pass speed (median measured pass speed)
    lane_start: float = 1.0  # m: a lane is checked from this distance off the carrier's foot
    lane_a: float = 1.839    # P(lane open) = sigmoid(lane_a + lane_b * margin), fitted on real passes
    lane_b: float = 1.0764

    def p_open(self, margin) -> np.ndarray:
        margin = np.asarray(margin, dtype=np.float64)
        if self.lane_b <= 0:
            return (margin > 0).astype(np.float64)
        return 1.0 / (1.0 + np.exp(-(self.lane_a + self.lane_b * np.clip(margin, -20, 20))))


def arrival(pts: np.ndarray, p: np.ndarray, v: np.ndarray, phys: Physics, reach: float) -> np.ndarray:
    """Arrival times (n, M) of n players with positions p (n, 2) and velocities v (n, 2) at points pts (M, 2): keep
    the velocity for tau, then run straight at phys.v; a point counts as reached within `reach` of it, also during
    the drift."""
    p = np.atleast_2d(p).astype(np.float64)
    v = np.atleast_2d(v).astype(np.float64)
    q = p + v * phys.tau
    dq = np.hypot(pts[None, :, 0] - q[:, None, 0], pts[None, :, 1] - q[:, None, 1])
    T = phys.tau + np.maximum(dq - reach, 0.0) / phys.v
    if reach > 0:
        # earliest t in [0, tau] with |w - v t| <= reach (w = pts - p), solved only where it can happen
        wx = pts[None, :, 0] - p[:, None, 0]
        wy = pts[None, :, 1] - p[:, None, 1]
        w2 = wx * wx + wy * wy
        lim = (np.hypot(v[:, 0], v[:, 1]) * phys.tau + reach)[:, None]
        r_, c_ = np.nonzero(w2 <= lim * lim)
        if len(r_):
            vx, vy = v[r_, 0], v[r_, 1]
            ex, ey = wx[r_, c_], wy[r_, c_]
            a = vx * vx + vy * vy
            b = ex * vx + ey * vy
            c = w2[r_, c_] - reach ** 2
            disc = b * b - a * c
            with np.errstate(invalid="ignore", divide="ignore"):
                t1 = (b - np.sqrt(np.maximum(disc, 0.0))) / a
            enter = (c > 0) & (a > 1e-9) & (disc >= 0) & (t1 >= 0) & (t1 <= phys.tau)
            T[r_, c_] = np.where(c <= 0, 0.0, np.where(enter, t1, T[r_, c_]))
    return T


HORIZONS = (1.0, 1.5, 2.0, 2.5, 3.0)
TAUS = tuple(np.round(np.arange(0.0, 0.951, 0.05), 2))


def displacement_samples(matches: pd.DataFrame, step: int = 3, horizons=HORIZONS, causal_velocity=False,
                         *, loaded=None) -> dict:
    """Rows (dx, dy, vx, vy) per (who, h): how far each detected player really moved in h seconds, and her
    velocity at the start; who is "all" or "carrier" (the player in possession)."""
    out = {(w, h): [] for w in ("all", "carrier") for h in horizons}
    for row in matches.to_dict("records"):
        m = (loaded[row["match_id"]] if loaded is not None
             else load_match(row, causal_velocity=causal_velocity))
        kmax = int(round(max(horizons) * FPS))
        t0 = np.arange(0, m.n_frames - kmax - 1, step)
        carrier = m.poss_pid[t0][:, None] == m.pid[None, :]
        for h in horizons:
            k = int(round(h * FPS))
            a, b, v = m.xy[t0], m.xy[t0 + k], m.vel[t0]
            ok = m.det[t0] & m.det[t0 + k] & np.isfinite(v[..., 0]) & np.isfinite(b[..., 0])
            ok &= (m.period[t0, None] > 0) & (m.period[t0, None] == m.period[t0 + k, None])
            disp = b - a
            for who, mask in (("all", ok), ("carrier", ok & carrier)):
                out[(who, h)].append(np.column_stack([disp[mask], v[mask]]))
    return {k: np.concatenate(v) if v else np.empty((0, 4)) for k, v in out.items()}


def fit_motion(samples: dict, who: str = "all", coverage: float = 0.99, horizons=HORIZONS, taus=TAUS
               ) -> tuple[float, float, pd.DataFrame]:
    """The motion envelope (tau, v): for each tau, the smallest v whose discs (centre p + v0 min(h, tau), radius
    v (h - tau)) hold `coverage` of the real displacements at every horizon; the tau with the smallest mean disc
    is kept, the tightest envelope real movement respects. Returns tau, v and the table over tau."""
    rows = []
    for tau in taus:
        need = {}
        for h in horizons:
            D = samples[(who, h)]
            drift = min(h, tau)
            r = np.hypot(D[:, 0] - D[:, 2] * drift, D[:, 1] - D[:, 3] * drift)
            need[h] = np.quantile(r, coverage) / (h - tau)
        v = max(need.values())
        rows.append({"tau": tau, "v": v,
                     "mean_disc_area": float(np.mean([np.pi * (v * (h - tau)) ** 2 for h in horizons]))})
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["mean_disc_area"].idxmin()]
    return float(best["tau"]), float(best["v"]), tab


def pass_speeds(ev: pd.DataFrame) -> np.ndarray:
    """Speeds (m/s) of completed passes: distance over the time from the pass to the team-mate's reception."""
    pp = ev[ev["event_type"] == "player_possession"].sort_values("frame_start")
    nxt = pp.shift(-1)
    ok = ((pp["end_type"] == "pass") & (pp["pass_outcome"] == "successful") & (nxt["team_id"] == pp["team_id"])
          & (nxt["start_type"] == "pass_reception") & (nxt["period"] == pp["period"]))
    flight = (nxt["frame_start"] - pp["frame_end"])[ok] / FPS
    dist = pd.to_numeric(pp["pass_distance"], errors="coerce")[ok]
    return (dist / flight.where(flight > 0)).dropna().to_numpy()


def pass_margins(m: Match, ev: pd.DataFrame, phys: Physics) -> pd.DataFrame:
    """Every targeted pass: the lane margin when it was played (how much later than the ball the quickest defender
    can touch the straight lane to the receiver, over its points; negative = she can get there first) and whether it
    was completed."""
    pp = ev[(ev["event_type"] == "player_possession") & (ev["end_type"] == "pass")
            & ev["player_targeted_id"].notna() & ev["pass_outcome"].isin(["successful", "unsuccessful"])]
    rows = []
    for p in pp.itertuples(index=False):
        tp = int(p.frame_end)
        if tp >= m.n_frames or m.period[tp] == 0:
            continue
        att = int(p.team_id)
        s = m.sign(att, int(p.period))
        on = np.isfinite(m.xy[tp, :, 0]) & np.isfinite(m.vel[tp, :, 0])
        d = np.flatnonzero((m.team != att) & (m.team > 0) & on)
        try:
            cc, rc = m.col(int(p.player_id)), m.col(int(p.player_targeted_id))
        except KeyError:
            continue
        if not (on[cc] and on[rc]) or len(d) < 9:
            continue
        c = m.xy[tp, cc].astype(float) * s
        r = m.xy[tp, rc].astype(float) * s
        L = float(np.hypot(*(r - c)))
        if L < phys.lane_start + 1:
            continue
        sg = np.r_[np.arange(phys.lane_start, L, 0.5), L]
        pts = c + sg[:, None] * (r - c) / L
        T = arrival(pts, m.xy[tp, d].astype(float) * s, m.vel[tp, d].astype(float) * s, phys, phys.reach)
        rows.append({"match_id": m.match_id, "length": L, "x": c[0],
                     "margin": float((T - sg[None, :] / phys.v_ball).min()),
                     "complete": p.pass_outcome == "successful"})
    return pd.DataFrame(rows)


def _irls(X: np.ndarray, y: np.ndarray, iters: int = 50) -> np.ndarray:
    """Logistic regression by iteratively reweighted least squares (X includes the constant)."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ beta))
        w = np.maximum(p * (1 - p), 1e-9)
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (y - p))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


def fit_lanes(margins: pd.DataFrame) -> tuple[float, float]:
    """lane_a, lane_b of P(complete) = sigmoid(a + b margin)."""
    X = np.column_stack([np.ones(len(margins)), margins["margin"].to_numpy(float)])
    a, b = _irls(X, margins["complete"].to_numpy().astype(float))
    return float(a), float(b)


# ----------------------------------------------------------------------- 5. where the ball is worth something

STD_L, STD_W = 105.0, 68.0
SIGMAS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
PSEUDO = 1.0


class Grid:
    """Cell centres covering the pitch at spacing h (metres)."""

    def __init__(self, length: float, width: float, h: float = 1.0):
        self.L, self.W, self.h = float(length), float(width), float(h)
        self.xs = np.arange(-self.L / 2 + h / 2, self.L / 2, h)
        self.ys = np.arange(-self.W / 2 + h / 2, self.W / 2, h)
        X, Y = np.meshgrid(self.xs, self.ys)  # (ny, nx)
        self.shape = X.shape
        self.pts = np.column_stack([X.ravel(), Y.ravel()])

    @property
    def M(self) -> int:
        return len(self.pts)


@dataclass
class ValueSurface:
    """V(x): the chance that the team with the ball at a spot gets a shot within ~10 s (SkillCorner's
    `lead_to_shot`), on a standard 105 x 68 pitch facing +x."""
    sigma: float
    p: np.ndarray          # (68, 105): rows y = -33.5 .. 33.5, columns x = -52 .. 52
    base_rate: float
    n: int
    cv: pd.DataFrame | None = None

    @property
    def mean(self) -> float:
        return float(self.p.mean())

    def at(self, x, y, length: float, width: float) -> np.ndarray:
        ys = np.arange(-STD_W / 2 + 0.5, STD_W / 2, 1.0)
        xs = np.arange(-STD_L / 2 + 0.5, STD_L / 2, 1.0)
        f = RegularGridInterpolator((ys, xs), self.p, bounds_error=False, fill_value=None)
        sx = np.clip(np.asarray(x) / (length / 2) * (STD_L / 2), -STD_L / 2 + 0.5, STD_L / 2 - 0.5)
        sy = np.clip(np.asarray(y) / (width / 2) * (STD_W / 2), -STD_W / 2 + 0.5, STD_W / 2 - 0.5)
        return f(np.column_stack([np.ravel(sy), np.ravel(sx)])).reshape(np.shape(x))

    def cell_weights(self, grid: Grid) -> np.ndarray:
        """V relative to its pitch mean, times the cell area: E sums these over the safe cells."""
        return self.at(grid.pts[:, 0], grid.pts[:, 1], grid.L, grid.W) / self.mean * grid.h ** 2


def value_samples(ev: pd.DataFrame, length: float, width: float) -> pd.DataFrame:
    """Open-play player possessions: start spot as pitch fractions (u, w in -1..1; the event coordinates already face
    the team in possession towards +x) and whether a shot followed within ~10 s."""
    pp = ev[(ev["event_type"] == "player_possession") & (ev["team_in_possession_phase_type"] != "set_play")]
    pp = pp.dropna(subset=["x_start", "y_start"])
    return pd.DataFrame({"u": (pp["x_start"] / (length / 2)).clip(-1, 1).to_numpy(),
                         "w": (pp["y_start"] / (width / 2)).clip(-1, 1).to_numpy(),
                         "shot": _true(pp["lead_to_shot"]).to_numpy()})


def _bins(u, w):
    ix = np.clip(((u + 1) / 2 * STD_L).astype(int), 0, int(STD_L) - 1)
    iy = np.clip(((w + 1) / 2 * STD_W).astype(int), 0, int(STD_W) - 1)
    return iy, ix


def _surface(u, w, y, sigma: float, base: float) -> np.ndarray:
    iy, ix = _bins(np.r_[u, u], np.r_[w, -w])   # mirrored: left and right are alike
    yy = np.r_[y, y].astype(float)
    n = np.zeros((int(STD_W), int(STD_L)))
    s = np.zeros_like(n)
    np.add.at(n, (iy, ix), 1.0)
    np.add.at(s, (iy, ix), yy)
    n = gaussian_filter(n, sigma, mode="reflect")
    s = gaussian_filter(s, sigma, mode="reflect")
    return (s + PSEUDO * base) / (n + PSEUDO)


def _folds(groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = np.unique(groups)
    fold_of = dict(zip(g, rng.permutation(len(g)) % folds))
    return np.array([fold_of[x] for x in groups])


def fit_value(pos: pd.DataFrame, groups: np.ndarray, sigmas=SIGMAS, folds: int = 5, seed: int = 0) -> ValueSurface:
    """V(x) by Gaussian-kernel smoothing of the shot indicator; the kernel width is chosen by cross-validation over
    matches (log loss). pos: `value_samples` of the fitting matches; groups: match id per row."""
    f = _folds(groups, folds, seed)
    u, w, y = pos["u"].to_numpy(), pos["w"].to_numpy(), pos["shot"].to_numpy().astype(float)
    rows = []
    for sigma in sigmas:
        ll = 0.0
        for k in range(folds):
            tr, te = f != k, f == k
            p = _surface(u[tr], w[tr], y[tr], sigma, y[tr].mean())
            iy, ix = _bins(u[te], w[te])
            q = np.clip(p[iy, ix], 1e-6, 1 - 1e-6)
            ll += -(y[te] * np.log(q) + (1 - y[te]) * np.log(1 - q)).sum()
        rows.append({"sigma_m": sigma, "cv_log_loss": ll / len(y)})
    cv = pd.DataFrame(rows)
    best = float(cv.loc[cv["cv_log_loss"].idxmin(), "sigma_m"])
    return ValueSurface(sigma=best, p=_surface(u, w, y, best, y.mean()), base_rate=float(y.mean()), n=len(y), cv=cv)


def goalkeeper_columns(m: Match) -> np.ndarray:
    roles = m.players["role"]
    return np.array([roles.get(pid) == "Goalkeeper" for pid in m.pid])


def k_at(m: Match, gk: np.ndarray, frame: int, team: int, x: float, min_def: int = 9) -> float:
    """k: outfield players of the team without the ball between the spot x and their own goal (x greater than the
    spot's, in the attacking frame of `team`) at a frame; NaN outside play or with fewer than min_def tracked."""
    if not (0 <= frame < m.n_frames) or m.period[frame] == 0:
        return np.nan
    cols = np.flatnonzero((m.team == m.opponent(team)) & ~gk & np.isfinite(m.xy[frame, :, 0]))
    if len(cols) < min_def:
        return np.nan
    xs = m.xy[frame, cols, 0].astype(float) * m.sign(team, int(m.period[frame]))
    return float((xs > x).sum())


def structure_samples(row, m=None, ev=None) -> pd.DataFrame:
    """Open-play player possessions of one match with k counted when the ball was played to the spot (the pass's
    frame, or the possession's start if it did not come from a team-mate's pass); spots on the standard pitch."""
    m = load_match(row, causal_velocity=True) if m is None else m
    ev = load_events(row) if ev is None else ev
    gk = goalkeeper_columns(m)
    pp = ev[ev["event_type"] == "player_possession"].sort_values("frame_start").reset_index(drop=True)
    from_pass = ((pp["start_type"] == "pass_reception") & (pp["team_id"].shift(1) == pp["team_id"])
                 & (pp["end_type"].shift(1) == "pass"))
    dec = np.where(from_pass, pp["frame_end"].shift(1), pp["frame_start"])
    keep = (pp["team_in_possession_phase_type"] != "set_play") & pp["x_start"].notna() & pp["y_start"].notna()
    rows = []
    for i in np.flatnonzero(keep.to_numpy()):
        r = pp.iloc[i]
        team, x = int(r["team_id"]), float(r["x_start"])
        k = k_at(m, gk, int(dec[i]), team, x)
        if not np.isfinite(k):
            continue
        rows.append({"match_id": m.match_id, "x": x / (m.pitch_length / 2) * 52.5,
                     "y": float(r["y_start"]) / (m.pitch_width / 2) * 34.0, "k": k,
                     "shot": str(r["lead_to_shot"]).lower() == "true"})
    return pd.DataFrame(rows)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class StructureValue:
    """V(x, k): logit V(x, k) = a + b logit V(x) + (c1 + c2 x/10) k + (e1 + e2 x/10) max(0, hinge - k), with x in
    metres of a 105 m pitch towards the goal and k the defending outfield players between the spot and their goal."""
    base: ValueSurface
    coef: tuple
    hinge: int
    n: int = 0
    cv: pd.DataFrame | None = None

    def logit_at(self, xs, lv, k) -> np.ndarray:
        a, b, c1, c2, e1, e2 = self.coef
        k = np.asarray(k, float)
        h = np.maximum(0.0, self.hinge - k)
        return a + b * lv + (c1 + c2 * xs / 10) * k + (e1 + e2 * xs / 10) * h

    def at(self, x, y, k, length: float, width: float) -> np.ndarray:
        x = np.asarray(x, float)
        xs = np.clip(x / (length / 2) * (STD_L / 2), -STD_L / 2, STD_L / 2)
        return 1 / (1 + np.exp(-self.logit_at(xs, _logit(self.base.at(x, y, length, width)), k)))

    def cell_weights(self, grid: Grid, def_x: np.ndarray) -> np.ndarray:
        """V(x, k) relative to the location surface's pitch mean, times the cell area (the same unit as
        `ValueSurface.cell_weights`), with k counted from the outfield defenders' x."""
        k = (np.asarray(def_x, float)[None, :] > grid.pts[:, 0][:, None]).sum(axis=1)
        return self.at(grid.pts[:, 0], grid.pts[:, 1], k, grid.L, grid.W) / self.base.mean * grid.h ** 2


def _design(lv, k, xs, hinge):
    cols = [np.ones_like(lv), lv]
    if hinge is not None:
        cols += [k, k * xs / 10]
        if hinge > 0:
            h = np.maximum(0.0, hinge - k)
            cols += [h, h * xs / 10]
    return np.column_stack(cols)


def fit_structure(samples: pd.DataFrame, base: ValueSurface, folds: int = 5, seed: int = 0,
                  hinges=tuple(range(2, 10))) -> StructureValue:
    """Fit V(x, k) on `structure_samples` of the fitting matches; cross-validated by match. The hinge kept is the
    smallest whose log loss is within one standard error of the best one's."""
    x, y = samples["x"].to_numpy(float), samples["y"].to_numpy(float)
    lv = _logit(base.at(x, y, STD_L, STD_W))
    k = samples["k"].to_numpy(float)
    yy = samples["shot"].to_numpy().astype(float)
    f = _folds(samples["match_id"].to_numpy(), folds, seed)

    def ll(p, t):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-(t * np.log(p) + (1 - t) * np.log(1 - p)).sum())

    models = {"V(x)": "raw", "V(x) recalibrated": None, "V(x, k), k linear": 0}
    models.update({f"V(x, k), hinge {h}": h for h in hinges})
    per_fold = {name: np.zeros(folds) for name in models}
    for j in range(folds):
        tr, te = f != j, f == j
        for name, hg in models.items():
            if hg == "raw":
                per_fold[name][j] = ll(1 / (1 + np.exp(-lv[te])), yy[te]) / te.sum()
                continue
            beta = _irls(_design(lv[tr], k[tr], x[tr], hg), yy[tr])
            per_fold[name][j] = ll(1 / (1 + np.exp(-_design(lv[te], k[te], x[te], hg) @ beta)), yy[te]) / te.sum()
    n_f = np.bincount(f, minlength=folds)
    mean = {name: float((v * n_f).sum() / n_f.sum()) for name, v in per_fold.items()}
    cv = pd.DataFrame({"model": list(mean), "cv_log_loss": list(mean.values())})
    top = min(hinges, key=lambda h: mean[f"V(x, k), hinge {h}"])
    within = [h for h in hinges
              if (d := per_fold[f"V(x, k), hinge {h}"] - per_fold[f"V(x, k), hinge {top}"]).mean()
              <= d.std(ddof=1) / np.sqrt(folds)]
    best = min(within)
    coef = _irls(_design(lv, k, x, best), yy)
    return StructureValue(base=base, coef=tuple(float(c) for c in coef), hinge=int(best), n=len(yy), cv=cv)


# ------------------------------------------------------------------------------------------- 6. the escape value

def offside_mask(mates_p: np.ndarray, def_p: np.ndarray, ball_x: float) -> np.ndarray:
    """True for team-mates in an offside position (attacking towards +x)."""
    if len(def_p) < 2:
        return np.zeros(len(mates_p), dtype=bool)
    line = max(np.sort(def_p[:, 0])[-2], ball_x, 0.0)
    return mates_p[:, 0] > line


def lane_points(c, target, phys):
    delta = target - c
    length = np.linalg.norm(delta)
    s = np.r_[np.arange(phys.lane_start, length, 0.5), length]
    return c + s[:, None] * delta / max(length, 1e-9), s


def lane_margins(c, target, dp, dv, phys):
    """Smallest time margin on this pass, separately for each defender."""
    pts, s = lane_points(c, target, phys)
    return (arrival(pts, dp, dv, phys, phys.reach) - s / phys.v_ball).min(axis=1)


def escape(grid: Grid, w: np.ndarray, phys: Physics, c, cv, mates_p, def_p, def_v, w_loc: np.ndarray | None = None
           ) -> dict:
    """The escape value of one moment, in the attacking frame.

    The carrier's room: the cells she reaches before every defender. The room after one pass: for each onside
    team-mate, the cells she reaches after a pass to her feet before every defender; the pass gets through with
    probability P_open(margin). A cell is safe with probability 1 - (1 - [carrier's]) * prod_i (1 - P_open_i
    [mate i's]), and E = sum over cells of P(safe) * w (w: cell weights, V relative to its pitch mean times the cell
    area). With w_loc (location-only weights) the same rooms also give E_loc, the room's size; D = E / E_loc is its
    structure (how dangerous the room is for its location)."""
    c, cv = np.asarray(c, float), np.asarray(cv, float)
    mates_p = np.asarray(mates_p, float).reshape(-1, 2)
    def_p, def_v = np.asarray(def_p, float).reshape(-1, 2), np.asarray(def_v, float).reshape(-1, 2)
    Tmin = arrival(grid.pts, def_p, def_v, phys, phys.reach).min(axis=0)
    room = arrival(grid.pts, c, cv, phys, 0.0)[0] < Tmin
    mp = mates_p[~offside_mask(mates_p, def_p, c[0])]
    keep = np.ones(grid.M)
    p_open = np.zeros(len(mp))
    for i, m in enumerate(mp):
        L = float(np.hypot(*(m - c)))
        margin = lane_margins(c, m, def_p, def_v, phys).min()
        p_open[i] = phys.p_open(margin)
        t_recv = L / phys.v_ball + np.hypot(*(grid.pts - m).T) / phys.v
        keep *= 1.0 - p_open[i] * (t_recv < Tmin)
    prob = 1.0 - (1.0 - room) * keep
    cells = prob * w
    total = float(cells.sum())
    forward = float(cells[grid.pts[:, 0] > c[0]].sum())
    out = {"E": total, "E_forward": forward, "E_backward": total - forward, "cells": cells,
           "E_carry": float(room @ w), "prob": prob.reshape(grid.shape),
           "room": room.reshape(grid.shape), "p_open": p_open, "mates": mp}
    if w_loc is not None:
        out["E_loc"] = float(prob @ w_loc)
    return out


def _state(m: Match, cols, t: int, s: int):
    return m.xy[t, cols].astype(np.float64) * s, m.vel[t, cols].astype(np.float64) * s


def evaluate_press(m: Match, ep: dict, grid: Grid, vs: ValueSurface, phys: Physics, sv: StructureValue | None = None,
                   gk: np.ndarray | None = None, dt: float = 1.0, w_loc: np.ndarray | None = None,
                   pair_analysis=None) -> dict | None:
    """E at the press's start (t0) and one second in (t1), in the attacking frame; None if the tracking is incomplete
    (fewer than nine tracked players a side, or the carrier missing). At t1 the defenders and team-mates are where
    they really were and the carrier has moved on at her t0 velocity, so the comparison is about the press. With sv,
    cells are weighted by V(x, k) (E) and by V(x) (E_loc)."""
    t0 = int(ep["t0"])
    if (dt < 0 or (dt == 0 and not ep.get("_instant")) or
            not np.isclose(dt * FPS, round(dt * FPS))):
        raise ValueError("dt must be a positive number of frames")
    t1 = t0 + int(round(dt * FPS))
    if t0 < 0 or t0 >= m.n_frames or m.period[t0] != ep["period"]:
        return None
    att, dfn = int(ep["att_team"]), int(ep["def_team"])
    s = m.sign(att, ep["period"])
    ready = np.isfinite(m.xy[t0]).all(1) & np.isfinite(m.vel[t0]).all(1)
    complete = (t1 < m.n_frames and m.period[t1] == ep["period"])
    observed = (np.isfinite(m.xy[t1]).all(1) & np.isfinite(m.vel[t1]).all(1)
                if complete else np.zeros_like(ready))
    if not pair_analysis and not complete:
        return None
    on = ready if pair_analysis else ready & observed
    gap = not complete or (ready & ~observed).any()
    if pair_analysis and gap:
        # Use the same selection code as an instant release. Discard all endpoint fields below.
        t1 = t0
    a_cols = np.flatnonzero((m.team == att) & on)
    d_cols = np.flatnonzero((m.team == dfn) & on)
    try:
        cc = m.col(int(ep["carrier"]))
    except KeyError:
        return None
    if cc not in a_cols or len(a_cols) < 9 or len(d_cols) < 9:
        return None
    mates = a_cols[a_cols != cc]
    if gk is None:
        gk = goalkeeper_columns(m)
    outf = ~gk[d_cols]
    w_loc = vs.cell_weights(grid) if w_loc is None else w_loc

    def weights(dp):
        return w_loc if sv is None else sv.cell_weights(grid, dp[outf, 0])

    c0, cv0 = _state(m, [cc], t0, s)
    c0, cv0 = c0[0], cv0[0]
    sp = np.hypot(*cv0)
    if sp > phys.v:
        cv0 = cv0 * phys.v / sp
    mp0, _ = _state(m, mates, t0, s)
    dp0, dv0 = _state(m, d_cols, t0, s)
    r0 = escape(grid, weights(dp0), phys, c0, cv0, mp0, dp0, dv0, w_loc)
    c1 = c0 + cv0 * dt
    mp1, _ = _state(m, mates, t1, s)
    dp1, dv1 = _state(m, d_cols, t1, s)
    def at_end(dp, dv):
        return escape(grid, weights(dp), phys, c1, cv0, mp1, dp, dv, w_loc)

    r1 = at_end(dp1, dv1)
    if pair_analysis and not gap:
        observed_c, observed_v = _state(m, [cc], t1, s)
        end_v = observed_v[0] * min(1., phys.v / max(1e-9, np.linalg.norm(observed_v[0])))

        def observed_end(dp, dv):
            return escape(grid, weights(dp), phys, observed_c[0], end_v, mp1, dp, dv, w_loc)

        measured = observed_end(dp1, dv1)
    dist0, dist1 = np.hypot(*(dp0 - c0).T), np.hypot(*(dp1 - c1).T)
    out = {k: ep[k] for k in ("pp_event_id", "period", "t0", "att_team", "def_team", "phase", "n_engagers",
                              "first_defender", "simultaneous", "first_frame", "subtype", "carrier", "pp_end", "score_diff", "elapsed_min")
           if k in ep}
    out.update({"match_id": m.match_id, "x0": c0[0], "y0": c0[1], "x1": c1[0], "y1": c1[1],
                "E0": r0["E"], "E1": r1["E"], "E0_loc": r0["E_loc"], "E1_loc": r1["E_loc"],
                "E0_carry": r0["E_carry"], "open_exp0": float(r0["p_open"].sum()),
                "d_min0": float(dist0.min()), "d_min1": float(dist1.min()), "n_def_5m": int((dist0 <= 5).sum()),
                "T_min_to_carrier": float(arrival(c0[None, :], dp0, dv0, phys, phys.reach)[:, 0].min()), "dt": dt})
    for j, result in enumerate((r0, r1)):
        out[f"E{j}_forward"] = result["E_forward"]
        out[f"E{j}_backward"] = result["E_backward"]
        out[f"D{j}"] = result["E"] / result["E_loc"] if sv is not None and result["E_loc"] else np.nan
    for k in ("regain_5s", "regain_time_s", "shot_10s", "shot_time_s", "attack_shot", "progression_5s"):
        if k in ep:
            out[k] = ep[k]
    if pair_analysis:
        if not gap:
            out.update(E_actual_loc=measured["E_loc"], E_actual_carry=measured["E_carry"],
                       D_actual=measured["E"] / measured["E_loc"] if sv is not None and measured["E_loc"] else np.nan,
                       E_projected=r1["E"], E_actual=measured["E"], E_actual_forward=measured["E_forward"],
                       carrier_space_gap=r1["E"] - measured["E"],
                       carrier_error_m=float(np.linalg.norm(c1 - observed_c[0])),
                       x1_actual=observed_c[0, 0], y1_actual=observed_c[0, 1])
        extra = pair_analysis(m=m, ep=ep, t1=t1, c=c0, mates=mates, mp=mp0, defenders=d_cols, outfield=outf,
                              p0=dp0, v0=dv0, p1=dp1, v1=dv1, phys=phys, vs=vs, sv=sv,
                              start=r0, actual=r1, at_end=at_end,
                              measured=None if gap else measured, observed_end=None if gap else observed_end,
                              carrier_velocity=m.vel[t0, cc].astype(float) * s)
        out.update(extra)
    if pair_analysis and gap:
        out["pair_status"] = "tracking_gap"
        for key in ("x1", "y1", "E1", "E1_loc", "D1", "d_min1", "E1_forward", "E1_backward", "pair_detected"):
            out.pop(key, None)
    return out


def observation_frames(ep, requested):
    """Include the last controlled frame, stop before a regain or a shot."""
    stop = min(requested, int(ep["pp_end"] - ep["t0"]))
    for key in ("regain_time_s", "shot_time_s"):
        seconds = ep.get(key, np.nan)
        if np.isfinite(seconds):
            stop = min(stop, round(seconds * FPS) - 1)
    return max(stop, 0)
