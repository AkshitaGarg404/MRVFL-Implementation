"""Python replacement for SUMO: Manhattan-grid roads + IDM car following.

Paper (Sec. VI): vehicles move in a circular area of radius 2.5 km, using the
Intelligent Driver Model (micro-movement) and the Manhattan model
(macro-movement: go straight / turn at intersections), with 8 road types.

Model
-----
* Roads are straight lines x = k*block (vertical) and y = k*block (horizontal).
  Each road gets one of the allowed road types; each type has a speed limit.
* A fixed fleet of vehicles (fleet size = density * area). When a vehicle
  leaves the circle it immediately re-enters at a random boundary point, so the
  density stays constant and every vehicle keeps its identity (and its FL data).
* Each step (dt seconds) every vehicle:
    1. finds its leader on the same road and direction,
    2. updates its speed with IDM,
    3. moves; when it crosses an intersection it goes straight / left / right.
* A single RSU sits at the centre (0, 0). A vehicle is "in coverage" while its
  distance to the RSU is <= RSU_COVERAGE_RADIUS_M. Each continuous stay is one
  coverage interval [enter, exit] = one sojourn.

The simulator runs lazily: `ensure(t)` advances it so that everything up to
t + lookahead is known (the server needs exit times to evaluate sojourn).
"""

import math

import numpy as np

# Direction codes: (axis, sign). axis 0 = moving along x on a horizontal road,
# axis 1 = moving along y on a vertical road.
KMH = 1 / 3.6


class GridMobility:
    def __init__(self, cfg, num_vehicles: int, road_types: list, seed: int, network_seed: int = None):
        """seed drives the vehicles; network_seed (default: seed) drives which road type each
        road gets. Same network_seed = same roads, e.g. for the sojourn predictor's history."""
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.R = float(cfg.AREA_RADIUS_M)
        self.block = float(cfg.GRID_BLOCK_M)
        self.rc2 = float(cfg.RSU_COVERAGE_RADIUS_M) ** 2
        self.dt = float(cfg.MOBILITY_DT_S)
        self.lookahead = float(cfg.MOBILITY_LOOKAHEAD_S)
        self.n = num_vehicles

        # Road k (k = -m..m) sits at coordinate k*block on each axis.
        self.m = int(self.R // self.block)
        n_roads = 2 * self.m + 1
        speeds = np.array(cfg.ROAD_TYPE_SPEEDS_KMH, dtype=float) * KMH
        # road_speed[axis][k + m] = speed limit of that road (m/s)
        self.road_speed = speeds[self.rng.choice(road_types, size=(2, n_roads))]
        if network_seed is not None and network_seed != seed:
            # roads from the network seed; self.rng has already made the same number of draws,
            # so the vehicles' random stream is unchanged
            self.road_speed = speeds[np.random.default_rng(network_seed).choice(road_types, size=(2, n_roads))]

        # Per-vehicle state (arrays of length n).
        self.axis = np.zeros(self.n, dtype=int)     # 0: horizontal road, 1: vertical road
        self.sign = np.ones(self.n, dtype=int)      # +1 / -1 travel direction along the axis
        self.road = np.zeros(self.n, dtype=int)     # road index k in [-m, m]
        self.pos = np.zeros(self.n)                 # coordinate along the axis (m)
        self.v = np.zeros(self.n)                   # speed (m/s)
        self.driver = np.clip(self.rng.normal(1.0, cfg.DRIVER_SPEED_STD, self.n), 0.5, 1.5)

        for i in range(self.n):                     # random initial position, speed
            self._place(i, on_boundary=False)

        # Coverage book-keeping.
        self.t = 0.0
        self.in_cov = self._coverage_mask()
        self.intervals = [[] for _ in range(self.n)]          # per vehicle: [enter, exit]
        for i in np.where(self.in_cov)[0]:
            self.intervals[i].append([0.0, math.inf])
        self.records = {}                                      # step -> {vid: state tuple}
        self._record()

    # ------------------------------------------------------------------ geometry
    def xy(self, i=None):
        """(x, y) of all vehicles (or vehicle i)."""
        idx = slice(None) if i is None else i
        coord = self.road[idx] * self.block
        x = np.where(self.axis[idx] == 0, self.pos[idx], coord)
        y = np.where(self.axis[idx] == 0, coord, self.pos[idx])
        return x, y

    def _coverage_mask(self):
        x, y = self.xy()
        return x * x + y * y <= self.rc2

    def _limit(self, i):
        return self.road_speed[self.axis[i], self.road[i] + self.m] * self.driver[i]

    def _place(self, i, on_boundary: bool):
        """Put vehicle i on a random road: anywhere inside (start) or entering at the edge."""
        axis = self.rng.integers(2)
        k = self.rng.integers(-self.m, self.m + 1)
        half = math.sqrt(max(self.R ** 2 - (k * self.block) ** 2, 0.0))  # road half-length inside circle
        sign = self.rng.choice([-1, 1])
        pos = -sign * (half - 1.0) if on_boundary else self.rng.uniform(-half, half)
        self.axis[i], self.road[i], self.sign[i], self.pos[i] = axis, k, sign, pos
        self.v[i] = self.rng.uniform(0.3, 1.0) * self._limit(i)     # random initial speed

    # ------------------------------------------------------------------ dynamics
    def _idm_accel(self):
        """IDM acceleration for every vehicle, with the leader on the same lane."""
        c = self.cfg
        a_max, b, T, s0, L = (c.IDM_MAX_ACCEL, c.IDM_COMFORT_DECEL, c.IDM_TIME_HEADWAY_S,
                              c.IDM_MIN_GAP_M, c.VEHICLE_LENGTH_M)
        v0 = self.road_speed[self.axis, self.road + self.m] * self.driver
        gap = np.full(self.n, np.inf)
        dv = np.zeros(self.n)

        # A "lane" = (axis, road, direction). Sort by progress along the lane;
        # the leader of each vehicle is the next one in that order.
        lane = (self.axis * (2 * self.m + 1) + (self.road + self.m)) * 2 + (self.sign > 0)
        progress = self.pos * self.sign
        order = np.lexsort((progress, lane))
        same_lane = lane[order][1:] == lane[order][:-1]
        follower, leader = order[:-1][same_lane], order[1:][same_lane]
        gap[follower] = np.maximum(progress[leader] - progress[follower] - L, 0.1)
        dv[follower] = self.v[follower] - self.v[leader]

        s_star = s0 + np.maximum(0.0, self.v * T + self.v * dv / (2 * math.sqrt(a_max * b)))
        return a_max * (1 - (self.v / v0) ** 4 - (s_star / gap) ** 2)

    def _step(self):
        self.v = np.maximum(0.0, self.v + self._idm_accel() * self.dt)
        old = self.pos.copy()
        self.pos = self.pos + self.sign * self.v * self.dt

        # Intersections: crossed if floor(pos/block) changed (roads every `block` metres).
        crossed = np.floor(old / self.block) != np.floor(self.pos / self.block)
        for i in np.where(crossed)[0]:
            self._maybe_turn(i, old[i])

        # Vehicles that left the circle re-enter at a random boundary point.
        x, y = self.xy()
        for i in np.where(x * x + y * y > self.R ** 2)[0]:
            self._place(i, on_boundary=True)

        self.t += self.dt
        self._update_coverage()
        self._record()

    def _maybe_turn(self, i, old_pos):
        p_straight, p_left, _ = self.cfg.TURN_PROBS
        u = self.rng.random()
        if u < p_straight:
            return
        # Intersection coordinate that was crossed, and distance travelled past it.
        k_cross = int(np.floor(max(old_pos, self.pos[i]) / self.block))
        inter = k_cross * self.block
        if abs(k_cross) > self.m:
            return
        overshoot = abs(self.pos[i] - inter)
        cur_coord = self.road[i] * self.block          # our road's coordinate on the other axis
        # Left turn = rotate the heading +90 degrees, right = -90 degrees.
        left = u < p_straight + p_left
        hx, hy = (self.sign[i], 0) if self.axis[i] == 0 else (0, self.sign[i])
        nx, ny = (-hy, hx) if left else (hy, -hx)
        self.axis[i] = 0 if nx != 0 else 1
        self.sign[i] = nx if nx != 0 else ny
        self.road[i] = k_cross
        self.pos[i] = cur_coord + self.sign[i] * overshoot
        self.v[i] = min(self.v[i], self._limit(i))    # don't exceed the new road's limit

    def _update_coverage(self):
        now = self._coverage_mask()
        for i in np.where(now & ~self.in_cov)[0]:      # entered coverage
            self.intervals[i].append([self.t, math.inf])
        for i in np.where(~now & self.in_cov)[0]:      # left coverage
            self.intervals[i][-1][1] = self.t
        self.in_cov = now

    def _record(self):
        """Store the state of in-coverage vehicles only (keeps memory small)."""
        idx = np.where(self.in_cov)[0]
        x, y = self.xy()
        step = int(round(self.t / self.dt))
        self.records[step] = {int(i): (x[i], y[i], self.v[i], self.axis[i], self.sign[i],
                                       self._limit(i)) for i in idx}

    # ------------------------------------------------------------------ queries
    def ensure(self, t: float):
        """Simulate until time t + lookahead is known."""
        while self.t < t + self.lookahead:
            self._step()

    def in_coverage_at(self, t: float) -> list:
        self.ensure(t)
        return sorted(self.records[int(t // self.dt)].keys())

    def arrivals_between(self, t0: float, t1: float) -> list:
        """(enter_time, vid) for coverage entries with t0 < enter_time <= t1, time-ordered."""
        self.ensure(t1)
        out = [(iv[0], vid) for vid, ivs in enumerate(self.intervals)
               for iv in ivs if t0 < iv[0] <= t1]
        return sorted(out)

    def exit_time(self, vid: int, t: float) -> float:
        """End of the coverage interval that contains t (true value, used as ground truth)."""
        self.ensure(t)
        for enter, exit_ in self.intervals[vid]:
            if enter <= t < exit_:
                return exit_ if exit_ != math.inf else t + self.lookahead
        return t  # not in coverage

    def enter_time(self, vid: int, t: float) -> float:
        for enter, exit_ in self.intervals[vid]:
            if enter <= t < exit_:
                return enter
        return t

    def state(self, vid: int, t: float) -> dict:
        """Kinematic state of an in-coverage vehicle at time t (for prediction and channel)."""
        self.ensure(t)
        rec = self.records[int(t // self.dt)].get(vid)
        if rec is None:
            return None
        x, y, v, axis, sign, limit = rec
        dist = math.hypot(x, y)
        hx, hy = (sign, 0) if axis == 0 else (0, sign)
        # cos of angle between heading and the direction towards the RSU (1 = driving at it)
        toward = (-(x * hx + y * hy) / dist) if dist > 1e-6 else 0.0
        return {"x": x, "y": y, "speed": v, "dist": dist, "toward_rsu": toward,
                "speed_limit": limit, "time_in_cov": t - self.enter_time(vid, t)}

    def sojourn_samples(self) -> list:
        """All completed coverage durations so far (for calibration)."""
        return [e - s for ivs in self.intervals for s, e in ivs if e != math.inf]
