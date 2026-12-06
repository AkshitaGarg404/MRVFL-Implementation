"""Sojourn-time prediction at the edge server (Sec. IV-C-1, Eq. 3).

The paper trains a regressor R(b) that minimises MAPE plus a regulariser:
    min_R  Σ_i |a_i − R(b_i)| / a_i  +  Ω(R)                            (Eq. 3)
and cites a wide-deep-recurrent model. We use a small MLP with the same
objective (MAPE loss, weight decay as Ω). It predicts the *remaining* time a
vehicle will stay in coverage from its current kinematic state.

Features b_i (all available to the server from Step 2 of MR-VFL):
    distance to RSU, speed, heading towards RSU (cos), road speed limit,
    time already spent in coverage.

SOJOURN_PREDICTOR=oracle bypasses the model and returns the true value.
"""

import numpy as np
import torch
import torch.nn as nn

from .grid import GridMobility


def features(state: dict, cfg) -> list:
    r = float(cfg.RSU_COVERAGE_RADIUS_M)
    return [state["dist"] / r, state["speed"] / 30.0, state["toward_rsu"],
            state["speed_limit"] / 30.0, state["time_in_cov"] / 60.0]


class SojournPredictor:
    def __init__(self, cfg, road_types, num_vehicles, seed):
        self.cfg = cfg
        self.mode = cfg.SOJOURN_PREDICTOR
        self.mape = None
        if self.mode == "mlp":
            self._train(road_types, num_vehicles, seed)

    def _collect(self, road_types, num_vehicles, seed, network_seed):
        """Simulate other vehicles on the *same road network* (the edge server's history of its
        own roads, Eq. 3) and record (features, remaining sojourn) pairs."""
        sim = GridMobility(self.cfg, num_vehicles, road_types, seed, network_seed=network_seed)
        horizon = float(self.cfg.SOJOURN_TRAIN_DURATION_S)
        sim.ensure(horizon)                  # also simulates the lookahead
        X, y = [], []
        step = int(round(1 / sim.dt))
        for s in range(0, int(horizon / sim.dt), step):
            t = s * sim.dt
            for vid in sim.records[s]:
                exit_ = sim.exit_time(vid, t)
                st = sim.state(vid, t)
                if exit_ - t > 0 and st is not None:
                    X.append(features(st, self.cfg))
                    y.append(exit_ - t)
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def _train(self, road_types, num_vehicles, seed):
        X, y = self._collect(road_types, num_vehicles, seed + 7919, network_seed=seed)
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(y))
        split = int(0.8 * len(y))
        tr, te = idx[:split], idx[split:]
        Xt, yt = torch.tensor(X), torch.tensor(y)

        h = int(self.cfg.SOJOURN_MLP_HIDDEN)
        self.net = nn.Sequential(nn.Linear(X.shape[1], h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1), nn.Softplus())
        opt = torch.optim.Adam(self.net.parameters(), lr=1e-3,
                               weight_decay=float(self.cfg.SOJOURN_MLP_WEIGHT_DECAY))  # Ω(R)
        for _ in range(int(self.cfg.SOJOURN_MLP_EPOCHS)):
            perm = torch.tensor(rng.permutation(tr))
            for start in range(0, len(perm), 256):
                b = perm[start:start + 256]
                pred = self.net(Xt[b]).squeeze(1)
                loss = ((yt[b] - pred).abs() / yt[b]).mean()                 # MAPE (Eq. 3)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            pred = self.net(Xt[te]).squeeze(1)
            self.mape = float(((yt[te] - pred).abs() / yt[te]).mean())

    def predict(self, state: dict, true_remaining: float) -> float:
        """Predicted remaining sojourn time (s) for a vehicle in `state`."""
        if self.mode == "oracle":
            return true_remaining
        with torch.no_grad():
            x = torch.tensor([features(state, self.cfg)], dtype=torch.float32)
            return float(self.net(x).item())


_PREDICTORS = {}


def get_predictor(cfg, road_types, num_vehicles, seed) -> SojournPredictor:
    """Train a predictor once per (scenario, seed) and reuse it (training takes a few seconds).
    `seed` must be the live simulation's seed: it fixes the road network the predictor learns."""
    key = (cfg.SOJOURN_PREDICTOR, tuple(road_types), num_vehicles, seed,
           cfg.RSU_COVERAGE_RADIUS_M, cfg.AREA_RADIUS_M)
    if key not in _PREDICTORS:
        _PREDICTORS[key] = SojournPredictor(cfg, road_types, num_vehicles, seed)
    return _PREDICTORS[key]
