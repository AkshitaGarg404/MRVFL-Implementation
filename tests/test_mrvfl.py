"""Unit tests for the MR-VFL building blocks.   Run:  pytest -q tests"""

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mrvfl.config import load_config, parse_value
from mrvfl.core.avfl import adaptive_epochs, amplification, e_low
from mrvfl.core.macro import linear_k, sigmoid_k
from mrvfl.fl.client import local_train
from mrvfl.fl.data import dirichlet_partition
from mrvfl.fl.models import build_model
from mrvfl.fl.server import aggregate
from mrvfl.mobility.grid import GridMobility
from mrvfl.network.channel import expected_tx_bits, rate_bps
from mrvfl.network.uplink import UplinkChannel, UploadJob
from mrvfl.schedulers.encoders import Mamba2Block, ssd_scan

CFG = load_config().replace(ROUNDS=50)


# ---------------------------------------------------------------- config
def test_config_parsing_and_overrides():
    assert parse_value("10,30") == [10, 30]
    assert parse_value("0.01") == 0.01 and parse_value("true") is True
    assert CFG.BATCH_SIZE == 64 and CFG.SYNC_LIMIT_S == 1000          # Table I
    cfg = load_config(overrides=["ROUNDS=7"])
    assert cfg.ROUNDS == 7
    with pytest.raises(KeyError):
        load_config(overrides=["NOT_A_KEY=1"])


# ---------------------------------------------------------------- data / FL
def test_dirichlet_partition_disjoint_cover_and_min_size():
    labels = np.repeat(np.arange(10), 100)
    parts = dirichlet_partition(labels, 200, 0.1, np.random.default_rng(0), min_size=2)
    all_idx = np.concatenate(parts)
    assert len(all_idx) == len(labels) == len(np.unique(all_idx))
    assert min(len(p) for p in parts) >= 2


def test_aggregate_weighted_mean():
    w = torch.zeros(3)
    out = aggregate(w, [torch.tensor([1.0, 0, 0]), torch.tensor([0, 1.0, 0])], weights=[3, 1])
    assert torch.allclose(out, torch.tensor([0.75, 0.25, 0.0]))
    assert torch.equal(aggregate(w, [], []), w)


def test_local_train_does_not_modify_global_and_reduces_loss():
    torch.manual_seed(0)
    model = build_model("cnn2", 1, 10, 28)
    w0 = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    w0_copy = w0.clone()
    x, y = torch.randn(64, 1, 28, 28), torch.randint(0, 10, (64,))
    before = torch.nn.functional.cross_entropy(model(x), y).item()
    delta = local_train(model, w0, x, y, 5, 0.05, 16, torch.Generator().manual_seed(0))
    assert torch.equal(w0, w0_copy)                    # global vector untouched
    torch.nn.utils.vector_to_parameters(w0 + delta, model.parameters())
    assert torch.nn.functional.cross_entropy(model(x), y).item() < before


# ---------------------------------------------------------------- AVFL
def test_adaptive_epochs_eq21():
    # usable = 22 / 1.1 = 20 s; minus 2 s overhead = 18 s; 1.5 s per epoch -> 12, capped at E=5
    assert adaptive_epochs(22.0, 2.0, 1.5, 5, CFG) == 5
    # usable = 11 / 1.1 = 10 s; minus 2 = 8 s -> floor(8 / 1.5) = 5 -> 5; with 2.0 s per epoch -> 4
    assert adaptive_epochs(11.0, 2.0, 2.0, 5, CFG) == 4
    assert adaptive_epochs(1.0, 2.0, 1.5, 5, CFG) == 0


def test_amplification_respects_corollary_v3():
    E = 5
    for e in range(1, E):
        beta = E / e
        assert amplification("avfl_a", e, E, CFG) == 1.0
        assert amplification("fdl_fl", e, E, CFG) == pytest.approx(beta)
        a = amplification("avfl", e, E, CFG)
        assert 1.0 <= a < beta                         # α < β
    assert amplification("avfl", E, E, CFG) == 1.0
    for elow in range(1, E + 1):                       # Eq. 13: α <= E / E_low
        for e in range(1, E):
            assert amplification("avfl", e, E, CFG, elow=elow) <= E / elow + 1e-9


def test_e_low_range():
    E = 5
    lo, hi = math.ceil(CFG.ELOW_MIN_FRACTION * E), math.ceil(CFG.ELOW_MAX_FRACTION * E)
    assert e_low(1.0, 1.0, 0, 100, E, CFG) == max(1, lo)        # rich data, early round
    assert e_low(0.0, 0.0, 99, 100, E, CFG) == hi                # poor data, late round


def test_macro_schedules():
    ks = [sigmoid_k(r, CFG) for r in range(CFG.ROUNDS)]
    assert ks == sorted(ks)                                      # non-decreasing
    assert ks[0] >= CFG.MACRO_K0 and ks[-1] <= CFG.MACRO_KMAX
    assert linear_k(0, CFG) == CFG.MACRO_K0 and linear_k(CFG.ROUNDS - 1, CFG) == CFG.MACRO_KMAX


# ---------------------------------------------------------------- channel / uplink
def test_rate_sharing_and_interference_reduce_rate():
    r1 = rate_bps(20e6, 0.5, 1e-11, 1.0, CFG)
    assert rate_bps(20e6, 0.5, 1e-11, 1.0, CFG, n_sharing=2) == pytest.approx(r1 / 2)
    assert rate_bps(20e6, 0.5, 1e-11, 1.0, CFG, interference_w=1e-12) < r1
    assert expected_tx_bits(12000 * 10, CFG) == pytest.approx(12000 * 10 / (1 - CFG.PACKET_LOSS_RATIO))


def _job(vid, ready, bw_mhz, deadline=1e9, bits=1e6):
    return UploadJob(vid=vid, ready=ready, bits=bits, bandwidth=bw_mhz * 1e6, power=0.5,
                     gain=1e-10, fading=1.0, deadline=deadline)


def test_uplink_single_job_time_matches_rate():
    ch = UplinkChannel(CFG, 0.0)
    j = _job(0, 1.0, 20)
    ch.add(j)
    ch.advance(100.0)
    assert j.status == "done"
    assert j.end - j.start == pytest.approx(1e6 / rate_bps(20e6, 0.5, 1e-10, 1.0, CFG), rel=1e-6)


def test_uplink_waits_when_bandwidth_full_and_fails_at_deadline():
    ch = UplinkChannel(CFG, 0.0)
    a, b, c = _job(0, 0.0, 30), _job(1, 0.0, 30), _job(2, 0.0, 10, deadline=1e-3, bits=1e9)
    for j in (a, b, c):
        ch.add(j)
    ch.advance(1000.0)
    assert a.status == "done" and b.status == "done"
    assert b.start >= a.end - 1e-9                    # 30 + 30 MHz > 50 MHz: b waited (T_wt)
    assert c.status == "failed"


def test_uplink_oversized_request_does_not_block_queue():
    # Regression (Fig. 10 resource phase): a 30 MHz request in a 25 MHz pool used to
    # wait forever and, with FIFO admission, block every job behind it.
    ch = UplinkChannel(CFG.replace(SERVER_BANDWIDTH_MHZ=25), 0.0)
    big, small = _job(0, 0.0, 30), _job(1, 0.0, 10)
    ch.add(big)
    ch.add(small)
    ch.advance(1000.0)
    assert big.status == "done" and small.status == "done"
    assert big.bandwidth == pytest.approx(25e6)


# ---------------------------------------------------------------- mobility
def test_grid_mobility_coverage_intervals_are_consistent():
    sim = GridMobility(CFG, 200, list(range(8)), seed=0)
    sim.ensure(600)
    for vid, ivs in enumerate(sim.intervals):
        for enter, exit_ in ivs:
            assert exit_ > enter
    vids = sim.in_coverage_at(100.0)
    for v in vids:
        assert sim.state(v, 100.0)["dist"] <= CFG.RSU_COVERAGE_RADIUS_M + 1e-6
        assert sim.exit_time(v, 100.0) > 100.0
    speeds_kmh = sim.v * 3.6
    assert speeds_kmh.max() <= max(CFG.ROAD_TYPE_SPEEDS_KMH) * 1.5 + 1


def test_network_seed_fixes_roads_not_vehicles():
    # Regression: the sojourn predictor must learn on the live run's roads (seed 2 had a
    # predictor trained on other roads that predicted ~2% of the true sojourn).
    live = GridMobility(CFG, 50, list(range(8)), seed=2)
    hist = GridMobility(CFG, 50, list(range(8)), seed=2 + 7919, network_seed=2)
    other = GridMobility(CFG, 50, list(range(8)), seed=2 + 7919)
    assert np.array_equal(live.road_speed, hist.road_speed)
    assert not np.array_equal(hist.pos, live.pos)                 # different vehicles
    assert np.array_equal(hist.pos, other.pos)                    # vehicle stream unchanged


# ---------------------------------------------------------------- Mamba scan
def test_ssd_scan_matches_naive_recurrence():
    torch.manual_seed(0)
    b, L, h, p, n = 2, 150, 3, 4, 5
    x, dt = torch.randn(b, L, h, p), torch.rand(b, L, h)
    A, B, C = -torch.rand(h) - 0.1, torch.randn(b, L, n), torch.randn(b, L, n)
    H, ys = torch.zeros(b, h, p, n), []
    for t in range(L):
        H = H * torch.exp(dt[:, t] * A)[..., None, None] + \
            dt[:, t][..., None, None] * x[:, t][..., None] * B[:, t][:, None, None, :]
        ys.append(torch.einsum("bhpn,bn->bhp", H, C[:, t]))
    assert torch.allclose(ssd_scan(x, dt, A, B, C, chunk=64), torch.stack(ys, 1), atol=1e-4)


def test_causal_conv_matches_depthwise_conv1d():
    torch.manual_seed(0)
    blk = Mamba2Block(64, 16, 32)
    conv = torch.nn.Conv1d(blk.conv_dim, blk.conv_dim, blk.d_conv, groups=blk.conv_dim, padding=blk.d_conv - 1)
    with torch.no_grad():
        conv.weight.copy_(blk.conv_weight.T.unsqueeze(1))
        conv.bias.copy_(blk.conv_bias)
    x = torch.randn(2, 10, blk.conv_dim)
    ref = conv(x.transpose(1, 2))[..., :10].transpose(1, 2)
    assert torch.allclose(blk.causal_conv(x), ref, atol=1e-5)
