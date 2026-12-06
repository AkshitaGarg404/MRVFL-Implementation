"""Channel and transmission-time models (Sec. IV-C-3).

    h_v(t) = h_PL · h_SS(t) · h_LS(t)                                   (Eq. 7)
    r_v    = B · log2(1 + p_v h_v / N0)                                 (Eq. 5, no competition)
    r_v^c  = B/|C_v| · log2(1 + p_v h_v α_v / (N0 + Σ_{u∈C_v} p_u h_u α_u))   (Eq. 8)
    N_v    = (ε/ε_u) / (1 − λ_pl)   expected packet transmissions       (Eq. 6)

Table I values: path-loss constant −40 dB at reference distance 1 m, exponent 4,
small-scale fading gain 1, noise PSD −174 dBm/Hz.
Assumptions (mrvfl.env): log-normal shadowing, Rayleigh/Rician fading choice,
packet loss ratio and packet size.
"""

import math

import numpy as np


def dbm_to_watt(dbm: float) -> float:
    return 10 ** ((dbm - 30) / 10)


def db_to_linear(db: float) -> float:
    return 10 ** (db / 10)


def path_loss_gain(dist_m: float, cfg) -> float:
    """h_PL: constant · (d / d0)^(−exponent), with d clipped to >= d0."""
    d = max(dist_m, float(cfg.REFERENCE_DISTANCE_M))
    return db_to_linear(cfg.PATH_LOSS_CONSTANT_DB) * (d / cfg.REFERENCE_DISTANCE_M) ** (-cfg.PATH_LOSS_EXPONENT)


def channel_gain(dist_m: float, cfg, rng: np.random.Generator) -> float:
    """Eq. 7: h = h_PL · h_SS · h_LS. h_SS is its Table-I mean (1); h_LS is log-normal shadowing."""
    h_ls = db_to_linear(rng.normal(0.0, cfg.SHADOWING_STD_DB))
    return path_loss_gain(dist_m, cfg) * cfg.SMALL_SCALE_FADING_GAIN * h_ls


def fading_power(dist_m: float, cfg, rng: np.random.Generator) -> float:
    """α_v in Eq. 8: unit-mean power of a Rayleigh or Rician fading coefficient.

    Paper: "follows either Rayleigh or Rician distribution depending on the
    vehicle's environment". With FADING_MODEL=auto we use Rician (line of sight)
    within LOS_DISTANCE_M of the RSU and Rayleigh beyond it.
    """
    model = cfg.FADING_MODEL
    if model == "auto":
        model = "rician" if dist_m <= cfg.LOS_DISTANCE_M else "rayleigh"
    if model == "rayleigh":
        return rng.exponential(1.0)                       # |CN(0,1)|^2
    k = float(cfg.RICIAN_K)                               # Rician with unit mean power
    los = math.sqrt(k / (k + 1))
    nlos = math.sqrt(1 / (2 * (k + 1)))
    re, im = los + nlos * rng.normal(), nlos * rng.normal()
    return re * re + im * im


def noise_watt(bandwidth_hz: float, cfg) -> float:
    """N0 over the used bandwidth = PSD (dBm/Hz) · B."""
    return dbm_to_watt(cfg.NOISE_PSD_DBM_HZ) * bandwidth_hz


def rate_bps(bandwidth_hz, power_w, gain, fading, cfg, n_sharing=1, interference_w=0.0) -> float:
    """Eq. 8 (reduces to Eq. 5 when n_sharing=1, interference=0, fading=1)."""
    sinr = power_w * gain * fading / (noise_watt(bandwidth_hz, cfg) + interference_w)
    return bandwidth_hz / n_sharing * math.log2(1 + sinr)


def model_bits(num_params: int, cfg) -> float:
    """ε: model size in bits."""
    return float(num_params) * cfg.BITS_PER_PARAM


def expected_tx_bits(bits: float, cfg) -> float:
    """Eq. 6: expected bits actually sent when packets are lost with prob λ_pl."""
    n_packets = math.ceil(bits / cfg.PACKET_SIZE_BITS)
    return n_packets / (1 - cfg.PACKET_LOSS_RATIO) * cfg.PACKET_SIZE_BITS


def sampled_tx_bits(bits: float, cfg, rng: np.random.Generator) -> float:
    """One realisation of Eq. 6: retransmissions follow a negative binomial."""
    n_packets = math.ceil(bits / cfg.PACKET_SIZE_BITS)
    failures = rng.negative_binomial(n_packets, 1 - cfg.PACKET_LOSS_RATIO)
    return (n_packets + failures) * cfg.PACKET_SIZE_BITS


def downlink_time(bits: float, dist_m: float, cfg, rng) -> float:
    """Time to broadcast the global model from the server (Table I server bandwidth/power)."""
    if not cfg.INCLUDE_DOWNLINK:
        return 0.0
    bw = cfg.SERVER_BANDWIDTH_MHZ * 1e6
    r = rate_bps(bw, dbm_to_watt(cfg.SERVER_TX_POWER_DBM), channel_gain(dist_m, cfg, rng),
                 fading_power(dist_m, cfg, rng), cfg)
    return expected_tx_bits(bits, cfg) / r


def predicted_uplink_time(bits, bandwidth_hz, power_w, dist_m, cfg) -> float:
    """Eq. 5 + Eq. 6 with mean channel (no shadowing/fading realisation, no competition).

    This is the T_com estimate a vehicle reports in Step 2 / the server plans with.
    """
    r = rate_bps(bandwidth_hz, power_w, path_loss_gain(dist_m, cfg) * cfg.SMALL_SCALE_FADING_GAIN, 1.0, cfg)
    return expected_tx_bits(bits, cfg) / r
