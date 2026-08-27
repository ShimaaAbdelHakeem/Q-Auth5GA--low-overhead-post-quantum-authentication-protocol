#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import csv
import json
import math
import time
import hmac
import hashlib
import random
import secrets
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict, deque

import numpy as np
import matplotlib.pyplot as plt

try:
    import oqs
except Exception as exc:
    raise RuntimeError("liboqs/python-oqs is required for this simulator") from exc


# ============================================================
# Global configuration
# ============================================================

SIG_ALG = "Dilithium3"
KEM_ALG = "Kyber768"

RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

DEFAULT_SIM_TIME_S = 1200.0
DEFAULT_DT_S = 0.1
DEFAULT_RUNS_PER_SCENARIO = 3

# freshness / session
FRESHNESS_MS = 10_000
KMAC_WINDOW_S = 1.0
GNB_CERT_VALIDITY_S = 3600.0
OBU_CREDENTIAL_VALIDITY_S = 3600.0
SESSION_REUSE_S = 300.0
NEIGHBOR_STALE_S = 6.0
KEEPALIVE_MAX_S = 2.0
MAX_REPLAY_WINDOW = 256

# FULL calibration
# Rare FULL policy to push closer to ~2–3% FULL share
FULL_BEACON_COOLDOWN_S = 35.0
FULL_MAX_NEW_PAIRS_PER_EVENT = 4

# modeled control-plane timing components for end-to-end reporting
MODEL_GNB_REG_MS = 0.086
MODEL_AKA_MS = 2.000
MODEL_OBU_REG_MS = 0.006

# directories
RESULTS_DIR = "results_clean"
PLOTS_DIR = "plots_clean"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# plotting for single-column paper
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "font.weight": "bold",
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.3,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.0,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})

# trajectory sampling
TRAJ_SAMPLE_EVERY_STEPS = 10


# ============================================================
# Scenarios
# ============================================================

class ScenarioType(Enum):
    TEST_SMALL = "TEST_SMALL"
    URBAN_CONGESTED = "URBAN_CONGESTED"
    HIGHWAY = "HIGHWAY"
    RURAL = "RURAL"
    CITY_CENTER = "CITY_CENTER"


SCENARIO_CONFIGS: Dict[ScenarioType, Dict[str, Any]] = {
    ScenarioType.TEST_SMALL: {
        "num_obus": 10,
        "num_gnbs": 2,
        "area_size": (1000.0, 1000.0),
        "mobility_model": "urban_grid",
        "max_speed_mps": 10.0,
        "beacon_interval_s": 1.0,
        "bsm_interval_s": 0.5,
        "position_trigger_m": 6.0,
        "v2v_range_m": 300.0,
        "gnb_coverage_m": 300.0,
        "lanes": 2,
        "channel_base_success": 0.995,
        "channel_congestion_scale": 0.0035,
    },
    ScenarioType.URBAN_CONGESTED: {
        "num_obus": 80,
        "num_gnbs": 6,
        "area_size": (2000.0, 2000.0),
        "mobility_model": "urban_grid",
        "max_speed_mps": 15.0,
        "beacon_interval_s": 1.0,
        "bsm_interval_s": 0.5,
        "position_trigger_m": 6.0,
        "v2v_range_m": 340.0,
        "gnb_coverage_m": 350.0,
        "lanes": 2,
        "channel_base_success": 0.993,
        "channel_congestion_scale": 0.0045,
    },
    ScenarioType.HIGHWAY: {
        "num_obus": 60,
        "num_gnbs": 8,
        "area_size": (8000.0, 24.0),
        "mobility_model": "highway",
        "max_speed_mps": 33.0,
        "beacon_interval_s": 0.6,
        "bsm_interval_s": 0.3,
        "position_trigger_m": 10.0,
        "v2v_range_m": 500.0,
        "gnb_coverage_m": 700.0,
        "lanes": 3,
        "channel_base_success": 0.994,
        "channel_congestion_scale": 0.0030,
    },
    ScenarioType.RURAL: {
        "num_obus": 30,
        "num_gnbs": 3,
        "area_size": (12000.0, 12000.0),
        "mobility_model": "rural_clustered",
        "max_speed_mps": 25.0,
        "beacon_interval_s": 2.0,
        "bsm_interval_s": 1.0,
        "position_trigger_m": 15.0,
        "v2v_range_m": 650.0,
        "gnb_coverage_m": 900.0,
        "lanes": 1,
        "channel_base_success": 0.996,
        "channel_congestion_scale": 0.0020,
    },
    ScenarioType.CITY_CENTER: {
        "num_obus": 100,
        "num_gnbs": 10,
        "area_size": (1200.0, 1200.0),
        "mobility_model": "urban_dense",
        "max_speed_mps": 12.0,
        "beacon_interval_s": 0.8,
        "bsm_interval_s": 0.2,
        "position_trigger_m": 5.0,
        "v2v_range_m": 300.0,
        "gnb_coverage_m": 260.0,
        "lanes": 2,
        "channel_base_success": 0.991,
        "channel_congestion_scale": 0.0060,
    },
}


# ============================================================
# Helpers
# ============================================================

def mean_or_zero(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def hkdf_sha256(ikm: bytes, salt: bytes = b"", info: bytes = b"", length: int = 32) -> bytes:
    if not salt:
        salt = b"\x00" * hashlib.sha256().digest_size
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    t = b""
    okm = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm += t
        counter += 1
    return okm[:length]


def hmac_sha256_short(key: bytes, msg: bytes, length: int = 16) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()[:length]


def derive_seed_pq(k_amf: bytes, supi: bytes) -> bytes:
    return hkdf_sha256(k_amf, salt=supi, info=b"PQ-Seed", length=32)


def derive_pid(k_amf: bytes, rand: bytes, sn: bytes) -> bytes:
    return hashlib.sha256(k_amf + rand + sn).digest()[:8]


def derive_v2i_session_key(k_amf: bytes, pk_obu_kem: bytes) -> bytes:
    return hkdf_sha256(k_amf + pk_obu_kem, info=b"V2I-Session-Key", length=32)


def derive_epoch_beacon_key(epoch_secret: bytes, epoch_idx: int) -> bytes:
    return hkdf_sha256(epoch_secret, info=f"BeaconEpoch:{epoch_idx}".encode(), length=32)


def derive_v2v_session_key(shared_secret: bytes, pid_a: bytes, pid_b: bytes) -> bytes:
    low, high = (pid_a, pid_b) if pid_a < pid_b else (pid_b, pid_a)
    return hkdf_sha256(shared_secret, salt=low + high, info=b"V2V-Session-Key", length=32)


def derive_kmac(session_key: bytes, sender_ts_ms: int) -> bytes:
    window_idx = int((sender_ts_ms / 1000.0) // KMAC_WINDOW_S)
    return hkdf_sha256(session_key, info=f"KMAC:{window_idx}".encode(), length=32)


def np_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def canonical_pair(pid_a: bytes, pid_b: bytes) -> Tuple[bytes, bytes]:
    return (pid_a, pid_b) if pid_a < pid_b else (pid_b, pid_a)


def pair_initiator(pid_a: bytes, pid_b: bytes) -> bytes:
    return pid_a if pid_a < pid_b else pid_b


# ============================================================
# OQS wrappers
# ============================================================

class SignatureSuite:
    def __init__(self, alg: str = SIG_ALG):
        self.alg = alg

    def keygen(self) -> Tuple[bytes, Any]:
        signer = oqs.Signature(self.alg)
        pub = signer.generate_keypair()
        return pub, signer

    def sign(self, signer: Any, data: bytes) -> bytes:
        return signer.sign(data)

    def verify(self, pub: bytes, data: bytes, signature: bytes) -> bool:
        verifier = oqs.Signature(self.alg)
        try:
            return verifier.verify(data, signature, pub)
        except Exception:
            return False


class KEMSuite:
    def __init__(self, alg: str = KEM_ALG):
        self.alg = alg

    def keygen(self) -> Tuple[bytes, Any]:
        kem = oqs.KeyEncapsulation(self.alg)
        pub = kem.generate_keypair()
        return pub, kem

    def encaps(self, peer_pub: bytes) -> Tuple[bytes, bytes]:
        kem = oqs.KeyEncapsulation(self.alg)
        return kem.encap_secret(peer_pub)

    def decaps(self, kem_obj: Any, ciphertext: bytes) -> bytes:
        return kem_obj.decap_secret(ciphertext)


SIG = SignatureSuite()
KEM = KEMSuite()


# ============================================================
# Certificate registry
# ============================================================

class CertRegistry:
    cert_to_id: Dict[bytes, int] = {}
    id_to_cert: Dict[int, bytes] = {}
    next_id: int = 1

    @classmethod
    def reset(cls) -> None:
        cls.cert_to_id.clear()
        cls.id_to_cert.clear()
        cls.next_id = 1

    @classmethod
    def register(cls, cert_blob: bytes) -> int:
        if cert_blob in cls.cert_to_id:
            return cls.cert_to_id[cert_blob]
        cid = cls.next_id
        cls.next_id += 1
        cls.cert_to_id[cert_blob] = cid
        cls.id_to_cert[cid] = cert_blob
        return cid

    @classmethod
    def fetch(cls, cid: int) -> Optional[bytes]:
        return cls.id_to_cert.get(cid)


# ============================================================
# Messages and state
# ============================================================

@dataclass
class GNBLongTermCertificate:
    gnb_id: str
    pk_gnb_kem: bytes
    pk_gnb_sig: bytes
    valid_until_s: float
    etmu_signature: bytes

    def tbs(self) -> bytes:
        return self.gnb_id.encode() + self.pk_gnb_kem + self.pk_gnb_sig + int(self.valid_until_s).to_bytes(8, "big")


@dataclass
class OBUShortTermCredential:
    pid: bytes
    pk_obu_sig: bytes
    valid_until_s: float
    gnb_id: str
    gnb_signature: bytes

    def tbs(self) -> bytes:
        return self.pid + self.pk_obu_sig + self.gnb_id.encode() + int(self.valid_until_s).to_bytes(8, "big")

    def serialize(self) -> bytes:
        return self.pid + self.pk_obu_sig + int(self.valid_until_s).to_bytes(8, "big") + self.gnb_id.encode() + b"|" + self.gnb_signature


@dataclass
class BeaconMessage:
    sender_pid: bytes
    beacon_type: str  # FULL / REF
    ts_ms: int
    seq: int
    credential_blob: Optional[bytes]
    eph_pub: Optional[bytes]
    cert_id: Optional[int]
    auth_tag: bytes

    def body(self) -> bytes:
        parts = [
            b"B",
            self.sender_pid,
            self.beacon_type.encode(),
            self.ts_ms.to_bytes(8, "big"),
            self.seq.to_bytes(4, "big"),
        ]
        if self.beacon_type == "FULL":
            cred = self.credential_blob or b""
            eph = self.eph_pub or b""
            parts.extend([
                len(cred).to_bytes(2, "big"), cred,
                len(eph).to_bytes(2, "big"), eph,
            ])
        else:
            parts.extend([(self.cert_id or 0).to_bytes(2, "big")])
        return b"".join(parts)

    def size_bytes(self) -> int:
        return len(self.body()) + 2 + len(self.auth_tag)


@dataclass
class BeaconResponseMessage:
    responder_pid: bytes
    target_pid: bytes
    sender_ts_ms: int
    eph_id: bytes
    ciphertext: bytes

    def body(self) -> bytes:
        return (
            b"R"
            + self.responder_pid
            + self.target_pid
            + self.sender_ts_ms.to_bytes(8, "big")
            + self.eph_id
            + len(self.ciphertext).to_bytes(2, "big")
            + self.ciphertext
        )

    def size_bytes(self) -> int:
        return len(self.body())


@dataclass
class BSMMessage:
    sender_pid: bytes
    target_pid: bytes
    seq: int
    sender_ts_ms: int
    payload: Dict[str, Any]
    mac: bytes

    def signed_bytes(self) -> bytes:
        payload_bytes = json.dumps(self.payload, sort_keys=True, separators=(",", ":")).encode()
        return (
            b"D"
            + self.sender_pid
            + self.target_pid
            + self.seq.to_bytes(4, "big")
            + self.sender_ts_ms.to_bytes(8, "big")
            + len(payload_bytes).to_bytes(2, "big")
            + payload_bytes
        )

    def size_bytes(self) -> int:
        return len(self.signed_bytes()) + len(self.mac)


@dataclass
class NeighborState:
    credential: Optional[OBUShortTermCredential] = None
    last_seen_s: float = -1e9
    last_full_seen_s: float = -1e9
    session_established: bool = False


@dataclass
class PendingFullHandshake:
    sender_pid: bytes
    receiver_pid: bytes
    eph_id: bytes
    beacon_gen_ms: float
    beacon_verify_ms: float
    kem_encaps_ms: float
    recv_kdf_ms: float
    response_tx_ms: float
    start_sim_s: float


# ============================================================
# Metrics
# ============================================================

@dataclass
class Phase1Metrics:
    gnb_reg_modeled_ms: List[float] = field(default_factory=list)
    gnb_pq_keygen_ms: List[float] = field(default_factory=list)
    gnb_cert_issue_ms: List[float] = field(default_factory=list)
    gnb_init_e2e_ms: List[float] = field(default_factory=list)


@dataclass
class Phase2Metrics:
    obu_reg_modeled_ms: List[float] = field(default_factory=list)
    aka_modeled_ms: List[float] = field(default_factory=list)
    pq_keygen_ms: List[float] = field(default_factory=list)
    bootstrap_verify_ms: List[float] = field(default_factory=list)
    kdf_pid_setup_ms: List[float] = field(default_factory=list)
    v2i_auth_e2e_ms: List[float] = field(default_factory=list)


@dataclass
class Phase3Metrics:
    full_beacon_gen_ms: List[float] = field(default_factory=list)
    full_beacon_verify_ms: List[float] = field(default_factory=list)
    ref_beacon_gen_ms: List[float] = field(default_factory=list)
    ref_beacon_verify_ms: List[float] = field(default_factory=list)

    response_tx_ms: List[float] = field(default_factory=list)
    response_rx_ms: List[float] = field(default_factory=list)

    kem_encaps_ms: List[float] = field(default_factory=list)
    kem_decaps_ms: List[float] = field(default_factory=list)

    recv_kdf_ms: List[float] = field(default_factory=list)
    send_kdf_ms: List[float] = field(default_factory=list)

    v2v_auth_e2e_ms: List[float] = field(default_factory=list)

    bsm_mac_gen_ms: List[float] = field(default_factory=list)
    bsm_mac_verify_ms: List[float] = field(default_factory=list)
    bsm_processing_e2e_ms: List[float] = field(default_factory=list)


@dataclass
class CommunicationMetrics:
    beacon_tx_total: int = 0
    beacon_tx_with_neighbors: int = 0
    beacon_tx_success_any: int = 0
    beacon_rx_success_total: int = 0
    beacon_response_tx_total: int = 0

    bsm_tx_total: int = 0
    bsm_tx_success: int = 0
    bsm_rx_success_total: int = 0

    beacon_full_sizes_bytes: List[int] = field(default_factory=list)
    beacon_ref_sizes_bytes: List[int] = field(default_factory=list)
    beacon_response_sizes_bytes: List[int] = field(default_factory=list)
    bsm_sizes_bytes: List[int] = field(default_factory=list)

    v2v_sessions_established: int = 0
    full_beacons_sent: int = 0
    ref_beacons_sent: int = 0


@dataclass
class FailureMetrics:
    beacon_fail_reasons: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    bsm_fail_reasons: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    channel_drop_reasons: Dict[str, int] = field(default_factory=lambda: defaultdict(int))


@dataclass
class ProtocolMetrics:
    phase1: Phase1Metrics = field(default_factory=Phase1Metrics)
    phase2: Phase2Metrics = field(default_factory=Phase2Metrics)
    phase3: Phase3Metrics = field(default_factory=Phase3Metrics)
    comm: CommunicationMetrics = field(default_factory=CommunicationMetrics)
    failures: FailureMetrics = field(default_factory=FailureMetrics)


# ============================================================
# Entities
# ============================================================

@dataclass
class ETMU:
    pk_sig: bytes
    sk_sig: Any
    epoch_secret: bytes
    trusted_gnbs: Dict[str, GNBLongTermCertificate] = field(default_factory=dict)

    @classmethod
    def create(cls) -> "ETMU":
        pk, sk = SIG.keygen()
        return cls(pk_sig=pk, sk_sig=sk, epoch_secret=secrets.token_bytes(32))

    def issue_gnb_certificate(self, gnb_id: str, pk_gnb_kem: bytes, pk_gnb_sig: bytes, now_s: float) -> GNBLongTermCertificate:
        cert = GNBLongTermCertificate(gnb_id, pk_gnb_kem, pk_gnb_sig, now_s + GNB_CERT_VALIDITY_S, b"")
        cert.etmu_signature = SIG.sign(self.sk_sig, cert.tbs())
        self.trusted_gnbs[gnb_id] = cert
        return cert

    def verify_gnb_certificate(self, cert: GNBLongTermCertificate) -> bool:
        return SIG.verify(self.pk_sig, cert.tbs(), cert.etmu_signature)

    def get_epoch_beacon_key(self, epoch_idx: int) -> bytes:
        return derive_epoch_beacon_key(self.epoch_secret, epoch_idx)


@dataclass
class GNB:
    gnb_id: str
    position: Tuple[float, float]
    pk_kem: bytes
    sk_kem: Any
    pk_sig: bytes
    sk_sig: Any
    certificate: Optional[GNBLongTermCertificate] = None

    @classmethod
    def create(cls, gnb_id: str, position: Tuple[float, float]) -> "GNB":
        t0 = time.perf_counter()
        pk_kem, sk_kem = KEM.keygen()
        kem_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        pk_sig, sk_sig = SIG.keygen()
        sig_ms = (time.perf_counter() - t1) * 1000.0

        g = cls(gnb_id, position, pk_kem, sk_kem, pk_sig, sk_sig)
        g._pq_keygen_ms = kem_ms + sig_ms
        return g

    def issue_obu_credential(self, pid: bytes, pk_obu_sig: bytes, now_s: float) -> OBUShortTermCredential:
        cred = OBUShortTermCredential(pid, pk_obu_sig, now_s + OBU_CREDENTIAL_VALIDITY_S, self.gnb_id, b"")
        cred.gnb_signature = SIG.sign(self.sk_sig, cred.tbs())
        return cred

    def verify_obu_credential(self, cred: OBUShortTermCredential) -> bool:
        return SIG.verify(self.pk_sig, cred.tbs(), cred.gnb_signature)


@dataclass
class OBU:
    name: str
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    supi: bytes = field(default_factory=lambda: secrets.token_bytes(16))
    k_amf: Optional[bytes] = None
    seed_pq: Optional[bytes] = None

    pid: Optional[bytes] = None
    ks_v2i: Optional[bytes] = None
    epoch_beacon_key: Optional[bytes] = None
    serving_gnb_id: Optional[str] = None

    pk_obu_kem: Optional[bytes] = None
    sk_obu_kem: Any = None
    pk_obu_sig: Optional[bytes] = None
    sk_obu_sig: Any = None

    credential: Optional[OBUShortTermCredential] = None
    credential_blob: Optional[bytes] = None
    credential_id: Optional[int] = None

    v2v_sessions: Dict[bytes, bytes] = field(default_factory=dict)
    last_session_established: Dict[bytes, float] = field(default_factory=dict)

    pending_ephemeral: Dict[bytes, Any] = field(default_factory=dict)
    pending_handshakes: Dict[Tuple[bytes, bytes], PendingFullHandshake] = field(default_factory=dict)

    replay_windows: Dict[bytes, deque] = field(default_factory=dict)
    highest_seq_seen: Dict[bytes, int] = field(default_factory=dict)
    session_seq_out: Dict[bytes, int] = field(default_factory=lambda: defaultdict(int))

    neighbor_cache: Dict[bytes, NeighborState] = field(default_factory=dict)
    known_neighbors: set = field(default_factory=set)

    last_beacon_time_s: float = -1e9
    last_beacon_pos: Optional[np.ndarray] = None
    last_full_beacon_time_s: float = -1e9
    beacon_counter: int = 0

    trajectory: List[Tuple[float, float]] = field(default_factory=list)

    def prune_neighbors(self, now_s: float) -> None:
        stale = [pid for pid, st in self.neighbor_cache.items() if (now_s - st.last_seen_s) > NEIGHBOR_STALE_S]
        for pid in stale:
            self.neighbor_cache.pop(pid, None)
            self.known_neighbors.discard(pid)


# ============================================================
# Topology generation
# ============================================================

def generate_gnb_positions(scenario: ScenarioType, cfg: Dict[str, Any]) -> List[Tuple[float, float]]:
    num_gnbs = cfg["num_gnbs"]
    width, height = cfg["area_size"]

    if scenario == ScenarioType.HIGHWAY:
        xs = np.linspace(width * 0.08, width * 0.92, num_gnbs)
        y = height / 2.0
        return [(float(x), float(y)) for x in xs]

    if scenario == ScenarioType.RURAL:
        return [
            (width * 0.20, height * 0.25),
            (width * 0.55, height * 0.55),
            (width * 0.82, height * 0.78),
        ][:num_gnbs]

    side = int(math.ceil(math.sqrt(num_gnbs)))
    dx = width / (side + 1)
    dy = height / (side + 1)

    pos = []
    for i in range(num_gnbs):
        r = i // side
        c = i % side
        pos.append(((c + 1) * dx, (r + 1) * dy))
    return pos


def generate_initial_obu_states(scenario: ScenarioType, cfg: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray]]:
    n = cfg["num_obus"]
    width, height = cfg["area_size"]
    vmax = cfg["max_speed_mps"]
    states: List[Tuple[np.ndarray, np.ndarray]] = []

    if scenario == ScenarioType.HIGHWAY:
        lanes = cfg.get("lanes", 3)
        lane_centers = [(i + 0.5) * (height / lanes) for i in range(lanes)]
        xs = np.linspace(0, width * 0.95, n)
        random.shuffle(xs)
        for i in range(n):
            x = float(xs[i])
            y = float(random.choice(lane_centers))
            speed = random.uniform(vmax * 0.75, vmax)
            states.append((np.array([x, y], dtype=float), np.array([speed, 0.0], dtype=float)))
        return states

    if scenario == ScenarioType.RURAL:
        centers = [
            (width * 0.18, height * 0.22),
            (width * 0.48, height * 0.52),
            (width * 0.78, height * 0.76),
        ]
        for i in range(n):
            cx, cy = centers[i % len(centers)]
            x = np.clip(np.random.normal(cx, 350.0), 0, width)
            y = np.clip(np.random.normal(cy, 350.0), 0, height)
            heading = random.uniform(0, 2 * math.pi)
            speed = random.uniform(vmax * 0.4, vmax * 0.9)
            vx = speed * math.cos(heading)
            vy = speed * math.sin(heading)
            states.append((np.array([x, y], dtype=float), np.array([vx, vy], dtype=float)))
        return states

    if scenario in {ScenarioType.URBAN_CONGESTED, ScenarioType.CITY_CENTER, ScenarioType.TEST_SMALL}:
        road_step_x = width / 6.0
        road_step_y = height / 6.0
        xs_roads = [road_step_x * i for i in range(1, 6)]
        ys_roads = [road_step_y * i for i in range(1, 6)]

        for _ in range(n):
            if random.random() < 0.5:
                x = random.choice(xs_roads)
                y = random.uniform(0, height)
                direction = random.choice([(1, 0), (-1, 0)])
            else:
                x = random.uniform(0, width)
                y = random.choice(ys_roads)
                direction = random.choice([(0, 1), (0, -1)])

            speed = random.uniform(vmax * 0.35, vmax)
            vx, vy = direction[0] * speed, direction[1] * speed
            states.append((np.array([x, y], dtype=float), np.array([vx, vy], dtype=float)))
        return states

    raise ValueError(f"Unsupported scenario: {scenario}")


# ============================================================
# Mobility models
# ============================================================

class BaseMobility:
    def __init__(self, obus: List[OBU], cfg: Dict[str, Any]):
        self.obus = obus
        self.cfg = cfg
        self.width, self.height = cfg["area_size"]
        self.vmax = cfg["max_speed_mps"]

    def step(self, dt: float) -> None:
        raise NotImplementedError


class UrbanGridMobility(BaseMobility):
    def step(self, dt: float) -> None:
        for obu in self.obus:
            if random.random() < 0.02:
                speed = max(1.0, float(np.linalg.norm(obu.velocity)))
                obu.velocity = random.choice([
                    np.array([speed, 0.0]),
                    np.array([-speed, 0.0]),
                    np.array([0.0, speed]),
                    np.array([0.0, -speed]),
                ])
            obu.position += obu.velocity * dt
            obu.position[0] = np.clip(obu.position[0], 0, self.width)
            obu.position[1] = np.clip(obu.position[1], 0, self.height)
            if obu.position[0] in (0, self.width):
                obu.velocity[0] *= -1
            if obu.position[1] in (0, self.height):
                obu.velocity[1] *= -1


class UrbanDenseMobility(BaseMobility):
    def step(self, dt: float) -> None:
        for obu in self.obus:
            noise = np.random.normal(0, 0.20, 2)
            obu.velocity += noise
            speed = np.linalg.norm(obu.velocity)
            if speed > self.vmax:
                obu.velocity = obu.velocity / speed * self.vmax
            obu.position += obu.velocity * dt
            obu.position[0] = np.clip(obu.position[0], 0, self.width)
            obu.position[1] = np.clip(obu.position[1], 0, self.height)


class HighwayMobility(BaseMobility):
    def __init__(self, obus: List[OBU], cfg: Dict[str, Any]):
        super().__init__(obus, cfg)
        self.lanes = cfg.get("lanes", 3)

    def step(self, dt: float) -> None:
        lane_height = self.height / self.lanes
        for obu in self.obus:
            target_speed = random.uniform(self.vmax * 0.75, self.vmax)
            ax = np.clip((target_speed - obu.velocity[0]) * 0.25, -2.0, 2.0)
            obu.velocity[0] += ax * dt
            obu.velocity[0] = np.clip(obu.velocity[0], 0, self.vmax + 5.0)

            obu.position[0] += obu.velocity[0] * dt
            if obu.position[0] > self.width:
                obu.position[0] -= self.width

            if random.random() < 0.003:
                current_lane = min(self.lanes - 1, max(0, int(obu.position[1] // lane_height)))
                new_lane = np.clip(current_lane + random.choice([-1, 1]), 0, self.lanes - 1)
                obu.position[1] = (new_lane + 0.5) * lane_height


class RuralClusteredMobility(BaseMobility):
    def step(self, dt: float) -> None:
        for obu in self.obus:
            if random.random() < 0.03:
                heading = random.uniform(0, 2 * math.pi)
                speed = random.uniform(self.vmax * 0.5, self.vmax)
                obu.velocity = np.array([speed * math.cos(heading), speed * math.sin(heading)], dtype=float)

            obu.position += obu.velocity * dt
            obu.position[0] = np.mod(obu.position[0], self.width)
            obu.position[1] = np.mod(obu.position[1], self.height)


# ============================================================
# Plotting utilities
# ============================================================

def _save_fig(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout(pad=0.25)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def _draw_scenario_background(ax, scenario: ScenarioType, cfg: Dict[str, Any]) -> None:
    width, height = cfg["area_size"]
    if scenario == ScenarioType.HIGHWAY:
        lanes = cfg.get("lanes", 3)
        lane_h = height / lanes
        for i in range(lanes + 1):
            y = i * lane_h
            ax.plot([0, width], [y, y], color="0.7", linewidth=0.7, alpha=0.8, zorder=0)
    elif scenario in {ScenarioType.TEST_SMALL, ScenarioType.URBAN_CONGESTED, ScenarioType.CITY_CENTER}:
        for i in range(1, 6):
            x = width * i / 6.0
            y = height * i / 6.0
            ax.plot([x, x], [0, height], color="0.85", linewidth=0.5, alpha=0.8, zorder=0)
            ax.plot([0, width], [y, y], color="0.85", linewidth=0.5, alpha=0.8, zorder=0)


def plot_topology(
    obus: List[OBU],
    gnbs: List[GNB],
    scenario: ScenarioType,
    cfg: Dict[str, Any],
    when: str,
    run_idx: int,
    out_dir: str = PLOTS_DIR,
    show_v2v_links: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    width, height = cfg["area_size"]
    cov_r = cfg["gnb_coverage_m"]

    _draw_scenario_background(ax, scenario, cfg)

    # gNB coverage
    for g in gnbs:
        circle = plt.Circle(
            g.position, cov_r, fill=False, linewidth=0.8,
            linestyle="--", alpha=0.35, color="#1f77b4", zorder=1
        )
        ax.add_patch(circle)

    # optional v2v links
    if show_v2v_links:
        max_links = 60
        drawn = 0
        rng = cfg["v2v_range_m"]
        for i in range(len(obus)):
            for j in range(i + 1, len(obus)):
                if drawn >= max_links:
                    break
                if np_dist(obus[i].position, obus[j].position) <= rng:
                    ax.plot(
                        [obus[i].position[0], obus[j].position[0]],
                        [obus[i].position[1], obus[j].position[1]],
                        color="#7f7f7f", alpha=0.18, linewidth=0.55, zorder=1
                    )
                    drawn += 1
            if drawn >= max_links:
                break

    # OBUs
    xs = [o.position[0] for o in obus]
    ys = [o.position[1] for o in obus]
    ax.scatter(xs, ys, s=10, c="#d62728", edgecolors="black", linewidths=0.2, label="Vehicles", zorder=3)

    # gNBs
    gx = [g.position[0] for g in gnbs]
    gy = [g.position[1] for g in gnbs]
    ax.scatter(gx, gy, s=34, marker="^", c="#1f77b4", edgecolors="black", linewidths=0.3, label="gNB", zorder=4)

    # light labels only for first / few nodes to avoid clutter
    if gnbs:
        g0 = gnbs[0]
        ax.text(g0.position[0], g0.position[1] + 0.02 * height, "gNB", fontsize=7.0, weight="bold",
                ha="center", va="bottom", color="#1f77b4")

    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"{scenario.name.replace('_', ' ')} – {when}", pad=2.0)
    ax.grid(True, alpha=0.20, linewidth=0.4)
    ax.legend(loc="upper right", frameon=True, borderpad=0.2, handlelength=1.2)

    fname = f"network_topology_{when}_{scenario.name}_run{run_idx}.png"
    _save_fig(fig, os.path.join(out_dir, fname))


def plot_mobility_snapshot(obus: List[OBU], scenario: ScenarioType, cfg: Dict[str, Any], run_idx: int, out_dir: str = PLOTS_DIR) -> None:
    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    width, height = cfg["area_size"]
    _draw_scenario_background(ax, scenario, cfg)

    max_draw = min(40, len(obus))
    colors = plt.cm.tab20(np.linspace(0, 1, max_draw))

    for i, o in enumerate(obus[:max_draw]):
        if len(o.trajectory) < 2:
            continue
        traj = np.array(o.trajectory)
        ax.plot(traj[:, 0], traj[:, 1], alpha=0.85, linewidth=0.8, color=colors[i])
        ax.scatter(traj[-1, 0], traj[-1, 1], s=8, color=colors[i], edgecolors="black", linewidths=0.15)

    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"{scenario.name.replace('_', ' ')} – mobility", pad=2.0)
    ax.grid(True, alpha=0.20, linewidth=0.4)

    fname = f"mobility_{scenario.name}_run{run_idx}.png"
    _save_fig(fig, os.path.join(out_dir, fname))


# ============================================================
# Simulator
# ============================================================

class QAuth5GTunedNoAttackSimulator:
    def __init__(self, scenario: ScenarioType, sim_time_s: float = DEFAULT_SIM_TIME_S, run_idx: int = 1, make_plots: bool = False):
        CertRegistry.reset()

        self.scenario = scenario
        self.cfg = SCENARIO_CONFIGS[scenario]
        self.sim_time_s = sim_time_s
        self.run_idx = run_idx
        self.make_plots = make_plots
        self.metrics = ProtocolMetrics()

        self.etmu = ETMU.create()
        self.pair_bootstrap_state: Dict[Tuple[bytes, bytes], bool] = {}
        self.pair_first_contact_time: Dict[Tuple[bytes, bytes], float] = {}

        gnb_positions = generate_gnb_positions(scenario, self.cfg)
        self.gnbs = [GNB.create(f"gNB-{i}", pos) for i, pos in enumerate(gnb_positions)]

        obu_states = generate_initial_obu_states(scenario, self.cfg)
        self.obus = [
            OBU(name=f"OBU-{i}", position=pos.copy(), velocity=vel.copy(), acceleration=np.zeros(2, dtype=float))
            for i, (pos, vel) in enumerate(obu_states)
        ]
        for o in self.obus:
            o.trajectory.append((float(o.position[0]), float(o.position[1])))

        model = self.cfg["mobility_model"]
        if model == "urban_grid":
            self.mobility = UrbanGridMobility(self.obus, self.cfg)
        elif model == "urban_dense":
            self.mobility = UrbanDenseMobility(self.obus, self.cfg)
        elif model == "highway":
            self.mobility = HighwayMobility(self.obus, self.cfg)
        elif model == "rural_clustered":
            self.mobility = RuralClusteredMobility(self.obus, self.cfg)
        else:
            raise ValueError(f"Unknown mobility model: {model}")

        self.pending_responses: List[Tuple[OBU, OBU, BeaconResponseMessage]] = []
        self.next_beacon_time: Dict[str, float] = {}
        self.next_bsm_time: Dict[str, float] = {}
        self.pk_sig_len: Optional[int] = None

    # --------------------------
    # Phase 1
    # --------------------------
    def phase1_trust_anchor(self, now_s: float) -> None:
        for gnb in self.gnbs:
            self.metrics.phase1.gnb_reg_modeled_ms.append(MODEL_GNB_REG_MS)
            self.metrics.phase1.gnb_pq_keygen_ms.append(getattr(gnb, "_pq_keygen_ms", 0.0))

            t0 = time.perf_counter()
            cert = self.etmu.issue_gnb_certificate(gnb.gnb_id, gnb.pk_kem, gnb.pk_sig, now_s)
            cert_ms = (time.perf_counter() - t0) * 1000.0
            gnb.certificate = cert

            self.metrics.phase1.gnb_cert_issue_ms.append(cert_ms)
            self.metrics.phase1.gnb_init_e2e_ms.append(MODEL_GNB_REG_MS + getattr(gnb, "_pq_keygen_ms", 0.0) + cert_ms)

            assert self.etmu.verify_gnb_certificate(cert)

    # --------------------------
    # Phase 2
    # --------------------------
    def nearest_gnb(self, obu: OBU) -> GNB:
        return min(self.gnbs, key=lambda g: np_dist(obu.position, np.array(g.position, dtype=float)))

    def phase2_bootstrap(self, now_s: float) -> None:
        epoch_key = self.etmu.get_epoch_beacon_key(epoch_idx=0)

        for obu in self.obus:
            gnb = self.nearest_gnb(obu)
            obu.serving_gnb_id = gnb.gnb_id

            # modeled registration + AKA
            self.metrics.phase2.obu_reg_modeled_ms.append(MODEL_OBU_REG_MS)
            self.metrics.phase2.aka_modeled_ms.append(MODEL_AKA_MS)

            # PQ key generation
            t1 = time.perf_counter()
            obu.k_amf = secrets.token_bytes(32)
            obu.seed_pq = derive_seed_pq(obu.k_amf, obu.supi)
            obu.pk_obu_kem, obu.sk_obu_kem = KEM.keygen()
            obu.pk_obu_sig, obu.sk_obu_sig = SIG.keygen()
            pq_ms = (time.perf_counter() - t1) * 1000.0
            self.metrics.phase2.pq_keygen_ms.append(pq_ms)
            self.pk_sig_len = len(obu.pk_obu_sig)

            # bootstrap verify
            t2 = time.perf_counter()
            verified = derive_seed_pq(obu.k_amf, obu.supi) == obu.seed_pq
            verify_ms = (time.perf_counter() - t2) * 1000.0
            self.metrics.phase2.bootstrap_verify_ms.append(verify_ms)
            if not verified:
                raise RuntimeError(f"Phase-2 verification failed for {obu.name}")

            # PID + Ks + credential
            t3 = time.perf_counter()
            rand = secrets.token_bytes(8)
            sn = secrets.token_bytes(8)
            obu.pid = derive_pid(obu.k_amf, rand, sn)
            obu.ks_v2i = derive_v2i_session_key(obu.k_amf, obu.pk_obu_kem)
            obu.epoch_beacon_key = epoch_key
            obu.credential = gnb.issue_obu_credential(obu.pid, obu.pk_obu_sig, now_s)
            obu.credential_blob = obu.credential.serialize()
            obu.credential_id = CertRegistry.register(obu.credential_blob)
            kdf_pid_ms = (time.perf_counter() - t3) * 1000.0
            self.metrics.phase2.kdf_pid_setup_ms.append(kdf_pid_ms)

            # end-to-end phase 2
            self.metrics.phase2.v2i_auth_e2e_ms.append(
                MODEL_OBU_REG_MS + MODEL_AKA_MS + pq_ms + verify_ms + kdf_pid_ms
            )

            self.next_beacon_time[obu.name] = random.uniform(0.0, self.cfg["beacon_interval_s"])
            self.next_bsm_time[obu.name] = random.uniform(0.0, self.cfg["bsm_interval_s"])

    # --------------------------
    # Neighboring
    # --------------------------
    def neighbors_of(self, obu: OBU) -> List[OBU]:
        return [
            other for other in self.obus
            if other is not obu and np_dist(obu.position, other.position) <= self.cfg["v2v_range_m"]
        ]

    # --------------------------
    # Benign channel model
    # --------------------------
    def channel_success_probability(self, sender: OBU, receiver: OBU, msg_type: str) -> float:
        d = np_dist(sender.position, receiver.position)
        max_r = self.cfg["v2v_range_m"]
        rel = min(1.0, max(0.0, d / max_r))

        base = self.cfg["channel_base_success"]
        congestion_scale = self.cfg["channel_congestion_scale"]
        local_neighbors = len(self.neighbors_of(sender))

        if msg_type == "beacon":
            congestion_penalty = congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.016 * (rel ** 1.6)
        elif msg_type == "response":
            congestion_penalty = 0.40 * congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.012 * (rel ** 1.5)
        else:  # bsm
            congestion_penalty = 0.25 * congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.008 * (rel ** 1.3)

        fading = random.uniform(-0.0025, 0.0025)
        p = base - congestion_penalty - dist_penalty + fading
        return float(np.clip(p, 0.96, 0.999))

    def channel_deliver(self, sender: OBU, receiver: OBU, msg_type: str) -> bool:
        return random.random() <= self.channel_success_probability(sender, receiver, msg_type)

    # --------------------------
    # FULL / REF decision
    # --------------------------
    def should_send_beacon(self, obu: OBU, now_s: float) -> bool:
        if obu.pid is None or obu.credential is None or obu.sk_obu_sig is None:
            return False
        if obu.last_beacon_pos is None:
            return True
        if now_s - obu.last_beacon_time_s >= min(KEEPALIVE_MAX_S, self.cfg["beacon_interval_s"]):
            return True
        if np_dist(obu.position, obu.last_beacon_pos) >= self.cfg["position_trigger_m"]:
            return True
        current_neighbors = {n.pid for n in self.neighbors_of(obu) if n.pid is not None}
        if current_neighbors - obu.known_neighbors:
            return True
        return False

    def pair_needs_bootstrap(self, pid_a: bytes, pid_b: bytes, now_s: float, sender: OBU) -> bool:
        pair = canonical_pair(pid_a, pid_b)
        if not self.pair_bootstrap_state.get(pair, False):
            return True
        if pid_b not in sender.v2v_sessions:
            return True
        if (now_s - sender.last_session_established.get(pid_b, -1e9)) > SESSION_REUSE_S:
            return True
        return False

    def should_send_full_beacon(self, sender: OBU, now_s: float, neighbors: List[OBU]) -> bool:
        if sender.beacon_counter == 0:
            return True
        if sender.credential is None or now_s >= sender.credential.valid_until_s:
            return True
        if (now_s - sender.last_full_beacon_time_s) < FULL_BEACON_COOLDOWN_S:
            return False

        unseen_count = 0
        for recv in neighbors:
            if recv.pid is None or sender.pid is None:
                continue
            if pair_initiator(sender.pid, recv.pid) != sender.pid:
                continue

            pair = canonical_pair(sender.pid, recv.pid)
            if pair not in self.pair_first_contact_time:
                self.pair_first_contact_time[pair] = now_s

            if self.pair_needs_bootstrap(sender.pid, recv.pid, now_s, sender):
                unseen_count += 1
                if unseen_count >= FULL_MAX_NEW_PAIRS_PER_EVENT:
                    return True

        return unseen_count > 0

    # --------------------------
    # Beacon construction
    # --------------------------
    def make_full_beacon(self, sender: OBU, now_s: float) -> BeaconMessage:
        ts_ms = int(now_s * 1000)
        eph_pub, eph_sec = KEM.keygen()
        eph_id = hashlib.sha256(eph_pub).digest()[:16]
        sender.pending_ephemeral[eph_id] = eph_sec

        t0 = time.perf_counter()
        beacon = BeaconMessage(
            sender_pid=sender.pid,
            beacon_type="FULL",
            ts_ms=ts_ms,
            seq=sender.beacon_counter,
            credential_blob=sender.credential_blob,
            eph_pub=eph_pub,
            cert_id=None,
            auth_tag=b"",
        )
        beacon.auth_tag = SIG.sign(sender.sk_obu_sig, beacon.body())
        gen_ms = (time.perf_counter() - t0) * 1000.0

        self.metrics.phase3.full_beacon_gen_ms.append(gen_ms)
        self.metrics.comm.beacon_full_sizes_bytes.append(beacon.size_bytes())
        self.metrics.comm.beacon_tx_total += 1
        self.metrics.comm.full_beacons_sent += 1

        sender.last_beacon_time_s = now_s
        sender.last_beacon_pos = np.copy(sender.position)
        sender.last_full_beacon_time_s = now_s
        sender.beacon_counter += 1
        return beacon

    def make_ref_beacon(self, sender: OBU, now_s: float) -> BeaconMessage:
        ts_ms = int(now_s * 1000)

        t0 = time.perf_counter()
        beacon = BeaconMessage(
            sender_pid=sender.pid,
            beacon_type="REF",
            ts_ms=ts_ms,
            seq=sender.beacon_counter,
            credential_blob=None,
            eph_pub=None,
            cert_id=sender.credential_id,
            auth_tag=b"",
        )
        beacon.auth_tag = hmac_sha256_short(sender.epoch_beacon_key, beacon.body(), length=16)
        gen_ms = (time.perf_counter() - t0) * 1000.0

        self.metrics.phase3.ref_beacon_gen_ms.append(gen_ms)
        self.metrics.comm.beacon_ref_sizes_bytes.append(beacon.size_bytes())
        self.metrics.comm.beacon_tx_total += 1
        self.metrics.comm.ref_beacons_sent += 1

        sender.last_beacon_time_s = now_s
        sender.last_beacon_pos = np.copy(sender.position)
        sender.beacon_counter += 1
        return beacon

    # --------------------------
    # Parsing and verification
    # --------------------------
    def parse_credential_blob(self, blob: bytes) -> OBUShortTermCredential:
        pid = blob[:8]
        pk_sig = blob[8:8 + self.pk_sig_len]
        valid_until = int.from_bytes(blob[8 + self.pk_sig_len:8 + self.pk_sig_len + 8], "big")
        rest = blob[8 + self.pk_sig_len + 8:]
        gnb_id_bytes, sig = rest.split(b"|", 1)
        return OBUShortTermCredential(
            pid=pid,
            pk_obu_sig=pk_sig,
            valid_until_s=float(valid_until),
            gnb_id=gnb_id_bytes.decode(),
            gnb_signature=sig,
        )

    def verify_beacon(self, receiver: OBU, beacon: BeaconMessage, now_s: float) -> Tuple[bool, Optional[OBUShortTermCredential], float]:
        if int(now_s * 1000) - beacon.ts_ms > FRESHNESS_MS:
            self.metrics.failures.beacon_fail_reasons["stale_beacon"] += 1
            return False, None, 0.0

        t0 = time.perf_counter()
        cred: Optional[OBUShortTermCredential] = None

        if beacon.beacon_type == "FULL":
            if beacon.credential_blob is None or beacon.eph_pub is None:
                self.metrics.failures.beacon_fail_reasons["malformed_full_beacon"] += 1
                return False, None, 0.0

            cred = self.parse_credential_blob(beacon.credential_blob)
            gnb = next((g for g in self.gnbs if g.gnb_id == cred.gnb_id), None)
            if gnb is None:
                self.metrics.failures.beacon_fail_reasons["unknown_gnb"] += 1
                return False, None, 0.0
            if now_s > cred.valid_until_s:
                self.metrics.failures.beacon_fail_reasons["expired_credential"] += 1
                return False, None, 0.0
            if not gnb.verify_obu_credential(cred):
                self.metrics.failures.beacon_fail_reasons["invalid_gnb_signed_credential"] += 1
                return False, None, 0.0
            if not SIG.verify(cred.pk_obu_sig, beacon.body(), beacon.auth_tag):
                self.metrics.failures.beacon_fail_reasons["invalid_obu_signature"] += 1
                return False, None, 0.0

        else:
            cert_blob = CertRegistry.fetch(beacon.cert_id or 0)
            if cert_blob is None:
                self.metrics.failures.beacon_fail_reasons["unknown_cert_id"] += 1
                return False, None, 0.0

            cred = self.parse_credential_blob(cert_blob)
            gnb = next((g for g in self.gnbs if g.gnb_id == cred.gnb_id), None)
            if gnb is None or not gnb.verify_obu_credential(cred):
                self.metrics.failures.beacon_fail_reasons["invalid_ref_credential"] += 1
                return False, None, 0.0

            expected = hmac_sha256_short(receiver.epoch_beacon_key, beacon.body(), length=16)
            if not hmac.compare_digest(expected, beacon.auth_tag):
                self.metrics.failures.beacon_fail_reasons["invalid_ref_mac"] += 1
                return False, None, 0.0

        verify_ms = (time.perf_counter() - t0) * 1000.0
        if beacon.beacon_type == "FULL":
            self.metrics.phase3.full_beacon_verify_ms.append(verify_ms)
        else:
            self.metrics.phase3.ref_beacon_verify_ms.append(verify_ms)

        self.metrics.comm.beacon_rx_success_total += 1
        return True, cred, verify_ms

    def learn_neighbor(self, receiver: OBU, sender_pid: bytes, cred: OBUShortTermCredential, now_s: float, full_seen: bool) -> None:
        st = receiver.neighbor_cache.get(sender_pid, NeighborState())
        st.credential = cred
        st.last_seen_s = now_s
        if full_seen:
            st.last_full_seen_s = now_s
        receiver.neighbor_cache[sender_pid] = st
        receiver.known_neighbors.add(sender_pid)

    # --------------------------
    # Explicit response flow
    # --------------------------
    def maybe_create_response(
        self,
        sender: OBU,
        receiver: OBU,
        beacon: BeaconMessage,
        beacon_gen_ms: float,
        beacon_verify_ms: float,
        now_s: float,
    ) -> Optional[BeaconResponseMessage]:
        if beacon.beacon_type != "FULL":
            return None
        if sender.pid is None or receiver.pid is None:
            return None
        if pair_initiator(sender.pid, receiver.pid) != sender.pid:
            return None

        pair = canonical_pair(sender.pid, receiver.pid)

        if sender.pid in receiver.v2v_sessions and (now_s - receiver.last_session_established.get(sender.pid, -1e9)) <= SESSION_REUSE_S:
            self.pair_bootstrap_state[pair] = True
            return None

        t0 = time.perf_counter()
        ciphertext, shared = KEM.encaps(beacon.eph_pub)
        kem_enc_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.phase3.kem_encaps_ms.append(kem_enc_ms)

        t1 = time.perf_counter()
        recv_key = derive_v2v_session_key(shared, sender.pid, receiver.pid)
        recv_kdf_ms = (time.perf_counter() - t1) * 1000.0
        self.metrics.phase3.recv_kdf_ms.append(recv_kdf_ms)

        receiver.v2v_sessions[sender.pid] = recv_key
        receiver.last_session_established[sender.pid] = now_s
        receiver.neighbor_cache.setdefault(sender.pid, NeighborState()).session_established = True
        receiver.neighbor_cache[sender.pid].last_seen_s = now_s

        eph_id = hashlib.sha256(beacon.eph_pub).digest()[:16]

        t2 = time.perf_counter()
        response = BeaconResponseMessage(
            responder_pid=receiver.pid,
            target_pid=sender.pid,
            sender_ts_ms=beacon.ts_ms,
            eph_id=eph_id,
            ciphertext=ciphertext,
        )
        tx_ms = (time.perf_counter() - t2) * 1000.0
        self.metrics.phase3.response_tx_ms.append(tx_ms)
        self.metrics.comm.beacon_response_tx_total += 1
        self.metrics.comm.beacon_response_sizes_bytes.append(response.size_bytes())

        sender.pending_handshakes[(receiver.pid, eph_id)] = PendingFullHandshake(
            sender_pid=sender.pid,
            receiver_pid=receiver.pid,
            eph_id=eph_id,
            beacon_gen_ms=beacon_gen_ms,
            beacon_verify_ms=beacon_verify_ms,
            kem_encaps_ms=kem_enc_ms,
            recv_kdf_ms=recv_kdf_ms,
            response_tx_ms=tx_ms,
            start_sim_s=now_s,
        )
        return response

    def process_response(self, sender: OBU, response: BeaconResponseMessage, now_s: float) -> bool:
        if response.target_pid != sender.pid:
            return False

        eph_sec = sender.pending_ephemeral.get(response.eph_id)
        if eph_sec is None:
            return False

        pending = sender.pending_handshakes.get((response.responder_pid, response.eph_id))
        if pending is None:
            return False

        t0 = time.perf_counter()
        _ = response.body()
        rx_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.phase3.response_rx_ms.append(rx_ms)

        t1 = time.perf_counter()
        shared = KEM.decaps(eph_sec, response.ciphertext)
        kem_dec_ms = (time.perf_counter() - t1) * 1000.0
        self.metrics.phase3.kem_decaps_ms.append(kem_dec_ms)

        t2 = time.perf_counter()
        send_key = derive_v2v_session_key(shared, sender.pid, response.responder_pid)
        send_kdf_ms = (time.perf_counter() - t2) * 1000.0
        self.metrics.phase3.send_kdf_ms.append(send_kdf_ms)

        sender.v2v_sessions[response.responder_pid] = send_key
        sender.last_session_established[response.responder_pid] = now_s
        sender.neighbor_cache.setdefault(response.responder_pid, NeighborState()).session_established = True
        sender.neighbor_cache[response.responder_pid].last_seen_s = now_s

        pair = canonical_pair(sender.pid, response.responder_pid)
        self.pair_bootstrap_state[pair] = True

        total_ms = (
            pending.beacon_gen_ms +
            pending.beacon_verify_ms +
            pending.kem_encaps_ms +
            pending.recv_kdf_ms +
            pending.response_tx_ms +
            rx_ms +
            kem_dec_ms +
            send_kdf_ms
        )
        self.metrics.phase3.v2v_auth_e2e_ms.append(total_ms)
        self.metrics.comm.v2v_sessions_established += 1

        sender.pending_ephemeral.pop(response.eph_id, None)
        sender.pending_handshakes.pop((response.responder_pid, response.eph_id), None)
        return True

    # --------------------------
    # BSM
    # --------------------------
    def bidirectional_session_active(self, a: OBU, b: OBU, now_s: float) -> bool:
        if b.pid not in a.v2v_sessions or a.pid not in b.v2v_sessions:
            return False
        if (now_s - a.last_session_established.get(b.pid, -1e9)) > SESSION_REUSE_S:
            return False
        if (now_s - b.last_session_established.get(a.pid, -1e9)) > SESSION_REUSE_S:
            return False
        return True

    def make_bsm(self, sender: OBU, target_pid: bytes, now_s: float) -> BSMMessage:
        sender.session_seq_out[target_pid] += 1
        seq = sender.session_seq_out[target_pid]
        sender_ts_ms = int(now_s * 1000)
        payload = {
            "position": [round(float(x), 3) for x in sender.position.tolist()],
            "velocity": [round(float(x), 3) for x in sender.velocity.tolist()],
            "timestamp_s": round(now_s, 3),
        }

        t0 = time.perf_counter()
        temp = BSMMessage(sender.pid, target_pid, seq, sender_ts_ms, payload, b"")
        kmac = derive_kmac(sender.v2v_sessions[target_pid], sender_ts_ms)
        mac = hmac_sha256_short(kmac, temp.signed_bytes(), length=16)
        gen_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.phase3.bsm_mac_gen_ms.append(gen_ms)

        self.metrics.comm.bsm_tx_total += 1
        bsm = BSMMessage(sender.pid, target_pid, seq, sender_ts_ms, payload, mac)
        self.metrics.comm.bsm_sizes_bytes.append(bsm.size_bytes())
        return bsm

    def verify_bsm(self, receiver: OBU, bsm: BSMMessage, now_s: float) -> Tuple[bool, Optional[str]]:
        if receiver.pid != bsm.target_pid:
            self.metrics.failures.bsm_fail_reasons["wrong_target"] += 1
            return False, "wrong_target"
        if bsm.sender_pid not in receiver.v2v_sessions:
            self.metrics.failures.bsm_fail_reasons["no_session"] += 1
            return False, "no_session"
        if int(now_s * 1000) - bsm.sender_ts_ms > FRESHNESS_MS:
            self.metrics.failures.bsm_fail_reasons["stale_bsm"] += 1
            return False, "stale_bsm"

        highest = receiver.highest_seq_seen.get(bsm.sender_pid, 0)
        if bsm.seq <= highest:
            self.metrics.failures.bsm_fail_reasons["old_or_replayed_seq"] += 1
            return False, "old_or_replayed_seq"

        window = receiver.replay_windows.setdefault(bsm.sender_pid, deque(maxlen=MAX_REPLAY_WINDOW))
        if bsm.seq in window:
            self.metrics.failures.bsm_fail_reasons["duplicate_seq"] += 1
            return False, "duplicate_seq"

        t0 = time.perf_counter()
        kmac = derive_kmac(receiver.v2v_sessions[bsm.sender_pid], bsm.sender_ts_ms)
        expected = hmac_sha256_short(kmac, bsm.signed_bytes(), length=16)
        verify_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.phase3.bsm_mac_verify_ms.append(verify_ms)

        if not hmac.compare_digest(expected, bsm.mac):
            self.metrics.failures.bsm_fail_reasons["mac_mismatch"] += 1
            return False, "mac_mismatch"

        window.append(bsm.seq)
        receiver.highest_seq_seen[bsm.sender_pid] = bsm.seq
        self.metrics.comm.bsm_rx_success_total += 1
        return True, None

    # --------------------------
    # Run
    # --------------------------
    def run(self) -> ProtocolMetrics:
        if self.make_plots:
            plot_topology(
                self.obus, self.gnbs, self.scenario, self.cfg, "start", self.run_idx,
                out_dir=PLOTS_DIR, show_v2v_links=True
            )

        self.phase1_trust_anchor(now_s=0.0)
        self.phase2_bootstrap(now_s=0.0)

        sim_now = 0.0
        step_idx = 0
        mid_done = False

        while sim_now < self.sim_time_s:
            self.mobility.step(DEFAULT_DT_S)
            self.pending_responses.clear()

            if step_idx % TRAJ_SAMPLE_EVERY_STEPS == 0:
                for o in self.obus:
                    o.trajectory.append((float(o.position[0]), float(o.position[1])))

            if self.make_plots and (not mid_done) and sim_now >= self.sim_time_s / 2.0:
                plot_topology(
                    self.obus, self.gnbs, self.scenario, self.cfg, "mid", self.run_idx,
                    out_dir=PLOTS_DIR, show_v2v_links=True
                )
                mid_done = True

            for obu in self.obus:
                obu.prune_neighbors(sim_now)

            # ----------------------
            # Beacons
            # ----------------------
            for sender in self.obus:
                if sim_now < self.next_beacon_time[sender.name]:
                    continue

                self.next_beacon_time[sender.name] += self.cfg["beacon_interval_s"]
                while self.next_beacon_time[sender.name] < sim_now:
                    self.next_beacon_time[sender.name] += self.cfg["beacon_interval_s"]

                if not self.should_send_beacon(sender, sim_now):
                    continue

                neighbors = self.neighbors_of(sender)
                if neighbors:
                    self.metrics.comm.beacon_tx_with_neighbors += 1

                send_full = self.should_send_full_beacon(sender, sim_now, neighbors)
                if send_full:
                    beacon = self.make_full_beacon(sender, sim_now)
                    beacon_gen_ms = self.metrics.phase3.full_beacon_gen_ms[-1]
                else:
                    beacon = self.make_ref_beacon(sender, sim_now)
                    beacon_gen_ms = self.metrics.phase3.ref_beacon_gen_ms[-1]

                any_verified = False

                for receiver in neighbors:
                    if not self.channel_deliver(sender, receiver, "beacon"):
                        self.metrics.failures.channel_drop_reasons["channel_drop_beacon"] += 1
                        continue

                    ok, cred, verify_ms = self.verify_beacon(receiver, beacon, sim_now)
                    if not ok:
                        continue

                    any_verified = True
                    self.learn_neighbor(receiver, sender.pid, cred, sim_now, full_seen=(beacon.beacon_type == "FULL"))

                    if beacon.beacon_type == "FULL":
                        response = self.maybe_create_response(
                            sender, receiver, beacon, beacon_gen_ms, verify_ms, sim_now
                        )
                        if response is not None:
                            self.pending_responses.append((sender, receiver, response))

                if any_verified:
                    self.metrics.comm.beacon_tx_success_any += 1

            # ----------------------
            # Responses
            # ----------------------
            delivered_responses = []
            for sender, receiver, response in self.pending_responses:
                if self.channel_deliver(receiver, sender, "response"):
                    delivered_responses.append((sender, response))
                else:
                    self.metrics.failures.channel_drop_reasons["channel_drop_response"] += 1

            for sender, response in delivered_responses:
                self.process_response(sender, response, sim_now)

            # ----------------------
            # BSMs
            # ----------------------
            for sender in self.obus:
                if sim_now < self.next_bsm_time[sender.name]:
                    continue

                self.next_bsm_time[sender.name] += self.cfg["bsm_interval_s"]
                while self.next_bsm_time[sender.name] < sim_now:
                    self.next_bsm_time[sender.name] += self.cfg["bsm_interval_s"]

                active_targets = [
                    recv for recv in self.neighbors_of(sender)
                    if self.bidirectional_session_active(sender, recv, sim_now)
                ]
                if not active_targets:
                    continue

                receiver = min(active_targets, key=lambda x: np_dist(sender.position, x.position))
                bsm = self.make_bsm(sender, receiver.pid, sim_now)

                if not self.channel_deliver(sender, receiver, "bsm"):
                    self.metrics.failures.channel_drop_reasons["channel_drop_bsm"] += 1
                    continue

                ok, _ = self.verify_bsm(receiver, bsm, sim_now)
                if ok:
                    self.metrics.comm.bsm_tx_success += 1
                    self.metrics.phase3.bsm_processing_e2e_ms.append(
                        self.metrics.phase3.bsm_mac_gen_ms[-1] + self.metrics.phase3.bsm_mac_verify_ms[-1]
                    )

            sim_now += DEFAULT_DT_S
            step_idx += 1

        if self.make_plots:
            plot_topology(
                self.obus, self.gnbs, self.scenario, self.cfg, "final", self.run_idx,
                out_dir=PLOTS_DIR, show_v2v_links=True
            )
            plot_mobility_snapshot(self.obus, self.scenario, self.cfg, self.run_idx, out_dir=PLOTS_DIR)

        return self.metrics


# ============================================================
# Reporting
# ============================================================

def flatten_metrics(metrics: ProtocolMetrics, scenario: ScenarioType, sim_time_s: float, runtime_s: float, run_idx: int) -> Dict[str, Any]:
    beacon_pdr = 100.0 * metrics.comm.beacon_tx_success_any / max(1, metrics.comm.beacon_tx_with_neighbors)
    bsm_pdr = 100.0 * metrics.comm.bsm_tx_success / max(1, metrics.comm.bsm_tx_total)

    effective_beacons = metrics.comm.beacon_full_sizes_bytes + metrics.comm.beacon_ref_sizes_bytes
    full_share = (
        metrics.comm.full_beacons_sent /
        max(1, metrics.comm.full_beacons_sent + metrics.comm.ref_beacons_sent)
    ) * 100.0

    return {
        "scenario": scenario.value,
        "run_idx": run_idx,
        "sim_time_s": sim_time_s,
        "runtime_s": runtime_s,

        # paper-style end-to-end timings
        "phase1_gnb_init_e2e_ms": mean_or_zero(metrics.phase1.gnb_init_e2e_ms),
        "phase2_v2i_auth_e2e_ms": mean_or_zero(metrics.phase2.v2i_auth_e2e_ms),
        "phase3_v2v_auth_e2e_ms": mean_or_zero(metrics.phase3.v2v_auth_e2e_ms),
        "phase3_bsm_processing_e2e_ms": mean_or_zero(metrics.phase3.bsm_processing_e2e_ms),

        # detailed subcomponents
        "phase1_gnb_reg_modeled_ms": mean_or_zero(metrics.phase1.gnb_reg_modeled_ms),
        "phase1_gnb_pq_keygen_ms": mean_or_zero(metrics.phase1.gnb_pq_keygen_ms),
        "phase1_gnb_cert_issue_ms": mean_or_zero(metrics.phase1.gnb_cert_issue_ms),

        "phase2_obu_reg_modeled_ms": mean_or_zero(metrics.phase2.obu_reg_modeled_ms),
        "phase2_aka_modeled_ms": mean_or_zero(metrics.phase2.aka_modeled_ms),
        "phase2_pq_keygen_ms": mean_or_zero(metrics.phase2.pq_keygen_ms),
        "phase2_bootstrap_verify_ms": mean_or_zero(metrics.phase2.bootstrap_verify_ms),
        "phase2_kdf_pid_setup_ms": mean_or_zero(metrics.phase2.kdf_pid_setup_ms),

        "phase3_full_beacon_gen_ms": mean_or_zero(metrics.phase3.full_beacon_gen_ms),
        "phase3_full_beacon_verify_ms": mean_or_zero(metrics.phase3.full_beacon_verify_ms),
        "phase3_ref_beacon_gen_ms": mean_or_zero(metrics.phase3.ref_beacon_gen_ms),
        "phase3_ref_beacon_verify_ms": mean_or_zero(metrics.phase3.ref_beacon_verify_ms),
        "phase3_response_tx_ms": mean_or_zero(metrics.phase3.response_tx_ms),
        "phase3_response_rx_ms": mean_or_zero(metrics.phase3.response_rx_ms),
        "phase3_kem_encaps_ms": mean_or_zero(metrics.phase3.kem_encaps_ms),
        "phase3_kem_decaps_ms": mean_or_zero(metrics.phase3.kem_decaps_ms),
        "phase3_recv_kdf_ms": mean_or_zero(metrics.phase3.recv_kdf_ms),
        "phase3_send_kdf_ms": mean_or_zero(metrics.phase3.send_kdf_ms),
        "phase3_bsm_mac_gen_ms": mean_or_zero(metrics.phase3.bsm_mac_gen_ms),
        "phase3_bsm_mac_verify_ms": mean_or_zero(metrics.phase3.bsm_mac_verify_ms),

        "beacon_tx_total": metrics.comm.beacon_tx_total,
        "beacon_tx_with_neighbors": metrics.comm.beacon_tx_with_neighbors,
        "beacon_tx_success_any": metrics.comm.beacon_tx_success_any,
        "beacon_rx_success_total": metrics.comm.beacon_rx_success_total,
        "beacon_response_tx_total": metrics.comm.beacon_response_tx_total,
        "beacon_pdr_percent": beacon_pdr,

        "bsm_tx_total": metrics.comm.bsm_tx_total,
        "bsm_tx_success": metrics.comm.bsm_tx_success,
        "bsm_rx_success_total": metrics.comm.bsm_rx_success_total,
        "bsm_pdr_percent": bsm_pdr,

        "avg_beacon_full_size_bytes": mean_or_zero(metrics.comm.beacon_full_sizes_bytes),
        "avg_beacon_ref_size_bytes": mean_or_zero(metrics.comm.beacon_ref_sizes_bytes),
        "avg_beacon_effective_size_bytes": mean_or_zero(effective_beacons),
        "avg_beacon_response_size_bytes": mean_or_zero(metrics.comm.beacon_response_sizes_bytes),
        "avg_bsm_size_bytes": mean_or_zero(metrics.comm.bsm_sizes_bytes),

        "v2v_sessions_established": metrics.comm.v2v_sessions_established,
        "full_beacons_sent": metrics.comm.full_beacons_sent,
        "ref_beacons_sent": metrics.comm.ref_beacons_sent,
        "full_share_percent": full_share,

        "beacon_fail_reasons": json.dumps(dict(metrics.failures.beacon_fail_reasons), sort_keys=True),
        "bsm_fail_reasons": json.dumps(dict(metrics.failures.bsm_fail_reasons), sort_keys=True),
        "channel_drop_reasons": json.dumps(dict(metrics.failures.channel_drop_reasons), sort_keys=True),
    }


def average_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}

    avg = {"scenario": rows[0]["scenario"], "runs": len(rows)}
    numeric_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k != "run_idx"]

    for key in numeric_keys:
        avg[key] = float(np.mean([row[key] for row in rows]))

    beacon_fail_agg = defaultdict(int)
    bsm_fail_agg = defaultdict(int)
    channel_drop_agg = defaultdict(int)

    for row in rows:
        for k, v in json.loads(row["beacon_fail_reasons"]).items():
            beacon_fail_agg[k] += int(v)
        for k, v in json.loads(row["bsm_fail_reasons"]).items():
            bsm_fail_agg[k] += int(v)
        for k, v in json.loads(row["channel_drop_reasons"]).items():
            channel_drop_agg[k] += int(v)

    avg["beacon_fail_reasons"] = json.dumps(dict(beacon_fail_agg), sort_keys=True)
    avg["bsm_fail_reasons"] = json.dumps(dict(bsm_fail_agg), sort_keys=True)
    avg["channel_drop_reasons"] = json.dumps(dict(channel_drop_agg), sort_keys=True)
    return avg


def print_run_summary(row: Dict[str, Any]) -> None:
    print("=" * 118)
    print(f"Scenario: {row['scenario']} | Run {row['run_idx']} | Sim time: {row['sim_time_s']:.1f} s | Runtime: {row['runtime_s']:.2f} s")

    print(
        f"End-to-end timing (ms) | gNB init={row['phase1_gnb_init_e2e_ms']:.4f} | "
        f"V2I={row['phase2_v2i_auth_e2e_ms']:.4f} | "
        f"V2V={row['phase3_v2v_auth_e2e_ms']:.4f} | "
        f"BSM={row['phase3_bsm_processing_e2e_ms']:.4f}"
    )

    print(
        f"Detailed Phase 2 (ms) | reg={row['phase2_obu_reg_modeled_ms']:.4f} | "
        f"AKA={row['phase2_aka_modeled_ms']:.4f} | PQ={row['phase2_pq_keygen_ms']:.4f} | "
        f"verify={row['phase2_bootstrap_verify_ms']:.4f} | KDF/PID={row['phase2_kdf_pid_setup_ms']:.4f}"
    )

    print(
        f"Detailed Phase 3 (ms) | FULL gen/ver={row['phase3_full_beacon_gen_ms']:.4f}/{row['phase3_full_beacon_verify_ms']:.4f} | "
        f"REF gen/ver={row['phase3_ref_beacon_gen_ms']:.4f}/{row['phase3_ref_beacon_verify_ms']:.4f} | "
        f"resp tx/rx={row['phase3_response_tx_ms']:.4f}/{row['phase3_response_rx_ms']:.4f} | "
        f"KEM enc/dec={row['phase3_kem_encaps_ms']:.4f}/{row['phase3_kem_decaps_ms']:.4f} | "
        f"recv/send KDF={row['phase3_recv_kdf_ms']:.4f}/{row['phase3_send_kdf_ms']:.4f}"
    )

    print(
        f"Beacon TX total={int(row['beacon_tx_total'])}, with-neighbors={int(row['beacon_tx_with_neighbors'])}, "
        f"success-any={int(row['beacon_tx_success_any'])}, rx-success-total={int(row['beacon_rx_success_total'])}, "
        f"PDR={row['beacon_pdr_percent']:.2f}%"
    )
    print(
        f"BSM TX total={int(row['bsm_tx_total'])}, success={int(row['bsm_tx_success'])}, "
        f"rx-success-total={int(row['bsm_rx_success_total'])}, PDR={row['bsm_pdr_percent']:.2f}%"
    )
    print(
        f"Avg sizes (bytes): FULL={row['avg_beacon_full_size_bytes']:.2f}, REF={row['avg_beacon_ref_size_bytes']:.2f}, "
        f"effective beacon={row['avg_beacon_effective_size_bytes']:.2f}, response={row['avg_beacon_response_size_bytes']:.2f}, "
        f"bsm={row['avg_bsm_size_bytes']:.2f}"
    )
    print(
        f"V2V sessions established={int(row['v2v_sessions_established'])} | FULL={int(row['full_beacons_sent'])} | "
        f"REF={int(row['ref_beacons_sent'])} | FULL share={row['full_share_percent']:.2f}%"
    )
    print(f"Beacon fail reasons: {row['beacon_fail_reasons']}")
    print(f"BSM fail reasons: {row['bsm_fail_reasons']}")
    print(f"Channel drop reasons: {row['channel_drop_reasons']}")


def print_average_summary(row: Dict[str, Any]) -> None:
    print("\n" + "#" * 118)
    print(f"AVERAGED SUMMARY | Scenario: {row['scenario']} | Runs: {int(row['runs'])}")
    print(
        f"Avg runtime={row['runtime_s']:.2f} s | "
        f"Avg gNB init={row['phase1_gnb_init_e2e_ms']:.4f} ms | "
        f"Avg V2I={row['phase2_v2i_auth_e2e_ms']:.4f} ms | "
        f"Avg V2V={row['phase3_v2v_auth_e2e_ms']:.4f} ms | "
        f"Avg BSM={row['phase3_bsm_processing_e2e_ms']:.4f} ms"
    )
    print(
        f"Avg Beacon PDR={row['beacon_pdr_percent']:.2f}% | "
        f"Avg BSM PDR={row['bsm_pdr_percent']:.2f}%"
    )
    print(
        f"Avg FULL={row['full_beacons_sent']:.2f} | "
        f"Avg REF={row['ref_beacons_sent']:.2f} | "
        f"FULL share={row['full_share_percent']:.2f}% | "
        f"Avg effective beacon={row['avg_beacon_effective_size_bytes']:.2f} B"
    )
    print(f"Aggregated beacon fail reasons: {row['beacon_fail_reasons']}")
    print(f"Aggregated bsm fail reasons: {row['bsm_fail_reasons']}")
    print(f"Aggregated channel drop reasons: {row['channel_drop_reasons']}")
    print("#" * 118)


def save_rows_csv(rows: List[Dict[str, Any]], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_rows_json(rows: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def save_config_snapshot(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "SIG_ALG": SIG_ALG,
                "KEM_ALG": KEM_ALG,
                "DEFAULT_SIM_TIME_S": DEFAULT_SIM_TIME_S,
                "DEFAULT_DT_S": DEFAULT_DT_S,
                "DEFAULT_RUNS_PER_SCENARIO": DEFAULT_RUNS_PER_SCENARIO,
                "FRESHNESS_MS": FRESHNESS_MS,
                "KMAC_WINDOW_S": KMAC_WINDOW_S,
                "GNB_CERT_VALIDITY_S": GNB_CERT_VALIDITY_S,
                "OBU_CREDENTIAL_VALIDITY_S": OBU_CREDENTIAL_VALIDITY_S,
                "SESSION_REUSE_S": SESSION_REUSE_S,
                "NEIGHBOR_STALE_S": NEIGHBOR_STALE_S,
                "FULL_BEACON_COOLDOWN_S": FULL_BEACON_COOLDOWN_S,
                "FULL_MAX_NEW_PAIRS_PER_EVENT": FULL_MAX_NEW_PAIRS_PER_EVENT,
                "MODEL_GNB_REG_MS": MODEL_GNB_REG_MS,
                "MODEL_AKA_MS": MODEL_AKA_MS,
                "MODEL_OBU_REG_MS": MODEL_OBU_REG_MS,
                "SCENARIO_CONFIGS": {k.value: v for k, v in SCENARIO_CONFIGS.items()},
            },
            f,
            indent=2
        )


# ============================================================
# Main
# ============================================================

def main() -> None:
    sim_time_s = DEFAULT_SIM_TIME_S
    runs_per_scenario = DEFAULT_RUNS_PER_SCENARIO

    all_run_rows: List[Dict[str, Any]] = []
    all_avg_rows: List[Dict[str, Any]] = []

    scenarios = [
        ScenarioType.TEST_SMALL,
        ScenarioType.URBAN_CONGESTED,
        ScenarioType.HIGHWAY,
        ScenarioType.RURAL,
        ScenarioType.CITY_CENTER,
    ]

    for scenario in scenarios:
        scenario_rows: List[Dict[str, Any]] = []

        for run_idx in range(1, runs_per_scenario + 1):
            seed_val = RNG_SEED + (1000 * list(ScenarioType).index(scenario)) + run_idx
            random.seed(seed_val)
            np.random.seed(seed_val)

            # save plots only for the first run of each scenario
            make_plots = (run_idx == 1)

            sim = QAuth5GTunedNoAttackSimulator(
                scenario=scenario,
                sim_time_s=sim_time_s,
                run_idx=run_idx,
                make_plots=make_plots,
            )

            t0 = time.perf_counter()
            metrics = sim.run()
            runtime_s = time.perf_counter() - t0

            row = flatten_metrics(metrics, scenario, sim_time_s, runtime_s, run_idx)
            scenario_rows.append(row)
            all_run_rows.append(row)
            print_run_summary(row)

        avg_row = average_rows(scenario_rows)
        all_avg_rows.append(avg_row)
        print_average_summary(avg_row)

    save_rows_csv(all_run_rows, os.path.join(RESULTS_DIR, "qauth5g_tuned_no_attack_runs.csv"))
    save_rows_json(all_run_rows, os.path.join(RESULTS_DIR, "qauth5g_tuned_no_attack_runs.json"))
    save_rows_csv(all_avg_rows, os.path.join(RESULTS_DIR, "qauth5g_tuned_no_attack_averages.csv"))
    save_rows_json(all_avg_rows, os.path.join(RESULTS_DIR, "qauth5g_tuned_no_attack_averages.json"))
    save_config_snapshot(os.path.join(RESULTS_DIR, "qauth5g_tuned_no_attack_config.json"))

    print("\nSaved:")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_tuned_no_attack_runs.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_tuned_no_attack_runs.json')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_tuned_no_attack_averages.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_tuned_no_attack_averages.json')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_tuned_no_attack_config.json')}")
    print(f"  plots in {PLOTS_DIR}/")


if __name__ == "__main__":
    main()