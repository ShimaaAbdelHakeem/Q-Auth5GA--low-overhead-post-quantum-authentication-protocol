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
import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Tuple, Set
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

DEFAULT_SIM_TIME_S = 300.0
DEFAULT_DT_S = 0.1
DEFAULT_RUNS_PER_SCENARIO = 3

FRESHNESS_MS = 10_000
KMAC_WINDOW_S = 1.0
GNB_CERT_VALIDITY_S = 3600.0
OBU_CREDENTIAL_VALIDITY_S = 3600.0
SESSION_REUSE_S = 300.0
NEIGHBOR_STALE_S = 6.0
KEEPALIVE_MAX_S = 2.0
MAX_REPLAY_WINDOW = 256

FULL_BEACON_COOLDOWN_S = 35.0
FULL_MAX_NEW_PAIRS_PER_EVENT = 4

MODEL_GNB_REG_MS = 0.086
MODEL_AKA_MS = 2.000
MODEL_OBU_REG_MS = 0.006

REVOCATION_EXPIRY_S = 120.0
REPORT_COOLDOWN_S = 5.0
REPORT_ESCALATION_COOLDOWN_S = 10.0
REVOKED_DROP_COOLDOWN_S = 5.0
EVIDENCE_DEDUP_COOLDOWN_S = 8.0

DEFAULT_LOCAL_QUARANTINE_S = 12.0
DEFAULT_MDS_HARD_BLOCK_SCORE = 2.2

RESULTS_DIR = "results_phase4_refined"
PLOTS_DIR = "plots_phase4_refined"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

TRAJ_SAMPLE_EVERY_STEPS = 10


# ============================================================
# Plot config
# ============================================================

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
    "legend.fontsize": 7.2,
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.0,
    "figure.dpi": 150,
    "savefig.dpi": 600,
})


# ============================================================
# Scenario definitions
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


def safe_json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def evidence_digest(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(safe_json_dumps(payload).encode()).hexdigest()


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
# Registry for REF certificate IDs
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
# Attack and evidence enums
# ============================================================

class AttackType(Enum):
    REPLAY = auto()
    TAMPERING = auto()
    IMPERSONATION = auto()
    SYBIL = auto()
    COORDINATED_BURST = auto()
    MITM = auto()
    MALWARE = auto()
    JAMMING = auto()
    EAVESDROPPING = auto()
    DOS = auto()


class EvidenceType(Enum):
    INVALID_SIGNATURE = auto()
    INVALID_CREDENTIAL = auto()
    REPLAY_SEQUENCE = auto()
    STALE_TIMESTAMP = auto()
    INVALID_MAC = auto()
    NO_SESSION = auto()
    WRONG_TARGET = auto()
    OLD_SEQUENCE = auto()
    IMPOSSIBLE_SPEED = auto()
    IMPOSSIBLE_ACCELERATION = auto()
    POSITION_INCONSISTENT = auto()
    SENSOR_CONFLICT = auto()
    SYBIL_CLUSTER = auto()
    COORDINATED_BURST = auto()
    FLOODING = auto()
    REVOKED_SENDER = auto()


# ============================================================
# Protocol data structures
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
        return (
            self.pid
            + self.pk_obu_sig
            + int(self.valid_until_s).to_bytes(8, "big")
            + self.gnb_id.encode()
            + b"|"
            + self.gnb_signature
        )


@dataclass
class BeaconMessage:
    sender_pid: bytes
    beacon_type: str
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
                len(cred).to_bytes(2, "big"),
                cred,
                len(eph).to_bytes(2, "big"),
                eph,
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
# Phase 4 dataclasses
# ============================================================

@dataclass
class LocalMisbehaviorEvidence:
    reporter_pid: bytes
    target_pid: bytes
    ts_s: float
    evidence_type: EvidenceType
    score: float
    details: Dict[str, Any]
    message_digest: str


@dataclass
class OBUReport:
    reporter_pid: bytes
    target_pid: bytes
    evidence_items: List[LocalMisbehaviorEvidence]
    ts_s: float
    signature: bytes


@dataclass
class GNBRequest:
    gnb_id: str
    target_pid: bytes
    reports: List[OBUReport]
    aggregated_score: float
    td_s: float
    signature: bytes


@dataclass
class RevocationCommand:
    target_pid: bytes
    issued_at_s: float
    expiry_s: float
    reason: str
    signature: bytes


@dataclass
class BlocklistEntry:
    pid: bytes
    reason: str
    issued_at_s: float
    expiry_s: float


@dataclass
class AttackEvent:
    event_id: str
    attack_type: AttackType
    attacker_name: str
    target_name: Optional[str]
    start_s: float
    end_s: float
    probability: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    active: bool = True


@dataclass
class PacketInstance:
    packet_id: str
    sender_name: str
    receiver_name: str
    sender_pid: bytes
    receiver_pid: bytes
    msg_type: str
    sim_time_s: float
    malicious: bool
    attack_events: List[AttackEvent] = field(default_factory=list)
    failure_reason: Optional[str] = None
    accepted: bool = False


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


@dataclass
class Phase4Metrics:
    local_alerts_total: int = 0
    reports_created_total: int = 0
    reports_sent_to_gnb_total: int = 0
    reports_verified_by_gnb_total: int = 0
    gnb_requests_created_total: int = 0
    gnb_requests_verified_by_etmu_total: int = 0
    revocation_commands_issued_total: int = 0
    revocation_commands_verified_total: int = 0
    local_blocklist_updates_total: int = 0

    attempts_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    protocol_detected_events_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    mds_detected_events_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    detected_events_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    prevented_events_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    successful_events_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    malicious_packets_injected_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    malicious_packets_detected_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    malicious_packets_blocked_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    malicious_packets_accepted_by_attack: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    evidence_by_type: Dict[str, int] = field(default_factory=lambda: defaultdict(int))

    false_positive_total: int = 0
    false_negative_total: int = 0

    time_to_detect_ms: List[float] = field(default_factory=list)
    time_to_revoke_ms: List[float] = field(default_factory=list)

    legit_beacon_tx_total: int = 0
    legit_beacon_rx_success_total: int = 0
    malicious_beacon_tx_total: int = 0
    malicious_beacon_rx_success_total: int = 0

    legit_bsm_tx_total: int = 0
    legit_bsm_rx_success_total: int = 0
    malicious_bsm_tx_total: int = 0
    malicious_bsm_rx_success_total: int = 0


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

        obj = cls(gnb_id, position, pk_kem, sk_kem, pk_sig, sk_sig)
        obj._pq_keygen_ms = kem_ms + sig_ms
        obj.local_blocklist = {}
        obj.pending_reports_by_target = defaultdict(list)
        obj.last_escalation_time_by_target = {}
        return obj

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
    known_neighbors: Set[bytes] = field(default_factory=set)

    last_beacon_time_s: float = -1e9
    last_beacon_pos: Optional[np.ndarray] = None
    last_full_beacon_time_s: float = -1e9
    beacon_counter: int = 0

    trajectory: List[Tuple[float, float]] = field(default_factory=list)

    local_blocklist: Dict[bytes, BlocklistEntry] = field(default_factory=dict)
    recent_peer_messages: Dict[bytes, deque] = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=12)))
    local_evidence_buffer: Dict[bytes, List[LocalMisbehaviorEvidence]] = field(default_factory=lambda: defaultdict(list))
    last_report_time_by_target: Dict[bytes, float] = field(default_factory=dict)
    report_cooldown_s: float = REPORT_COOLDOWN_S
    recent_evidence_keys: Dict[Tuple[bytes, str, str], float] = field(default_factory=dict)
    last_revoked_drop_time: Dict[bytes, float] = field(default_factory=dict)
    local_quarantine_until: Dict[bytes, float] = field(default_factory=dict)
    last_mds_action_time: Dict[bytes, float] = field(default_factory=dict)

    is_malicious: bool = False
    malicious_profile: Optional[AttackType] = None

    def prune_neighbors(self, now_s: float) -> None:
        stale = [pid for pid, st in self.neighbor_cache.items() if (now_s - st.last_seen_s) > NEIGHBOR_STALE_S]
        for pid in stale:
            self.neighbor_cache.pop(pid, None)
            self.known_neighbors.discard(pid)


# ============================================================
# Local MDS and gNB aggregation
# ============================================================

class LocalMDS:
    def __init__(
        self,
        max_speed_mps: float = 55.0,
        max_accel_mps2: float = 12.0,
        stale_window_s: float = 3.0,
        flooding_threshold_per_s: float = 8.0,
        position_jump_factor: float = 2.2,
        burst_window_s: float = 0.50,
    ):
        self.max_speed_mps = max_speed_mps
        self.max_accel_mps2 = max_accel_mps2
        self.stale_window_s = stale_window_s
        self.flooding_threshold_per_s = flooding_threshold_per_s
        self.position_jump_factor = position_jump_factor
        self.burst_window_s = burst_window_s

    def analyze_recent(
        self,
        reporter_obu: OBU,
        target_pid: bytes,
        recent_msgs: List[Dict[str, Any]],
        now_s: float,
    ) -> List[LocalMisbehaviorEvidence]:
        findings: List[LocalMisbehaviorEvidence] = []
        if not recent_msgs:
            return findings

        cur = recent_msgs[-1]
        prev = recent_msgs[-2] if len(recent_msgs) >= 2 else None
        cur_ts = float(cur.get("ts_s", now_s))

        if now_s - cur_ts > self.stale_window_s:
            findings.append(LocalMisbehaviorEvidence(
                reporter_pid=reporter_obu.pid,
                target_pid=target_pid,
                ts_s=now_s,
                evidence_type=EvidenceType.STALE_TIMESTAMP,
                score=0.8,
                details={"age_s": now_s - cur_ts},
                message_digest=evidence_digest(cur),
            ))

        if prev is not None:
            prev_ts = float(prev.get("ts_s", now_s))
            seq_cur = cur.get("seq")
            seq_prev = prev.get("seq")
            if seq_cur is not None and seq_prev is not None and seq_cur <= seq_prev:
                findings.append(LocalMisbehaviorEvidence(
                    reporter_pid=reporter_obu.pid,
                    target_pid=target_pid,
                    ts_s=now_s,
                    evidence_type=EvidenceType.REPLAY_SEQUENCE,
                    score=1.0,
                    details={"seq_prev": seq_prev, "seq_cur": seq_cur},
                    message_digest=evidence_digest(cur),
                ))

            p0 = prev.get("position")
            p1 = cur.get("position")
            if p0 is not None and p1 is not None:
                dt = max(cur_ts - prev_ts, 1e-3)
                dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                observed_speed = dist / dt
                if observed_speed > self.max_speed_mps:
                    findings.append(LocalMisbehaviorEvidence(
                        reporter_pid=reporter_obu.pid,
                        target_pid=target_pid,
                        ts_s=now_s,
                        evidence_type=EvidenceType.IMPOSSIBLE_SPEED,
                        score=1.4,
                        details={"speed_mps": observed_speed, "dt_s": dt, "dist_m": dist},
                        message_digest=evidence_digest(cur),
                    ))

                v0 = prev.get("speed_mps")
                v1 = cur.get("speed_mps")
                if v0 is not None and v1 is not None:
                    accel = abs(float(v1) - float(v0)) / dt
                    if accel > self.max_accel_mps2:
                        findings.append(LocalMisbehaviorEvidence(
                            reporter_pid=reporter_obu.pid,
                            target_pid=target_pid,
                            ts_s=now_s,
                            evidence_type=EvidenceType.IMPOSSIBLE_ACCELERATION,
                            score=1.2,
                            details={"accel_mps2": accel, "dt_s": dt},
                            message_digest=evidence_digest(cur),
                        ))

                claimed_speed = cur.get("claimed_speed_mps")
                if claimed_speed is not None:
                    max_plausible = max(self.max_speed_mps, float(claimed_speed) * self.position_jump_factor)
                    if dist > max_plausible * dt:
                        findings.append(LocalMisbehaviorEvidence(
                            reporter_pid=reporter_obu.pid,
                            target_pid=target_pid,
                            ts_s=now_s,
                            evidence_type=EvidenceType.POSITION_INCONSISTENT,
                            score=1.15,
                            details={"dist_m": dist, "dt_s": dt, "claimed_speed_mps": claimed_speed},
                            message_digest=evidence_digest(cur),
                        ))

        if "claimed_speed_mps" in cur and cur.get("speed_mps") is not None:
            claimed = float(cur["claimed_speed_mps"])
            observed = float(cur["speed_mps"])
            if abs(claimed - observed) > 12.0:
                findings.append(LocalMisbehaviorEvidence(
                    reporter_pid=reporter_obu.pid,
                    target_pid=target_pid,
                    ts_s=now_s,
                    evidence_type=EvidenceType.SENSOR_CONFLICT,
                    score=1.05,
                    details={"claimed": claimed, "observed": observed},
                    message_digest=evidence_digest(cur),
                ))

        tail = recent_msgs[-8:]
        if len(tail) >= 4:
            ts_list = sorted(float(m.get("ts_s", now_s)) for m in tail)
            span = max(ts_list[-1] - ts_list[0], 1e-3)
            rate = len(ts_list) / span
            if rate > self.flooding_threshold_per_s:
                findings.append(LocalMisbehaviorEvidence(
                    reporter_pid=reporter_obu.pid,
                    target_pid=target_pid,
                    ts_s=now_s,
                    evidence_type=EvidenceType.FLOODING,
                    score=1.1,
                    details={"msg_rate_per_s": rate},
                    message_digest=evidence_digest(cur),
                ))

            tight_tail = [t for t in ts_list if ts_list[-1] - t <= self.burst_window_s]
            if len(tight_tail) >= 4:
                findings.append(LocalMisbehaviorEvidence(
                    reporter_pid=reporter_obu.pid,
                    target_pid=target_pid,
                    ts_s=now_s,
                    evidence_type=EvidenceType.COORDINATED_BURST,
                    score=1.25,
                    details={"burst_count": len(tight_tail), "window_s": self.burst_window_s},
                    message_digest=evidence_digest({"target": target_pid.hex(), "burst_count": len(tight_tail), "ts": round(now_s, 3)}),
                ))

        return findings


def build_local_mds_for_scenario(scenario: ScenarioType) -> LocalMDS:
    if scenario == ScenarioType.HIGHWAY:
        return LocalMDS(
            max_speed_mps=90.0,
            max_accel_mps2=22.0,
            stale_window_s=2.5,
            flooding_threshold_per_s=14.0,
            position_jump_factor=4.5,
            burst_window_s=0.30,
        )
    if scenario == ScenarioType.RURAL:
        return LocalMDS(
            max_speed_mps=65.0,
            max_accel_mps2=14.0,
            stale_window_s=3.5,
            flooding_threshold_per_s=7.0,
            position_jump_factor=2.8,
            burst_window_s=0.60,
        )
    if scenario == ScenarioType.CITY_CENTER:
        return LocalMDS(
            max_speed_mps=45.0,
            max_accel_mps2=10.0,
            stale_window_s=3.0,
            flooding_threshold_per_s=8.0,
            position_jump_factor=2.2,
            burst_window_s=0.45,
        )
    return LocalMDS()


class GNBAggregator:
    def __init__(
        self,
        report_window_s: float = 12.0,
        min_distinct_reporters: int = 2,
        min_aggregate_score: float = 2.0,
    ):
        self.report_window_s = report_window_s
        self.min_distinct_reporters = min_distinct_reporters
        self.min_aggregate_score = min_aggregate_score

    def correlate(self, reports: List[OBUReport], now_s: float) -> Tuple[bool, float]:
        fresh = [r for r in reports if now_s - r.ts_s <= self.report_window_s]
        if not fresh:
            return False, 0.0

        reporters = {r.reporter_pid for r in fresh}
        agg_score = sum(ev.score for r in fresh for ev in r.evidence_items)

        if len(reporters) < self.min_distinct_reporters:
            return False, agg_score
        if agg_score < self.min_aggregate_score:
            return False, agg_score
        return True, agg_score


# ============================================================
# Attack manager
# ============================================================

class AttackManager:
    def __init__(
        self,
        attack_probability: float = 0.10,
        coordinated_burst_size: int = 15,
        sybil_identities: int = 5,
    ):
        self.attack_probability = attack_probability
        self.coordinated_burst_size = coordinated_burst_size
        self.sybil_identities = sybil_identities
        self.events: List[AttackEvent] = []
        self.bsm_history_by_attacker_target: Dict[Tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=12))
        self.sybil_ids_by_attacker: Dict[str, List[bytes]] = {}

    def scenario_profile(self, scenario: ScenarioType) -> Dict[str, Any]:
        profiles = {
            ScenarioType.TEST_SMALL: {"attacker_fraction": 0.12, "window_min": 18.0, "window_max": 35.0, "start_min": 12.0, "start_max_ratio": 0.35, "overlap_prob": 0.10},
            ScenarioType.URBAN_CONGESTED: {"attacker_fraction": 0.12, "window_min": 25.0, "window_max": 60.0, "start_min": 20.0, "start_max_ratio": 0.50, "overlap_prob": 0.35},
            ScenarioType.HIGHWAY: {"attacker_fraction": 0.10, "window_min": 18.0, "window_max": 45.0, "start_min": 20.0, "start_max_ratio": 0.45, "overlap_prob": 0.25},
            ScenarioType.RURAL: {"attacker_fraction": 0.08, "window_min": 22.0, "window_max": 55.0, "start_min": 25.0, "start_max_ratio": 0.55, "overlap_prob": 0.15},
            ScenarioType.CITY_CENTER: {"attacker_fraction": 0.14, "window_min": 30.0, "window_max": 70.0, "start_min": 20.0, "start_max_ratio": 0.55, "overlap_prob": 0.45},
        }
        return profiles[scenario]

    def event_probability(self, atype: AttackType, scenario: ScenarioType) -> float:
        base = {
            AttackType.REPLAY: 0.14,
            AttackType.TAMPERING: 0.10,
            AttackType.IMPERSONATION: 0.10,
            AttackType.SYBIL: 0.08,
            AttackType.COORDINATED_BURST: 0.08,
            AttackType.DOS: 0.11,
            AttackType.MITM: 0.07,
            AttackType.MALWARE: 0.08,
            AttackType.JAMMING: 0.10,
            AttackType.EAVESDROPPING: 0.05,
        }[atype]
        scenario_boost = {
            ScenarioType.TEST_SMALL: 0.95,
            ScenarioType.URBAN_CONGESTED: 1.00,
            ScenarioType.HIGHWAY: 0.95,
            ScenarioType.RURAL: 0.85,
            ScenarioType.CITY_CENTER: 1.15,
        }[scenario]
        return float(np.clip(base * scenario_boost, 0.03, 0.25))

    def schedule_default_events(self, obus: List[OBU], sim_time_s: float, scenario: Optional[ScenarioType] = None) -> None:
        if not obus:
            return
        scenario = scenario or ScenarioType.TEST_SMALL
        profile = self.scenario_profile(scenario)
        num_attackers = max(1, int(profile["attacker_fraction"] * len(obus)))
        attackers = random.sample(obus, min(num_attackers, len(obus)))
        primary_cycle = [
            AttackType.REPLAY,
            AttackType.TAMPERING,
            AttackType.IMPERSONATION,
            AttackType.SYBIL,
            AttackType.COORDINATED_BURST,
            AttackType.DOS,
            AttackType.MITM,
            AttackType.MALWARE,
            AttackType.JAMMING,
            AttackType.EAVESDROPPING,
        ]

        for idx, attacker in enumerate(attackers):
            primary = primary_cycle[idx % len(primary_cycle)]
            start_s = random.uniform(profile["start_min"], sim_time_s * profile["start_max_ratio"])
            duration = random.uniform(profile["window_min"], profile["window_max"])
            end_s = min(sim_time_s, start_s + duration)
            eid = f"{primary.name}:{attacker.name}:{idx}:{int(start_s * 1000)}"
            self.events.append(AttackEvent(
                event_id=eid,
                attack_type=primary,
                attacker_name=attacker.name,
                target_name=None,
                start_s=start_s,
                end_s=end_s,
                probability=self.event_probability(primary, scenario),
                metadata={"scenario": scenario.name, "role": "primary"},
            ))

            if primary == AttackType.SYBIL:
                self.sybil_ids_by_attacker[attacker.name] = [hashlib.sha256(f"{attacker.name}-sybil-{k}".encode()).digest()[:8] for k in range(self.sybil_identities)]

            if random.random() < profile["overlap_prob"]:
                overlap_type = random.choice([
                    AttackType.REPLAY,
                    AttackType.TAMPERING,
                    AttackType.DOS,
                    AttackType.COORDINATED_BURST,
                    AttackType.MITM,
                    AttackType.MALWARE,
                    AttackType.JAMMING,
                ])
                overlap_start = max(profile["start_min"], start_s + random.uniform(-8.0, 8.0))
                overlap_end = min(sim_time_s, overlap_start + random.uniform(profile["window_min"] * 0.5, profile["window_max"] * 0.7))
                oeid = f"{overlap_type.name}:{attacker.name}:ov:{int(overlap_start * 1000)}"
                self.events.append(AttackEvent(
                    event_id=oeid,
                    attack_type=overlap_type,
                    attacker_name=attacker.name,
                    target_name=None,
                    start_s=overlap_start,
                    end_s=overlap_end,
                    probability=self.event_probability(overlap_type, scenario),
                    metadata={"scenario": scenario.name, "role": "overlap"},
                ))

    def active_events_for(self, attacker_name: str, now_s: float) -> List[AttackEvent]:
        return [e for e in self.events if e.active and e.attacker_name == attacker_name and e.start_s <= now_s <= e.end_s]

    def record_last_bsm(self, sender_name: str, target_name: str, bsm_obj: BSMMessage) -> None:
        self.bsm_history_by_attacker_target[(sender_name, target_name)].append(copy.deepcopy(bsm_obj))

    def get_replay_candidate(self, sender_name: str, target_name: str, current_seq: int) -> Optional[BSMMessage]:
        history = self.bsm_history_by_attacker_target.get((sender_name, target_name))
        if not history:
            return None
        older = [pkt for pkt in history if pkt.seq < current_seq]
        if not older:
            return None
        return copy.deepcopy(random.choice(older[-min(3, len(older)):]))

    def _resign_bsm_for_sender(self, sender: OBU, bsm_obj: BSMMessage) -> BSMMessage:
        sess = sender.v2v_sessions.get(bsm_obj.target_pid)
        if sess is None:
            return bsm_obj
        temp = BSMMessage(bsm_obj.sender_pid, bsm_obj.target_pid, bsm_obj.seq, bsm_obj.sender_ts_ms, bsm_obj.payload, b"")
        kmac = derive_kmac(sess, bsm_obj.sender_ts_ms)
        bsm_obj.mac = hmac_sha256_short(kmac, temp.signed_bytes(), length=16)
        return bsm_obj

    def maybe_mutate_bsm(self, sender: OBU, receiver: OBU, bsm_obj: BSMMessage, now_s: float) -> Tuple[List[Tuple[BSMMessage, List[AttackEvent]]], List[AttackEvent]]:
        outgoing: List[Tuple[BSMMessage, List[AttackEvent]]] = [(bsm_obj, [])]
        triggered_events: List[AttackEvent] = []

        for event in self.active_events_for(sender.name, now_s):
            if random.random() > event.probability:
                continue

            if event.attack_type == AttackType.REPLAY:
                old = self.get_replay_candidate(sender.name, receiver.name, bsm_obj.seq)
                if old is not None:
                    outgoing = [(old, [event])]
                    triggered_events.append(event)

            elif event.attack_type == AttackType.TAMPERING:
                tampered = copy.deepcopy(bsm_obj)
                if isinstance(tampered.payload, dict):
                    if "position" in tampered.payload:
                        tampered.payload["position"] = [round(float(tampered.payload["position"][0] + random.uniform(40.0, 90.0)), 3), round(float(tampered.payload["position"][1] + random.uniform(40.0, 90.0)), 3)]
                    if "velocity" in tampered.payload:
                        tampered.payload["velocity"] = [round(float(tampered.payload["velocity"][0] * random.uniform(2.0, 3.2)), 3), round(float(tampered.payload["velocity"][1] * random.uniform(1.8, 3.0)), 3)]
                    tampered.payload["speed_mps"] = round(float(np.linalg.norm(np.array(tampered.payload.get("velocity", [0.0, 0.0])))), 3)
                    tampered.payload["claimed_speed_mps"] = round(float(tampered.payload.get("claimed_speed_mps", 0.0)) + random.uniform(16.0, 28.0), 3)
                    tampered.payload["timestamp_s"] = round(now_s, 3)
                tampered = self._resign_bsm_for_sender(sender, tampered)
                outgoing = [(tampered, [event])]
                triggered_events.append(event)

            elif event.attack_type == AttackType.IMPERSONATION:
                fake = copy.deepcopy(bsm_obj)
                fake.sender_pid = hashlib.sha256(f"imp-{sender.name}-{now_s}".encode()).digest()[:8]
                outgoing = [(fake, [event])]
                triggered_events.append(event)

            elif event.attack_type == AttackType.SYBIL:
                fake_list = []
                sybils = self.sybil_ids_by_attacker.get(sender.name, [])
                if sybils:
                    for spid in sybils[:min(3, len(sybils))]:
                        fake = copy.deepcopy(bsm_obj)
                        fake.sender_pid = spid
                        if isinstance(fake.payload, dict):
                            fake.payload["claimed_speed_mps"] = round(float(fake.payload.get("claimed_speed_mps", 0.0)) + random.uniform(8.0, 18.0), 3)
                        fake_list.append((fake, [event]))
                    outgoing = fake_list
                    triggered_events.append(event)

            elif event.attack_type == AttackType.COORDINATED_BURST:
                burst = []
                burst_n = max(6, min(self.coordinated_burst_size, 12))
                for k in range(burst_n):
                    bb = copy.deepcopy(bsm_obj)
                    if isinstance(bb.payload, dict):
                        bb.payload["timestamp_s"] = round(now_s + 0.015 * k, 6)
                        bb.payload["claimed_speed_mps"] = round(float(bb.payload.get("claimed_speed_mps", 0.0)) + random.uniform(6.0, 14.0), 3)
                    bb.sender_ts_ms = int((now_s + 0.015 * k) * 1000)
                    bb = self._resign_bsm_for_sender(sender, bb)
                    burst.append((bb, [event]))
                outgoing = burst
                triggered_events.append(event)

            elif event.attack_type == AttackType.DOS:
                burst = []
                for k in range(8):
                    bb = copy.deepcopy(bsm_obj)
                    if isinstance(bb.payload, dict):
                        bb.payload["timestamp_s"] = round(now_s + 0.005 * k, 6)
                    bb.sender_ts_ms = int((now_s + 0.005 * k) * 1000)
                    bb = self._resign_bsm_for_sender(sender, bb)
                    burst.append((bb, [event]))
                outgoing = burst
                triggered_events.append(event)

            elif event.attack_type == AttackType.MITM:
                mode = random.choice(["alter_invalid_mac", "delay_replay"])
                if mode == "delay_replay":
                    old = self.get_replay_candidate(sender.name, receiver.name, bsm_obj.seq)
                    if old is not None:
                        outgoing = [(old, [event])]
                        triggered_events.append(event)
                        continue

                tampered = copy.deepcopy(bsm_obj)
                if isinstance(tampered.payload, dict):
                    if "position" in tampered.payload:
                        tampered.payload["position"] = [
                            round(float(tampered.payload["position"][0] + random.uniform(25.0, 65.0)), 3),
                            round(float(tampered.payload["position"][1] - random.uniform(20.0, 55.0)), 3),
                        ]
                    tampered.payload["timestamp_s"] = round(max(0.0, now_s - random.uniform(0.8, 1.6)), 6)
                tampered.mac = b"\x00" * len(tampered.mac)
                outgoing = [(tampered, [event])]
                triggered_events.append(event)

            elif event.attack_type == AttackType.MALWARE:
                burst = []
                copies = 2 if random.random() < 0.35 else 1
                for k in range(copies):
                    bb = copy.deepcopy(bsm_obj)
                    if isinstance(bb.payload, dict):
                        if "position" in bb.payload:
                            bb.payload["position"] = [
                                round(float(bb.payload["position"][0] + random.uniform(20.0, 55.0)), 3),
                                round(float(bb.payload["position"][1] + random.uniform(15.0, 45.0)), 3),
                            ]
                        if "velocity" in bb.payload:
                            bb.payload["velocity"] = [
                                round(float(bb.payload["velocity"][0] * random.uniform(1.6, 2.8)), 3),
                                round(float(bb.payload["velocity"][1] * random.uniform(1.4, 2.4)), 3),
                            ]
                        bb.payload["speed_mps"] = round(float(np.linalg.norm(np.array(bb.payload.get("velocity", [0.0, 0.0])))), 3)
                        bb.payload["claimed_speed_mps"] = round(float(bb.payload.get("claimed_speed_mps", 0.0)) + random.uniform(10.0, 24.0), 3)
                        bb.payload["timestamp_s"] = round(now_s + 0.001 * k, 6)
                    bb.sender_ts_ms = int((now_s + 0.001 * k) * 1000)
                    bb = self._resign_bsm_for_sender(sender, bb)
                    burst.append((bb, [event]))
                outgoing = burst
                triggered_events.append(event)

            elif event.attack_type == AttackType.EAVESDROPPING:
                triggered_events.append(event)

            elif event.attack_type == AttackType.JAMMING:
                triggered_events.append(event)

        return outgoing, triggered_events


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
# Mobility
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
# Plotting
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

    for g in gnbs:
        circle = plt.Circle(
            g.position, cov_r, fill=False, linewidth=0.8,
            linestyle="--", alpha=0.35, color="#1f77b4", zorder=1
        )
        ax.add_patch(circle)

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

    xs = [o.position[0] for o in obus]
    ys = [o.position[1] for o in obus]
    ax.scatter(xs, ys, s=10, c="#d62728", edgecolors="black", linewidths=0.2, label="Vehicles", zorder=3)

    gx = [g.position[0] for g in gnbs]
    gy = [g.position[1] for g in gnbs]
    ax.scatter(gx, gy, s=34, marker="^", c="#1f77b4", edgecolors="black", linewidths=0.3, label="gNB", zorder=4)

    if gnbs:
        g0 = gnbs[0]
        ax.text(g0.position[0], g0.position[1] + 0.02 * height, "gNB",
                fontsize=7.0, weight="bold", ha="center", va="bottom", color="#1f77b4")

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
# Refined simulator
# ============================================================

class QAuth5GPhase4AttackSimulator:
    def __init__(
        self,
        scenario: ScenarioType,
        sim_time_s: float = DEFAULT_SIM_TIME_S,
        run_idx: int = 1,
        make_plots: bool = False,
        enable_attacks: bool = True,
    ):
        CertRegistry.reset()

        self.scenario = scenario
        self.cfg = SCENARIO_CONFIGS[scenario]
        self.sim_time_s = sim_time_s
        self.run_idx = run_idx
        self.make_plots = make_plots
        self.enable_attacks = enable_attacks

        self.metrics = ProtocolMetrics()
        self.phase4 = Phase4Metrics()

        self.etmu = ETMU.create()
        self.local_mds = build_local_mds_for_scenario(scenario)
        self.gnb_aggregator = GNBAggregator()
        self.attack_manager = AttackManager(attack_probability=0.10, coordinated_burst_size=15, sybil_identities=5)

        self.pair_bootstrap_state: Dict[Tuple[bytes, bytes], bool] = {}
        self.pair_first_contact_time: Dict[Tuple[bytes, bytes], float] = {}
        self.active_revocations_until: Dict[bytes, float] = {}

        self.protocol_detected_event_ids: Set[str] = set()
        self.mds_detected_event_ids: Set[str] = set()
        self.detected_event_ids_union: Set[str] = set()
        self.prevented_event_ids: Set[str] = set()
        self.successful_event_ids: Set[str] = set()
        self.event_final_status: Dict[str, str] = {}

        self.packet_detected_keys: Set[Tuple[str, str]] = set()
        self.jamming_attempted_ids: Set[str] = set()
        self.jamming_success_ids: Set[str] = set()
        self.eaves_attempted_ids: Set[str] = set()
        self.eaves_success_ids: Set[str] = set()

        self.gnb_by_id: Dict[str, GNB] = {}
        self.pid_to_obu: Dict[bytes, OBU] = {}

        gnb_positions = generate_gnb_positions(scenario, self.cfg)
        self.gnbs = [GNB.create(f"gNB-{i}", pos) for i, pos in enumerate(gnb_positions)]
        self.gnb_by_id = {g.gnb_id: g for g in self.gnbs}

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

    # ----------------------
    # Phase 1 / 2
    # ----------------------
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

    def nearest_gnb(self, obu: OBU) -> GNB:
        return min(self.gnbs, key=lambda g: np_dist(obu.position, np.array(g.position, dtype=float)))

    def phase2_bootstrap(self, now_s: float) -> None:
        epoch_key = self.etmu.get_epoch_beacon_key(epoch_idx=0)

        for obu in self.obus:
            gnb = self.nearest_gnb(obu)
            obu.serving_gnb_id = gnb.gnb_id

            self.metrics.phase2.obu_reg_modeled_ms.append(MODEL_OBU_REG_MS)
            self.metrics.phase2.aka_modeled_ms.append(MODEL_AKA_MS)

            t1 = time.perf_counter()
            obu.k_amf = secrets.token_bytes(32)
            obu.seed_pq = derive_seed_pq(obu.k_amf, obu.supi)
            obu.pk_obu_kem, obu.sk_obu_kem = KEM.keygen()
            obu.pk_obu_sig, obu.sk_obu_sig = SIG.keygen()
            pq_ms = (time.perf_counter() - t1) * 1000.0
            self.metrics.phase2.pq_keygen_ms.append(pq_ms)
            self.pk_sig_len = len(obu.pk_obu_sig)

            t2 = time.perf_counter()
            verified = derive_seed_pq(obu.k_amf, obu.supi) == obu.seed_pq
            verify_ms = (time.perf_counter() - t2) * 1000.0
            self.metrics.phase2.bootstrap_verify_ms.append(verify_ms)
            if not verified:
                raise RuntimeError(f"Phase-2 verification failed for {obu.name}")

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

            self.metrics.phase2.v2i_auth_e2e_ms.append(
                MODEL_OBU_REG_MS + MODEL_AKA_MS + pq_ms + verify_ms + kdf_pid_ms
            )

            self.next_beacon_time[obu.name] = random.uniform(0.0, self.cfg["beacon_interval_s"])
            self.next_bsm_time[obu.name] = random.uniform(0.0, self.cfg["bsm_interval_s"])

    def bootstrap(self) -> None:
        self.phase1_trust_anchor(now_s=0.0)
        self.phase2_bootstrap(now_s=0.0)

        for obu in self.obus:
            self.pid_to_obu[obu.pid] = obu

        if self.enable_attacks:
            self.attack_manager.schedule_default_events(self.obus, self.sim_time_s, self.scenario)
            malicious_names = {e.attacker_name for e in self.attack_manager.events}
            for obu in self.obus:
                if obu.name in malicious_names:
                    obu.is_malicious = True
                    first = next(e.attack_type for e in self.attack_manager.events if e.attacker_name == obu.name)
                    obu.malicious_profile = first

    # ----------------------
    # Neighboring / channel
    # ----------------------
    def neighbors_of(self, obu: OBU) -> List[OBU]:
        return [
            other for other in self.obus
            if other is not obu and np_dist(obu.position, other.position) <= self.cfg["v2v_range_m"]
        ]

    def channel_success_probability(self, sender: OBU, receiver: OBU, msg_type: str) -> float:
        d = np_dist(sender.position, receiver.position)
        max_r = self.cfg["v2v_range_m"]
        rel = min(1.0, max(0.0, d / max_r))

        base_success = self.cfg["channel_base_success"]
        congestion_scale = self.cfg["channel_congestion_scale"]
        local_neighbors = len(self.neighbors_of(sender))

        if msg_type == "beacon":
            congestion_penalty = congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.016 * (rel ** 1.6)
        elif msg_type == "response":
            congestion_penalty = 0.40 * congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.012 * (rel ** 1.5)
        else:
            congestion_penalty = 0.25 * congestion_scale * max(0, local_neighbors - 3)
            dist_penalty = 0.008 * (rel ** 1.3)

        fading = random.uniform(-0.0025, 0.0025)
        p = base_success - congestion_penalty - dist_penalty + fading

        # Jamming is modeled as a localized channel attack that degrades delivery
        # for beacons, responses, and BSMs without modifying packet contents.
        now_s = getattr(self, "current_sim_time_s", 0.0)
        for ev in self.attack_manager.events:
            if ev.attack_type != AttackType.JAMMING or not ev.active:
                continue
            if not (ev.start_s <= now_s <= ev.end_s):
                continue
            jammer = next((o for o in self.obus if o.name == ev.attacker_name), None)
            if jammer is None:
                continue

            jam_radius = 320.0 if self.scenario == ScenarioType.HIGHWAY else 260.0
            near_sender = np_dist(sender.position, jammer.position) <= jam_radius
            near_receiver = np_dist(receiver.position, jammer.position) <= jam_radius
            if not (near_sender or near_receiver):
                continue

            if ev.event_id not in self.jamming_attempted_ids:
                self.jamming_attempted_ids.add(ev.event_id)
                self.phase4.attempts_by_attack[AttackType.JAMMING.name] += 1

            if msg_type == "beacon":
                p *= 0.55
            elif msg_type == "response":
                p *= 0.65
            else:
                p *= 0.60

        return float(np.clip(p, 0.96, 0.999))

    def channel_deliver(self, sender: OBU, receiver: OBU, msg_type: str) -> bool:
        return random.random() <= self.channel_success_probability(sender, receiver, msg_type)

    # ----------------------
    # FULL / REF decision
    # ----------------------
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

    # ----------------------
    # Beacon construction / verification
    # ----------------------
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

    def verify_beacon(self, receiver: OBU, beacon: BeaconMessage, now_s: float) -> Tuple[bool, Optional[str], Optional[OBUShortTermCredential], float]:
        if int(now_s * 1000) - beacon.ts_ms > FRESHNESS_MS:
            self.metrics.failures.beacon_fail_reasons["stale_beacon"] += 1
            return False, "stale_beacon", None, 0.0

        t0 = time.perf_counter()
        cred: Optional[OBUShortTermCredential] = None

        if beacon.beacon_type == "FULL":
            if beacon.credential_blob is None or beacon.eph_pub is None:
                self.metrics.failures.beacon_fail_reasons["malformed_full_beacon"] += 1
                return False, "malformed_full_beacon", None, 0.0

            cred = self.parse_credential_blob(beacon.credential_blob)
            gnb = self.gnb_by_id.get(cred.gnb_id)
            if gnb is None:
                self.metrics.failures.beacon_fail_reasons["unknown_gnb"] += 1
                return False, "unknown_gnb", None, 0.0
            if now_s > cred.valid_until_s:
                self.metrics.failures.beacon_fail_reasons["expired_credential"] += 1
                return False, "expired_credential", None, 0.0
            if not gnb.verify_obu_credential(cred):
                self.metrics.failures.beacon_fail_reasons["invalid_gnb_signed_credential"] += 1
                return False, "invalid_gnb_signed_credential", None, 0.0
            if not SIG.verify(cred.pk_obu_sig, beacon.body(), beacon.auth_tag):
                self.metrics.failures.beacon_fail_reasons["invalid_obu_signature"] += 1
                return False, "invalid_obu_signature", None, 0.0
        else:
            cert_blob = CertRegistry.fetch(beacon.cert_id or 0)
            if cert_blob is None:
                self.metrics.failures.beacon_fail_reasons["unknown_cert_id"] += 1
                return False, "unknown_cert_id", None, 0.0

            cred = self.parse_credential_blob(cert_blob)
            gnb = self.gnb_by_id.get(cred.gnb_id)
            if gnb is None or not gnb.verify_obu_credential(cred):
                self.metrics.failures.beacon_fail_reasons["invalid_ref_credential"] += 1
                return False, "invalid_ref_credential", None, 0.0

            expected = hmac_sha256_short(receiver.epoch_beacon_key, beacon.body(), length=16)
            if not hmac.compare_digest(expected, beacon.auth_tag):
                self.metrics.failures.beacon_fail_reasons["invalid_ref_mac"] += 1
                return False, "invalid_ref_mac", None, 0.0

        verify_ms = (time.perf_counter() - t0) * 1000.0
        if beacon.beacon_type == "FULL":
            self.metrics.phase3.full_beacon_verify_ms.append(verify_ms)
        else:
            self.metrics.phase3.ref_beacon_verify_ms.append(verify_ms)

        self.metrics.comm.beacon_rx_success_total += 1
        return True, None, cred, verify_ms

    def learn_neighbor(self, receiver: OBU, sender_pid: bytes, cred: OBUShortTermCredential, now_s: float, full_seen: bool) -> None:
        st = receiver.neighbor_cache.get(sender_pid, NeighborState())
        st.credential = cred
        st.last_seen_s = now_s
        if full_seen:
            st.last_full_seen_s = now_s
        receiver.neighbor_cache[sender_pid] = st
        receiver.known_neighbors.add(sender_pid)

    # ----------------------
    # Response / session setup
    # ----------------------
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
            pending.beacon_gen_ms
            + pending.beacon_verify_ms
            + pending.kem_encaps_ms
            + pending.recv_kdf_ms
            + pending.response_tx_ms
            + rx_ms
            + kem_dec_ms
            + send_kdf_ms
        )
        self.metrics.phase3.v2v_auth_e2e_ms.append(total_ms)
        self.metrics.comm.v2v_sessions_established += 1

        sender.pending_ephemeral.pop(response.eph_id, None)
        sender.pending_handshakes.pop((response.responder_pid, response.eph_id), None)
        return True

    # ----------------------
    # BSM generation / verification
    # ----------------------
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
        speed_mps = float(np.linalg.norm(sender.velocity))
        payload = {
            "position": [round(float(x), 3) for x in sender.position.tolist()],
            "velocity": [round(float(x), 3) for x in sender.velocity.tolist()],
            "timestamp_s": round(now_s, 3),
            "speed_mps": round(speed_mps, 3),
            "claimed_speed_mps": round(speed_mps, 3),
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

    # ----------------------
    # Phase 4: signing and revocation
    # ----------------------
    def create_report(self, reporter_obu: OBU, target_pid: bytes, evidence_items: List[LocalMisbehaviorEvidence], now_s: float) -> OBUReport:
        report_tbs = (
            reporter_obu.pid
            + target_pid
            + f"{now_s:.6f}".encode()
            + safe_json_dumps(
                [
                    {
                        "etype": ev.evidence_type.name,
                        "score": ev.score,
                        "details": ev.details,
                        "digest": ev.message_digest,
                    }
                    for ev in evidence_items
                ]
            ).encode()
        )
        sig = SIG.sign(reporter_obu.sk_obu_sig, report_tbs)
        reporter_obu.last_report_time_by_target[target_pid] = now_s
        return OBUReport(
            reporter_pid=reporter_obu.pid,
            target_pid=target_pid,
            evidence_items=evidence_items,
            ts_s=now_s,
            signature=sig,
        )

    def verify_obu_report(self, report: OBUReport, reporter_pub: bytes) -> bool:
        report_tbs = (
            report.reporter_pid
            + report.target_pid
            + f"{report.ts_s:.6f}".encode()
            + safe_json_dumps(
                [
                    {
                        "etype": ev.evidence_type.name,
                        "score": ev.score,
                        "details": ev.details,
                        "digest": ev.message_digest,
                    }
                    for ev in report.evidence_items
                ]
            ).encode()
        )
        return SIG.verify(reporter_pub, report_tbs, report.signature)

    def create_gnb_request(self, gnb: GNB, target_pid: bytes, reports: List[OBUReport], agg_score: float, now_s: float) -> GNBRequest:
        req_tbs = gnb.gnb_id.encode() + target_pid + f"{now_s:.6f}".encode() + f"{agg_score:.4f}".encode()
        sig = SIG.sign(gnb.sk_sig, req_tbs)
        return GNBRequest(
            gnb_id=gnb.gnb_id,
            target_pid=target_pid,
            reports=list(reports),
            aggregated_score=agg_score,
            td_s=now_s,
            signature=sig,
        )

    def verify_gnb_request(self, req: GNBRequest) -> bool:
        gnb = self.gnb_by_id.get(req.gnb_id)
        if gnb is None:
            return False
        req_tbs = req.gnb_id.encode() + req.target_pid + f"{req.td_s:.6f}".encode() + f"{req.aggregated_score:.4f}".encode()
        return SIG.verify(gnb.pk_sig, req_tbs, req.signature)

    def create_revocation_command(self, target_pid: bytes, now_s: float, expiry_s: float = REVOCATION_EXPIRY_S) -> RevocationCommand:
        cmd_tbs = b"REV" + target_pid + f"{now_s:.6f}".encode() + f"{expiry_s:.1f}".encode()
        sig = SIG.sign(self.etmu.sk_sig, cmd_tbs)
        return RevocationCommand(
            target_pid=target_pid,
            issued_at_s=now_s,
            expiry_s=now_s + expiry_s,
            reason="misbehavior_confirmed",
            signature=sig,
        )

    def verify_revocation_command(self, cmd: RevocationCommand) -> bool:
        cmd_tbs = b"REV" + cmd.target_pid + f"{cmd.issued_at_s:.6f}".encode() + f"{(cmd.expiry_s - cmd.issued_at_s):.1f}".encode()
        return SIG.verify(self.etmu.pk_sig, cmd_tbs, cmd.signature)

    def apply_revocation_to_all(self, cmd: RevocationCommand) -> None:
        if not self.verify_revocation_command(cmd):
            return

        self.phase4.revocation_commands_verified_total += 1
        entry = BlocklistEntry(
            pid=cmd.target_pid,
            reason=cmd.reason,
            issued_at_s=cmd.issued_at_s,
            expiry_s=cmd.expiry_s,
        )

        for gnb in self.gnbs:
            gnb.local_blocklist[cmd.target_pid] = entry
            self.phase4.local_blocklist_updates_total += 1

        for obu in self.obus:
            obu.local_blocklist[cmd.target_pid] = entry
            self.phase4.local_blocklist_updates_total += 1

    def is_revoked_for_obu(self, obu: OBU, pid: bytes, now_s: float) -> bool:
        entry = obu.local_blocklist.get(pid)
        return entry is not None and now_s <= entry.expiry_s

    # ----------------------
    # Phase 4 evidence and metrics helpers
    # ----------------------
    def is_locally_quarantined(self, obu: OBU, pid: bytes, now_s: float) -> bool:
        return now_s <= obu.local_quarantine_until.get(pid, -1e9)

    def apply_local_quarantine(self, obu: OBU, target_pid: bytes, now_s: float, findings: List[LocalMisbehaviorEvidence], duration_s: float = DEFAULT_LOCAL_QUARANTINE_S) -> bool:
        total_score = sum(ev.score for ev in findings)
        severe_types = {
            EvidenceType.POSITION_INCONSISTENT,
            EvidenceType.IMPOSSIBLE_SPEED,
            EvidenceType.IMPOSSIBLE_ACCELERATION,
            EvidenceType.SENSOR_CONFLICT,
            EvidenceType.COORDINATED_BURST,
            EvidenceType.FLOODING,
        }
        severe_count = sum(1 for ev in findings if ev.evidence_type in severe_types)
        repeated_count = len(obu.local_evidence_buffer.get(target_pid, []))

        hard_block_score = DEFAULT_MDS_HARD_BLOCK_SCORE
        repeated_trigger = 4
        local_duration = duration_s

        if self.scenario == ScenarioType.HIGHWAY:
            hard_block_score = 3.2
            repeated_trigger = 6
            local_duration = min(duration_s, 8.0)
        elif self.scenario == ScenarioType.RURAL:
            hard_block_score = 2.0
            repeated_trigger = 3
            local_duration = max(duration_s, 14.0)

        should_quarantine = (total_score >= hard_block_score and severe_count >= 2) or severe_count >= 3 or repeated_count >= repeated_trigger
        if not should_quarantine:
            return False
        last = obu.last_mds_action_time.get(target_pid, -1e9)
        if now_s - last < 1.0:
            return False
        obu.last_mds_action_time[target_pid] = now_s
        obu.local_quarantine_until[target_pid] = max(obu.local_quarantine_until.get(target_pid, -1e9), now_s + local_duration)
        return True

    def evidence_from_protocol_failure(self, reporter_obu: OBU, target_pid: bytes, now_s: float, reason: str, msg_obj: Any) -> Optional[LocalMisbehaviorEvidence]:
        mapping = {
            "stale_beacon": (EvidenceType.STALE_TIMESTAMP, 0.9),
            "expired_credential": (EvidenceType.INVALID_CREDENTIAL, 1.2),
            "invalid_gnb_signed_credential": (EvidenceType.INVALID_CREDENTIAL, 1.3),
            "invalid_obu_signature": (EvidenceType.INVALID_SIGNATURE, 1.3),
            "invalid_ref_mac": (EvidenceType.INVALID_MAC, 1.1),
            "wrong_target": (EvidenceType.WRONG_TARGET, 0.7),
            "no_session": (EvidenceType.NO_SESSION, 0.9),
            "stale_bsm": (EvidenceType.STALE_TIMESTAMP, 0.9),
            "old_or_replayed_seq": (EvidenceType.OLD_SEQUENCE, 1.0),
            "duplicate_seq": (EvidenceType.REPLAY_SEQUENCE, 1.0),
            "mac_mismatch": (EvidenceType.INVALID_MAC, 1.2),
        }
        if reason not in mapping:
            return None
        etype, score = mapping[reason]
        payload = {"reason": reason, "msg_type": type(msg_obj).__name__, "ts_s": now_s}
        return LocalMisbehaviorEvidence(
            reporter_pid=reporter_obu.pid,
            target_pid=target_pid,
            ts_s=now_s,
            evidence_type=etype,
            score=score,
            details=payload,
            message_digest=evidence_digest(payload),
        )

    def should_accept_evidence(self, reporter_obu: OBU, ev: LocalMisbehaviorEvidence, now_s: float, cooldown_s: float = EVIDENCE_DEDUP_COOLDOWN_S) -> bool:
        key = (ev.target_pid, ev.evidence_type.name, ev.message_digest)
        last = reporter_obu.recent_evidence_keys.get(key, -1e9)
        if now_s - last < cooldown_s:
            return False
        reporter_obu.recent_evidence_keys[key] = now_s
        return True

    def should_issue_report(self, reporter_obu: OBU, target_pid: bytes, evidence_items: List[LocalMisbehaviorEvidence], now_s: float) -> bool:
        if not evidence_items:
            return False
        total_score = sum(ev.score for ev in evidence_items)
        severe_types = {
            EvidenceType.POSITION_INCONSISTENT,
            EvidenceType.IMPOSSIBLE_SPEED,
            EvidenceType.IMPOSSIBLE_ACCELERATION,
            EvidenceType.SENSOR_CONFLICT,
            EvidenceType.COORDINATED_BURST,
            EvidenceType.FLOODING,
        }
        severe_count = sum(1 for ev in evidence_items if ev.evidence_type in severe_types)
        if total_score < 1.5 and severe_count < 2:
            return False
        last = reporter_obu.last_report_time_by_target.get(target_pid, -1e9)
        if now_s - last < reporter_obu.report_cooldown_s:
            return False
        return True

    def push_local_evidence(self, reporter_obu: OBU, target_pid: bytes, new_items: List[LocalMisbehaviorEvidence], now_s: float) -> None:
        if not new_items:
            return

        filtered: List[LocalMisbehaviorEvidence] = []
        for ev in new_items:
            if self.should_accept_evidence(reporter_obu, ev, now_s):
                filtered.append(ev)

        if not filtered:
            return

        self.phase4.local_alerts_total += 1
        for ev in filtered:
            self.phase4.evidence_by_type[ev.evidence_type.name] += 1
            reporter_obu.local_evidence_buffer[target_pid].append(ev)

        if not self.should_issue_report(reporter_obu, target_pid, reporter_obu.local_evidence_buffer[target_pid], now_s):
            return

        evidence_items = list(reporter_obu.local_evidence_buffer[target_pid])
        report = self.create_report(reporter_obu, target_pid, evidence_items, now_s)
        self.phase4.reports_created_total += 1
        self.phase4.reports_sent_to_gnb_total += 1

        serving_gnb = self.gnb_by_id.get(reporter_obu.serving_gnb_id)
        if serving_gnb is None:
            return

        if not self.verify_obu_report(report, reporter_obu.pk_obu_sig):
            return

        self.phase4.reports_verified_by_gnb_total += 1
        serving_gnb.pending_reports_by_target[target_pid].append(report)

        ok, agg_score = self.gnb_aggregator.correlate(serving_gnb.pending_reports_by_target[target_pid], now_s)
        if not ok:
            return

        last_escal = serving_gnb.last_escalation_time_by_target.get(target_pid, -1e9)
        if now_s - last_escal < REPORT_ESCALATION_COOLDOWN_S:
            return

        if now_s < self.active_revocations_until.get(target_pid, -1e9):
            return

        req = self.create_gnb_request(serving_gnb, target_pid, serving_gnb.pending_reports_by_target[target_pid], agg_score, now_s)
        serving_gnb.last_escalation_time_by_target[target_pid] = now_s
        self.phase4.gnb_requests_created_total += 1

        if not self.verify_gnb_request(req):
            return

        self.phase4.gnb_requests_verified_by_etmu_total += 1
        cmd = self.create_revocation_command(target_pid, now_s)
        self.phase4.revocation_commands_issued_total += 1
        self.active_revocations_until[target_pid] = cmd.expiry_s
        self.apply_revocation_to_all(cmd)

        reporter_obu.local_evidence_buffer[target_pid].clear()

    def remember_peer_message(self, receiver_obu: OBU, msg_obj: BSMMessage, now_s: float) -> None:
        sender_pid = msg_obj.sender_pid
        payload = dict(msg_obj.payload)
        pos = payload.get("position")
        vel = payload.get("velocity")
        speed_mps = payload.get("speed_mps")
        if speed_mps is None and isinstance(vel, list) and len(vel) >= 2:
            speed_mps = float(np.linalg.norm(np.array(vel)))
        claimed_speed = payload.get("claimed_speed_mps", speed_mps)
        rec = {
            "msg_type": "BSM",
            "seq": msg_obj.seq,
            "ts_s": float(payload.get("timestamp_s", now_s)),
            "position": pos,
            "speed_mps": speed_mps,
            "claimed_speed_mps": claimed_speed,
        }
        receiver_obu.recent_peer_messages[sender_pid].append(rec)

    def register_attack_attempts(self, events: List[AttackEvent]) -> None:
        seen = set()
        for ev in events:
            if ev.event_id in seen:
                continue
            seen.add(ev.event_id)
            self.phase4.attempts_by_attack[ev.attack_type.name] += 1

    def _increment_once(self, seen_set: Set[str], counter: Dict[str, int], ev: AttackEvent) -> bool:
        if ev.event_id in seen_set:
            return False
        seen_set.add(ev.event_id)
        counter[ev.attack_type.name] += 1
        return True

    def _decrement_if_present(self, counter: Dict[str, int], attack_name: str) -> None:
        if counter.get(attack_name, 0) > 0:
            counter[attack_name] -= 1
            if counter[attack_name] <= 0:
                counter.pop(attack_name, None)

    def mark_event_protocol_detected(self, ev: AttackEvent, now_s: float) -> None:
        added = self._increment_once(self.protocol_detected_event_ids, self.phase4.protocol_detected_events_by_attack, ev)
        if added:
            self._increment_once(self.detected_event_ids_union, self.phase4.detected_events_by_attack, ev)
            self.phase4.time_to_detect_ms.append(max(0.0, (now_s - ev.start_s) * 1000.0))

    def mark_event_mds_detected(self, ev: AttackEvent, now_s: float) -> None:
        added = self._increment_once(self.mds_detected_event_ids, self.phase4.mds_detected_events_by_attack, ev)
        if added:
            already_seen = ev.event_id in self.detected_event_ids_union
            self._increment_once(self.detected_event_ids_union, self.phase4.detected_events_by_attack, ev)
            if not already_seen:
                self.phase4.time_to_detect_ms.append(max(0.0, (now_s - ev.start_s) * 1000.0))

    def mark_event_prevented(self, ev: AttackEvent, now_s: float) -> None:
        added = self._increment_once(self.prevented_event_ids, self.phase4.prevented_events_by_attack, ev)
        if not added:
            return
        prev_status = self.event_final_status.get(ev.event_id)
        if prev_status == "successful":
            self._decrement_if_present(self.phase4.successful_events_by_attack, ev.attack_type.name)
            self.successful_event_ids.discard(ev.event_id)
        self.event_final_status[ev.event_id] = "prevented"

    def mark_event_successful(self, ev: AttackEvent) -> None:
        if self.event_final_status.get(ev.event_id) == "prevented":
            return
        added = self._increment_once(self.successful_event_ids, self.phase4.successful_events_by_attack, ev)
        if added:
            self.event_final_status[ev.event_id] = "successful"

    def mark_packet_protocol_detected(self, packet: PacketInstance, ev: AttackEvent, now_s: float) -> None:
        key = (packet.packet_id, ev.event_id)
        if key in self.packet_detected_keys:
            return
        self.packet_detected_keys.add(key)
        self.phase4.malicious_packets_detected_by_attack[ev.attack_type.name] += 1
        self.mark_event_protocol_detected(ev, now_s)

    def mark_packet_mds_detected(self, packet: PacketInstance, ev: AttackEvent, now_s: float) -> None:
        key = (packet.packet_id, ev.event_id)
        if key in self.packet_detected_keys:
            return
        self.packet_detected_keys.add(key)
        self.phase4.malicious_packets_detected_by_attack[ev.attack_type.name] += 1
        self.mark_event_mds_detected(ev, now_s)

    def should_count_as_protocol_detection(self, ev: AttackEvent, reason: Optional[str]) -> bool:
        if reason is None:
            return False
        replay_reasons = {"old_or_replayed_seq", "duplicate_seq", "stale_bsm"}
        identity_reasons = {"no_session", "wrong_target", "revoked_sender"}
        integrity_reasons = {"mac_mismatch", "invalid_ref_mac", "invalid_obu_signature", "invalid_gnb_signed_credential", "expired_credential"}
        flood_reasons = {"channel_drop_bsm"}

        if ev.attack_type == AttackType.REPLAY:
            return reason in replay_reasons
        if ev.attack_type in {AttackType.IMPERSONATION, AttackType.SYBIL}:
            return reason in identity_reasons or reason in integrity_reasons
        if ev.attack_type == AttackType.MITM:
            return reason in integrity_reasons or reason in replay_reasons or reason in {"stale_bsm"}
        if ev.attack_type in {AttackType.TAMPERING, AttackType.MALWARE}:
            # Message-structure checks are weak here; most detection should come from MDS.
            return reason in integrity_reasons
        if ev.attack_type in {AttackType.COORDINATED_BURST, AttackType.DOS}:
            return reason in flood_reasons or reason in replay_reasons
        return False

    def mark_packet_blocked(self, packet: PacketInstance, now_s: float, reason: Optional[str] = None) -> None:
        packet.accepted = False
        packet.failure_reason = reason
        if not packet.malicious:
            return
        for ev in packet.attack_events:
            if self.should_count_as_protocol_detection(ev, reason):
                self.mark_packet_protocol_detected(packet, ev, now_s)
            self.phase4.malicious_packets_blocked_by_attack[ev.attack_type.name] += 1
            self.mark_event_prevented(ev, now_s)

    def mark_packet_accepted(self, packet: PacketInstance) -> None:
        packet.accepted = True
        if not packet.malicious:
            return
        for ev in packet.attack_events:
            self.phase4.malicious_packets_accepted_by_attack[ev.attack_type.name] += 1
            self.mark_event_successful(ev)

    def build_packet_instance(
        self,
        sender: OBU,
        receiver: OBU,
        bsm: BSMMessage,
        now_s: float,
        msg_events: List[AttackEvent],
    ) -> PacketInstance:
        base = f"{sender.name}|{receiver.name}|{bsm.sender_pid.hex()}|{bsm.target_pid.hex()}|{bsm.seq}|{bsm.sender_ts_ms}|{safe_json_dumps(bsm.payload)}"
        packet_id = hashlib.sha256(base.encode()).hexdigest()[:24]
        return PacketInstance(
            packet_id=packet_id,
            sender_name=sender.name,
            receiver_name=receiver.name,
            sender_pid=bsm.sender_pid,
            receiver_pid=bsm.target_pid,
            msg_type="BSM",
            sim_time_s=now_s,
            malicious=bool(msg_events),
            attack_events=list(msg_events),
        )

    # ----------------------
    # Run
    # ----------------------
    # ----------------------
    # Run
    # ----------------------
    def run(self) -> Tuple[ProtocolMetrics, Phase4Metrics]:
        if self.make_plots:
            plot_topology(self.obus, self.gnbs, self.scenario, self.cfg, "start", self.run_idx, out_dir=PLOTS_DIR, show_v2v_links=True)

        self.bootstrap()

        sim_now = 0.0
        step_idx = 0
        mid_done = False

        while sim_now < self.sim_time_s:
            self.current_sim_time_s = sim_now
            self.mobility.step(DEFAULT_DT_S)
            self.pending_responses.clear()

            if step_idx % TRAJ_SAMPLE_EVERY_STEPS == 0:
                for o in self.obus:
                    o.trajectory.append((float(o.position[0]), float(o.position[1])))

            if self.make_plots and (not mid_done) and sim_now >= self.sim_time_s / 2.0:
                plot_topology(self.obus, self.gnbs, self.scenario, self.cfg, "mid", self.run_idx, out_dir=PLOTS_DIR, show_v2v_links=True)
                mid_done = True

            for obu in self.obus:
                obu.prune_neighbors(sim_now)

            # ------------------------------------------------
            # Conditional beaconing
            # ------------------------------------------------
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
                    self.phase4.legit_beacon_tx_total += 1

                    sender_pid = beacon.sender_pid
                    if self.is_revoked_for_obu(receiver, sender_pid, sim_now):
                        continue

                    if not self.channel_deliver(sender, receiver, "beacon"):
                        self.metrics.failures.channel_drop_reasons["channel_drop_beacon"] += 1
                        continue

                    ok, reason, cred, verify_ms = self.verify_beacon(receiver, beacon, sim_now)
                    if not ok:
                        ev = self.evidence_from_protocol_failure(receiver, sender_pid, sim_now, reason or "invalid_beacon", beacon)
                        if ev:
                            self.push_local_evidence(receiver, sender_pid, [ev], sim_now)
                        continue

                    self.phase4.legit_beacon_rx_success_total += 1
                    any_verified = True
                    self.learn_neighbor(receiver, sender_pid, cred, sim_now, full_seen=(beacon.beacon_type == "FULL"))

                    if beacon.beacon_type == "FULL":
                        response = self.maybe_create_response(sender, receiver, beacon, beacon_gen_ms, verify_ms, sim_now)
                        if response is not None:
                            self.pending_responses.append((sender, receiver, response))

                if any_verified:
                    self.metrics.comm.beacon_tx_success_any += 1

            # ------------------------------------------------
            # Responses
            # ------------------------------------------------
            delivered_responses = []
            for sender, receiver, response in self.pending_responses:
                if self.channel_deliver(receiver, sender, "response"):
                    delivered_responses.append((sender, response))
                else:
                    self.metrics.failures.channel_drop_reasons["channel_drop_response"] += 1

            for sender, response in delivered_responses:
                self.process_response(sender, response, sim_now)

            # ------------------------------------------------
            # BSM under attacks + MDS
            # ------------------------------------------------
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
                clean_bsm = self.make_bsm(sender, receiver.pid, sim_now)

                outgoing_bsmlist: List[Tuple[BSMMessage, List[AttackEvent]]] = [(clean_bsm, [])]
                triggered_events: List[AttackEvent] = []

                if self.enable_attacks and sender.is_malicious:
                    outgoing_bsmlist, triggered_events = self.attack_manager.maybe_mutate_bsm(sender, receiver, clean_bsm, sim_now)
                    if triggered_events:
                        self.register_attack_attempts(triggered_events)
                        for ev in triggered_events:
                            if ev.attack_type == AttackType.EAVESDROPPING:
                                self.eaves_attempted_ids.add(ev.event_id)

                for bsm, msg_events in outgoing_bsmlist:
                    sender_pid = bsm.sender_pid
                    is_malicious_packet = len(msg_events) > 0

                    if is_malicious_packet:
                        self.phase4.malicious_bsm_tx_total += 1
                        for ev in msg_events:
                            self.phase4.malicious_packets_injected_by_attack[ev.attack_type.name] += 1
                    else:
                        self.phase4.legit_bsm_tx_total += 1

                    if self.is_revoked_for_obu(receiver, sender_pid, sim_now):
                        packet = self.build_packet_instance(sender, receiver, bsm, sim_now, msg_events)
                        self.mark_packet_blocked(packet, sim_now, "revoked_sender")

                        last_drop = receiver.last_revoked_drop_time.get(sender_pid, -1e9)
                        if sim_now - last_drop >= REVOKED_DROP_COOLDOWN_S:
                            receiver.last_revoked_drop_time[sender_pid] = sim_now
                        continue

                    if self.is_locally_quarantined(receiver, sender_pid, sim_now):
                        packet = self.build_packet_instance(sender, receiver, bsm, sim_now, msg_events)
                        self.mark_packet_blocked(packet, sim_now, "local_quarantine")
                        continue

                    if not self.channel_deliver(sender, receiver, "bsm"):
                        self.metrics.failures.channel_drop_reasons["channel_drop_bsm"] += 1
                        if is_malicious_packet:
                            packet = self.build_packet_instance(sender, receiver, bsm, sim_now, msg_events)
                            self.mark_packet_blocked(packet, sim_now, "channel_drop_bsm")
                        for ev in self.attack_manager.events:
                            if ev.attack_type == AttackType.JAMMING and ev.active and ev.start_s <= sim_now <= ev.end_s:
                                jammer = next((o for o in self.obus if o.name == ev.attacker_name), None)
                                if jammer is not None:
                                    jam_radius = 320.0 if self.scenario == ScenarioType.HIGHWAY else 260.0
                                    if np_dist(sender.position, jammer.position) <= jam_radius or np_dist(receiver.position, jammer.position) <= jam_radius:
                                        if ev.event_id not in self.jamming_success_ids:
                                            self.jamming_success_ids.add(ev.event_id)
                                            self.mark_event_successful(ev)
                        continue

                    packet = self.build_packet_instance(sender, receiver, bsm, sim_now, msg_events)
                    ok, reason = self.verify_bsm(receiver, bsm, sim_now)

                    if ok:
                        self.metrics.comm.bsm_tx_success += 1
                        self.metrics.phase3.bsm_processing_e2e_ms.append(
                            self.metrics.phase3.bsm_mac_gen_ms[-1] + self.metrics.phase3.bsm_mac_verify_ms[-1]
                        )

                        if not is_malicious_packet:
                            self.phase4.legit_bsm_rx_success_total += 1

                        self.remember_peer_message(receiver, bsm, sim_now)
                        recent = list(receiver.recent_peer_messages[bsm.sender_pid])
                        findings = self.local_mds.analyze_recent(receiver, bsm.sender_pid, recent, sim_now)

                        quarantined = False
                        if findings:
                            if is_malicious_packet:
                                for ev in msg_events:
                                    self.mark_packet_mds_detected(packet, ev, sim_now)
                            self.push_local_evidence(receiver, bsm.sender_pid, findings, sim_now)
                            quarantined = self.apply_local_quarantine(receiver, bsm.sender_pid, sim_now, findings)
                            if quarantined and is_malicious_packet:
                                for ev in msg_events:
                                    self.mark_event_prevented(ev, sim_now)

                        if is_malicious_packet:
                            # Count as accepted only if the malicious packet passed all immediate checks
                            # and did not trigger local behavioral findings that resulted in suppression.
                            if not findings and not quarantined:
                                self.phase4.malicious_bsm_rx_success_total += 1
                                self.mark_packet_accepted(packet)
                        
                    else:
                        if is_malicious_packet:
                            self.mark_packet_blocked(packet, sim_now, reason)

                        ev_item = self.evidence_from_protocol_failure(receiver, sender_pid, sim_now, reason or "unknown", bsm)
                        if ev_item:
                            self.push_local_evidence(receiver, sender_pid, [ev_item], sim_now)

                if sender.is_malicious:
                    self.attack_manager.record_last_bsm(sender.name, receiver.name, clean_bsm)

            sim_now += DEFAULT_DT_S
            step_idx += 1

        if self.make_plots:
            plot_topology(self.obus, self.gnbs, self.scenario, self.cfg, "final", self.run_idx, out_dir=PLOTS_DIR, show_v2v_links=True)
            plot_mobility_snapshot(self.obus, self.scenario, self.cfg, self.run_idx, out_dir=PLOTS_DIR)

        return self.metrics, self.phase4


# ============================================================
# Flattening / averaging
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

        "phase1_gnb_init_e2e_ms": mean_or_zero(metrics.phase1.gnb_init_e2e_ms),
        "phase2_v2i_auth_e2e_ms": mean_or_zero(metrics.phase2.v2i_auth_e2e_ms),
        "phase3_v2v_auth_e2e_ms": mean_or_zero(metrics.phase3.v2v_auth_e2e_ms),
        "phase3_bsm_processing_e2e_ms": mean_or_zero(metrics.phase3.bsm_processing_e2e_ms),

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

        "beacon_fail_reasons": safe_json_dumps(dict(metrics.failures.beacon_fail_reasons)),
        "bsm_fail_reasons": safe_json_dumps(dict(metrics.failures.bsm_fail_reasons)),
        "channel_drop_reasons": safe_json_dumps(dict(metrics.failures.channel_drop_reasons)),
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

    avg["beacon_fail_reasons"] = safe_json_dumps(dict(beacon_fail_agg))
    avg["bsm_fail_reasons"] = safe_json_dumps(dict(bsm_fail_agg))
    avg["channel_drop_reasons"] = safe_json_dumps(dict(channel_drop_agg))
    return avg


def flatten_phase4_row(
    sim: QAuth5GPhase4AttackSimulator,
    metrics: ProtocolMetrics,
    phase4: Phase4Metrics,
    runtime_s: float,
    run_idx: int,
) -> Dict[str, Any]:
    row = flatten_metrics(metrics, sim.scenario, sim.sim_time_s, runtime_s, run_idx)

    legit_beacon_pdr = 100.0 * phase4.legit_beacon_rx_success_total / max(1, phase4.legit_beacon_tx_total)
    malicious_beacon_accept_rate = 100.0 * phase4.malicious_beacon_rx_success_total / max(1, phase4.malicious_beacon_tx_total)
    legit_bsm_pdr = 100.0 * phase4.legit_bsm_rx_success_total / max(1, phase4.legit_bsm_tx_total)
    malicious_bsm_accept_rate = 100.0 * phase4.malicious_bsm_rx_success_total / max(1, phase4.malicious_bsm_tx_total)

    row.update({
        "phase4_local_alerts_total": phase4.local_alerts_total,
        "phase4_reports_created_total": phase4.reports_created_total,
        "phase4_reports_sent_to_gnb_total": phase4.reports_sent_to_gnb_total,
        "phase4_reports_verified_by_gnb_total": phase4.reports_verified_by_gnb_total,
        "phase4_gnb_requests_created_total": phase4.gnb_requests_created_total,
        "phase4_gnb_requests_verified_by_etmu_total": phase4.gnb_requests_verified_by_etmu_total,
        "phase4_revocation_commands_issued_total": phase4.revocation_commands_issued_total,
        "phase4_revocation_commands_verified_total": phase4.revocation_commands_verified_total,
        "phase4_local_blocklist_updates_total": phase4.local_blocklist_updates_total,

        "phase4_attempts_by_attack": safe_json_dumps(dict(phase4.attempts_by_attack)),
        "phase4_protocol_detected_events_by_attack": safe_json_dumps(dict(phase4.protocol_detected_events_by_attack)),
        "phase4_mds_detected_events_by_attack": safe_json_dumps(dict(phase4.mds_detected_events_by_attack)),
        "phase4_detected_events_by_attack": safe_json_dumps(dict(phase4.detected_events_by_attack)),
        "phase4_prevented_events_by_attack": safe_json_dumps(dict(phase4.prevented_events_by_attack)),
        "phase4_successful_events_by_attack": safe_json_dumps(dict(phase4.successful_events_by_attack)),

        "phase4_malicious_packets_injected_by_attack": safe_json_dumps(dict(phase4.malicious_packets_injected_by_attack)),
        "phase4_malicious_packets_detected_by_attack": safe_json_dumps(dict(phase4.malicious_packets_detected_by_attack)),
        "phase4_malicious_packets_blocked_by_attack": safe_json_dumps(dict(phase4.malicious_packets_blocked_by_attack)),
        "phase4_malicious_packets_accepted_by_attack": safe_json_dumps(dict(phase4.malicious_packets_accepted_by_attack)),
        "phase4_packet_detection_rate_percent_by_attack": safe_json_dumps(compute_attack_packet_rates(
            dict(phase4.malicious_packets_injected_by_attack),
            dict(phase4.malicious_packets_detected_by_attack),
            dict(phase4.malicious_packets_blocked_by_attack),
            dict(phase4.malicious_packets_accepted_by_attack),
        )["detection_rate_percent"]),
        "phase4_packet_prevention_rate_percent_by_attack": safe_json_dumps(compute_attack_packet_rates(
            dict(phase4.malicious_packets_injected_by_attack),
            dict(phase4.malicious_packets_detected_by_attack),
            dict(phase4.malicious_packets_blocked_by_attack),
            dict(phase4.malicious_packets_accepted_by_attack),
        )["prevention_rate_percent"]),
        "phase4_packet_success_rate_percent_by_attack": safe_json_dumps(compute_attack_packet_rates(
            dict(phase4.malicious_packets_injected_by_attack),
            dict(phase4.malicious_packets_detected_by_attack),
            dict(phase4.malicious_packets_blocked_by_attack),
            dict(phase4.malicious_packets_accepted_by_attack),
        )["success_rate_percent"]),
        "phase4_channel_attack_summary": safe_json_dumps({
            "JAMMING_attempts": int(phase4.attempts_by_attack.get("JAMMING", 0)),
            "JAMMING_successful_events": int(phase4.successful_events_by_attack.get("JAMMING", 0)),
            "EAVESDROPPING_attempts": int(phase4.attempts_by_attack.get("EAVESDROPPING", 0)),
        }),
        "phase4_evidence_by_type": safe_json_dumps(dict(phase4.evidence_by_type)),

        "phase4_false_positive_total": phase4.false_positive_total,
        "phase4_false_negative_total": phase4.false_negative_total,
        "phase4_avg_time_to_detect_ms": mean_or_zero(phase4.time_to_detect_ms),
        "phase4_avg_time_to_revoke_ms": mean_or_zero(phase4.time_to_revoke_ms),

        "phase4_legit_beacon_tx_total": phase4.legit_beacon_tx_total,
        "phase4_legit_beacon_rx_success_total": phase4.legit_beacon_rx_success_total,
        "phase4_malicious_beacon_tx_total": phase4.malicious_beacon_tx_total,
        "phase4_malicious_beacon_rx_success_total": phase4.malicious_beacon_rx_success_total,
        "phase4_legit_beacon_pdr_percent": legit_beacon_pdr,
        "phase4_malicious_beacon_accept_rate_percent": malicious_beacon_accept_rate,

        "phase4_legit_bsm_tx_total": phase4.legit_bsm_tx_total,
        "phase4_legit_bsm_rx_success_total": phase4.legit_bsm_rx_success_total,
        "phase4_malicious_bsm_tx_total": phase4.malicious_bsm_tx_total,
        "phase4_malicious_bsm_rx_success_total": phase4.malicious_bsm_rx_success_total,
        "phase4_legit_bsm_pdr_percent": legit_bsm_pdr,
        "phase4_malicious_bsm_accept_rate_percent": malicious_bsm_accept_rate,
    })
    return row


def compute_attack_packet_rates(injected: Dict[str, int], detected: Dict[str, int], blocked: Dict[str, int], accepted: Dict[str, int]) -> Dict[str, Dict[str, float]]:
    keys = sorted(set(injected) | set(detected) | set(blocked) | set(accepted))
    detection_rate = {}
    prevention_rate = {}
    success_rate = {}
    for k in keys:
        den = max(1, int(injected.get(k, 0)))
        detection_rate[k] = round(100.0 * int(detected.get(k, 0)) / den, 2)
        prevention_rate[k] = round(100.0 * int(blocked.get(k, 0)) / den, 2)
        success_rate[k] = round(100.0 * int(accepted.get(k, 0)) / den, 2)
    return {
        "detection_rate_percent": detection_rate,
        "prevention_rate_percent": prevention_rate,
        "success_rate_percent": success_rate,
    }


def average_phase4_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    avg = average_rows(rows)

    fields = [
        "phase4_attempts_by_attack",
        "phase4_protocol_detected_events_by_attack",
        "phase4_mds_detected_events_by_attack",
        "phase4_detected_events_by_attack",
        "phase4_prevented_events_by_attack",
        "phase4_successful_events_by_attack",
        "phase4_malicious_packets_injected_by_attack",
        "phase4_malicious_packets_detected_by_attack",
        "phase4_malicious_packets_blocked_by_attack",
        "phase4_malicious_packets_accepted_by_attack",
        "phase4_evidence_by_type",
        "phase4_channel_attack_summary",
    ]

    accumulators = {f: defaultdict(int) for f in fields}

    for row in rows:
        for field_name in fields:
            for k, v in json.loads(row[field_name]).items():
                accumulators[field_name][k] += int(v)

    for field_name in fields:
        avg[field_name] = safe_json_dumps(dict(accumulators[field_name]))

    packet_rates = compute_attack_packet_rates(
        dict(accumulators["phase4_malicious_packets_injected_by_attack"]),
        dict(accumulators["phase4_malicious_packets_detected_by_attack"]),
        dict(accumulators["phase4_malicious_packets_blocked_by_attack"]),
        dict(accumulators["phase4_malicious_packets_accepted_by_attack"]),
    )
    avg["phase4_packet_detection_rate_percent_by_attack"] = safe_json_dumps(packet_rates["detection_rate_percent"])
    avg["phase4_packet_prevention_rate_percent_by_attack"] = safe_json_dumps(packet_rates["prevention_rate_percent"])
    avg["phase4_packet_success_rate_percent_by_attack"] = safe_json_dumps(packet_rates["success_rate_percent"])

    return avg


# ============================================================
# Save helpers
# ============================================================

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


# ============================================================
# Runner
# ============================================================

class ExperimentRunnerV2:
    def __init__(self, sim_time_s: float = DEFAULT_SIM_TIME_S, runs_per_scenario: int = DEFAULT_RUNS_PER_SCENARIO):
        self.sim_time_s = sim_time_s
        self.runs_per_scenario = runs_per_scenario

    def run_all(self) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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

            for run_idx in range(1, self.runs_per_scenario + 1):
                seed_val = RNG_SEED + (1000 * list(ScenarioType).index(scenario)) + run_idx
                random.seed(seed_val)
                np.random.seed(seed_val)

                sim = QAuth5GPhase4AttackSimulator(
                    scenario=scenario,
                    sim_time_s=self.sim_time_s,
                    run_idx=run_idx,
                    make_plots=(run_idx == 1),
                    enable_attacks=True,
                )

                t0 = time.perf_counter()
                metrics, phase4 = sim.run()
                runtime_s = time.perf_counter() - t0

                row = flatten_phase4_row(sim, metrics, phase4, runtime_s, run_idx)
                scenario_rows.append(row)
                all_run_rows.append(row)

                print("=" * 120)
                print(f"Scenario: {row['scenario']} | Run {run_idx} | Runtime={runtime_s:.2f} s")
                print(
                    f"Reports={row['phase4_reports_created_total']} | "
                    f"gNB req={row['phase4_gnb_requests_created_total']} | "
                    f"revocations={row['phase4_revocation_commands_issued_total']}"
                )
                print(f"Attempts: {row['phase4_attempts_by_attack']}")
                print(f"Protocol-detected events: {row['phase4_protocol_detected_events_by_attack']}")
                print(f"MDS-detected events: {row['phase4_mds_detected_events_by_attack']}")
                print(f"Detected events (unique protocol/MDS union): {row['phase4_detected_events_by_attack']}")
                print(f"Prevented events: {row['phase4_prevented_events_by_attack']}")
                print(f"Successful events: {row['phase4_successful_events_by_attack']}")
                print(f"Evidence: {row['phase4_evidence_by_type']}")
                print(f"Packet detection rates: {row['phase4_packet_detection_rate_percent_by_attack']}")
                print(f"Packet prevention rates: {row['phase4_packet_prevention_rate_percent_by_attack']}")
                print(f"Packet success rates: {row['phase4_packet_success_rate_percent_by_attack']}")
                print(f"Channel/passive summary: {row['phase4_channel_attack_summary']}")
                print(
                    f"Legit Beacon PDR={row['phase4_legit_beacon_pdr_percent']:.2f}% | "
                    f"Legit BSM PDR={row['phase4_legit_bsm_pdr_percent']:.2f}% | "
                    f"Malicious BSM accept={row['phase4_malicious_bsm_accept_rate_percent']:.2f}%"
                )

            avg_row = average_phase4_rows(scenario_rows)
            all_avg_rows.append(avg_row)

            print("\n" + "#" * 120)
            print(f"3-RUN AGGREGATE SUMMARY | Scenario: {avg_row['scenario']} | Runs: {int(avg_row['runs'])}")
            print(f"Attempts: {avg_row['phase4_attempts_by_attack']}")
            print(f"Protocol-detected events: {avg_row['phase4_protocol_detected_events_by_attack']}")
            print(f"MDS-detected events: {avg_row['phase4_mds_detected_events_by_attack']}")
            print(f"Detected events (unique protocol/MDS union): {avg_row['phase4_detected_events_by_attack']}")
            print(f"Prevented events: {avg_row['phase4_prevented_events_by_attack']}")
            print(f"Successful events: {avg_row['phase4_successful_events_by_attack']}")
            print(f"Evidence: {avg_row['phase4_evidence_by_type']}")
            print(f"Packet detection rates: {avg_row['phase4_packet_detection_rate_percent_by_attack']}")
            print(f"Packet prevention rates: {avg_row['phase4_packet_prevention_rate_percent_by_attack']}")
            print(f"Packet success rates: {avg_row['phase4_packet_success_rate_percent_by_attack']}")
            print(f"Channel/passive summary: {avg_row['phase4_channel_attack_summary']}")
            print(
                f"Aggregate legit Beacon PDR={avg_row['phase4_legit_beacon_pdr_percent']:.2f}% | "
                f"Avg legit BSM PDR={avg_row['phase4_legit_bsm_pdr_percent']:.2f}% | "
                f"Avg malicious BSM accept={avg_row['phase4_malicious_bsm_accept_rate_percent']:.2f}%"
            )
            print("#" * 120)

        return all_run_rows, all_avg_rows


# ============================================================
# Main
# ============================================================

def main() -> None:
    runner = ExperimentRunnerV2(sim_time_s=DEFAULT_SIM_TIME_S, runs_per_scenario=3)
    run_rows, avg_rows = runner.run_all()

    save_rows_csv(run_rows, os.path.join(RESULTS_DIR, "qauth5g_v2_refined_runs.csv"))
    save_rows_json(run_rows, os.path.join(RESULTS_DIR, "qauth5g_v2_refined_runs.json"))
    save_rows_csv(avg_rows, os.path.join(RESULTS_DIR, "qauth5g_v2_refined_averages.csv"))
    save_rows_json(avg_rows, os.path.join(RESULTS_DIR, "qauth5g_v2_refined_averages.json"))

    print("\nSaved:")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_v2_refined_runs.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_v2_refined_runs.json')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_v2_refined_averages.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_v2_refined_averages.json')}")
    print(f"  plots in {PLOTS_DIR}/")


if __name__ == "__main__":
    main()