#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import time
import json
import random
import copy
from collections import defaultdict, Counter
from typing import Any, Dict, List, Tuple

import numpy as np

import qauth5g_attack_revision as base

RESULTS_DIR = "results_phase4_extra_attacks_v3"
os.makedirs(RESULTS_DIR, exist_ok=True)


def event_label(ev: base.AttackEvent) -> str:
    md = getattr(ev, "metadata", {}) or {}
    if "report_label" in md:
        return str(md["report_label"])
    at = getattr(ev, "attack_type", None)
    return at.name if hasattr(at, "name") else str(at)


class MITMAttackManager:
    def __init__(self, probability: float = 0.14):
        self.probability = probability
        self.events: List[base.AttackEvent] = []
        self.history: Dict[Tuple[str, str], List[Any]] = defaultdict(list)

    def schedule_default_events(self, obus, sim_time_s, scenario=None):
        if not obus:
            return
        frac = 0.08 if scenario != base.ScenarioType.TEST_SMALL else 0.12
        num = max(1, int(frac * len(obus)))
        attackers = random.sample(obus, min(num, len(obus)))
        for idx, attacker in enumerate(attackers):
            start_s = random.uniform(20.0, sim_time_s * 0.40)
            end_s = min(sim_time_s, start_s + random.uniform(25.0, 70.0))
            self.events.append(base.AttackEvent(
                event_id=f"MITM:{attacker.name}:{idx}:{int(start_s * 1000)}",
                attack_type=base.AttackType.MITM,
                attacker_name=attacker.name,
                target_name=None,
                start_s=start_s,
                end_s=end_s,
                probability=self.probability,
                metadata={"report_label": "MITM", "mode": random.choice(["alter", "delay_replay"])},
            ))

    def active_events_for(self, attacker_name: str, now_s: float):
        return [e for e in self.events if e.active and e.attacker_name == attacker_name and e.start_s <= now_s <= e.end_s]

    def record_last_bsm(self, sender_name: str, target_name: str, bsm_obj: Any):
        key = (sender_name, target_name)
        lst = self.history[key]
        lst.append(copy.deepcopy(bsm_obj))
        if len(lst) > 8:
            del lst[0]

    def _older(self, sender_name: str, target_name: str, current_seq: int):
        lst = self.history.get((sender_name, target_name), [])
        older = [pkt for pkt in lst if getattr(pkt, "seq", 0) < current_seq]
        return copy.deepcopy(older[-1]) if older else None

    def maybe_mutate_bsm(self, sender, receiver, bsm_obj, now_s: float):
        outgoing = [(bsm_obj, [])]
        triggered = []
        for ev in self.active_events_for(sender.name, now_s):
            if random.random() > ev.probability:
                continue

            mode = ev.metadata.get("mode", "alter")
            if mode == "delay_replay":
                old = self._older(sender.name, receiver.name, getattr(bsm_obj, "seq", 0))
                if old is not None:
                    outgoing = [(old, [ev])]
                    triggered.append(ev)
                    continue

            tam = copy.deepcopy(bsm_obj)
            if isinstance(getattr(tam, "payload", None), dict):
                if "position" in tam.payload:
                    tam.payload["position"] = [
                        tam.payload["position"][0] + 60.0,
                        tam.payload["position"][1] - 45.0,
                    ]
                tam.payload["timestamp_s"] = round(now_s - 1.5, 6)
                tam.payload["mitm_flag"] = True
            if hasattr(tam, "sender_ts_ms"):
                tam.sender_ts_ms = max(0, tam.sender_ts_ms - 1500)

            outgoing = [(tam, [ev])]
            triggered.append(ev)
        return outgoing, triggered


class MalwareAttackManager:
    def __init__(self, probability: float = 0.16):
        self.probability = probability
        self.events: List[base.AttackEvent] = []

    def schedule_default_events(self, obus, sim_time_s, scenario=None):
        if not obus:
            return
        frac = 0.08 if scenario != base.ScenarioType.TEST_SMALL else 0.10
        num = max(1, int(frac * len(obus)))
        attackers = random.sample(obus, min(num, len(obus)))
        for idx, attacker in enumerate(attackers):
            start_s = random.uniform(20.0, sim_time_s * 0.45)
            end_s = min(sim_time_s, start_s + random.uniform(30.0, 90.0))
            self.events.append(base.AttackEvent(
                event_id=f"MALWARE:{attacker.name}:{idx}:{int(start_s * 1000)}",
                attack_type=base.AttackType.TAMPERING,
                attacker_name=attacker.name,
                target_name=None,
                start_s=start_s,
                end_s=end_s,
                probability=self.probability,
                metadata={"report_label": "MALWARE", "burst_prob": 0.30},
            ))

    def active_events_for(self, attacker_name: str, now_s: float):
        return [e for e in self.events if e.active and e.attacker_name == attacker_name and e.start_s <= now_s <= e.end_s]

    def _resign_bsm(self, sender, receiver, bsm_obj):
        session_key = sender.v2v_sessions.get(receiver.pid)
        if session_key is None:
            return bsm_obj
        kmac = base.derive_kmac(session_key, bsm_obj.sender_ts_ms)
        bsm_obj.mac = base.hmac_sha256_short(kmac, bsm_obj.signed_bytes())
        return bsm_obj

    def maybe_mutate_bsm(self, sender, receiver, bsm_obj, now_s: float):
        outgoing = [(bsm_obj, [])]
        triggered = []
        for ev in self.active_events_for(sender.name, now_s):
            if random.random() > ev.probability:
                continue

            count = 3 if random.random() < ev.metadata.get("burst_prob", 0.30) else 1
            burst = []
            for k in range(count):
                mal = copy.deepcopy(bsm_obj)
                if isinstance(getattr(mal, "payload", None), dict):
                    if "position" in mal.payload:
                        mal.payload["position"] = [
                            mal.payload["position"][0] + 45.0 + 5.0 * k,
                            mal.payload["position"][1] + 30.0,
                        ]
                    if "claimed_speed_mps" in mal.payload:
                        mal.payload["claimed_speed_mps"] = float(mal.payload.get("claimed_speed_mps", 0.0)) + 18.0
                    mal.payload["malware_flag"] = True
                    mal.payload["timestamp_s"] = round(now_s + 0.0001 * k, 6)
                mal = self._resign_bsm(sender, receiver, mal)
                burst.append((mal, [ev]))

            outgoing = burst
            triggered.append(ev)
        return outgoing, triggered


class JammingAttackManager:
    def __init__(self, sim, probability: float = 0.40, radius_m: float = 220.0):
        self.sim = sim
        self.probability = probability
        self.radius_m = radius_m
        self.events: List[base.AttackEvent] = []

    def schedule_default_events(self, obus, sim_time_s, scenario=None):
        if not obus:
            return
        frac = 0.06 if scenario != base.ScenarioType.TEST_SMALL else 0.10
        num = max(1, int(frac * len(obus)))
        attackers = random.sample(obus, min(num, len(obus)))
        for idx, attacker in enumerate(attackers):
            start_s = random.uniform(20.0, sim_time_s * 0.45)
            end_s = min(sim_time_s, start_s + random.uniform(25.0, 80.0))
            self.events.append(base.AttackEvent(
                event_id=f"JAMMING:{attacker.name}:{idx}:{int(start_s * 1000)}",
                attack_type=base.AttackType.DOS,
                attacker_name=attacker.name,
                target_name=None,
                start_s=start_s,
                end_s=end_s,
                probability=self.probability,
                metadata={"report_label": "JAMMING", "radius_m": self.radius_m},
            ))

    def active_jammers(self, now_s: float):
        return [e for e in self.events if e.active and e.start_s <= now_s <= e.end_s]

    def maybe_block(self, sender, receiver, now_s: float):
        triggered = []
        for ev in self.active_jammers(now_s):
            jammer = next((o for o in self.sim.obus if o.name == ev.attacker_name), None)
            if jammer is None:
                continue
            rs = ev.metadata.get("radius_m", self.radius_m)
            near_sender = base.np_dist(sender.position, jammer.position) <= rs
            near_receiver = base.np_dist(receiver.position, jammer.position) <= rs
            if near_sender or near_receiver:
                if random.random() < ev.probability:
                    triggered.append(ev)
                    return True, triggered
        return False, triggered


class CombinedAttackManager:
    def __init__(self, sim):
        self.sim = sim
        self.mitm = MITMAttackManager(probability=0.14)
        self.malware = MalwareAttackManager(probability=0.16)
        self.jamming = JammingAttackManager(sim, probability=0.40, radius_m=220.0)
        self.events: List[base.AttackEvent] = []

    def schedule_default_events(self, obus, sim_time_s, scenario=None):
        self.mitm.schedule_default_events(obus, sim_time_s, scenario)
        self.malware.schedule_default_events(obus, sim_time_s, scenario)
        self.jamming.schedule_default_events(obus, sim_time_s, scenario)
        self.events = self.mitm.events + self.malware.events + self.jamming.events

    def record_last_bsm(self, sender_name: str, target_name: str, bsm_obj: Any):
        self.mitm.record_last_bsm(sender_name, target_name, bsm_obj)

    def maybe_mutate_bsm(self, sender, receiver, bsm_obj, now_s: float):
        jammed, jam_events = self.jamming.maybe_block(sender, receiver, now_s)
        if jammed:
            return [], jam_events

        current_packets = [(bsm_obj, [])]
        triggered: List[base.AttackEvent] = []

        mitm_packets, mitm_events = self.mitm.maybe_mutate_bsm(sender, receiver, bsm_obj, now_s)
        if mitm_events:
            current_packets = mitm_packets
            triggered.extend(mitm_events)

        out_packets = []
        malware_any = False
        for pkt, evs in current_packets:
            mal_packets, mal_events = self.malware.maybe_mutate_bsm(sender, receiver, pkt, now_s)
            if mal_events:
                malware_any = True
                triggered.extend(mal_events)
                for mpkt, mevs in mal_packets:
                    out_packets.append((mpkt, list(evs) + list(mevs)))
            else:
                out_packets.append((pkt, evs))

        if not malware_any:
            out_packets = current_packets

        seen = set()
        dedup = []
        for ev in triggered:
            if ev.event_id not in seen:
                seen.add(ev.event_id)
                dedup.append(ev)

        return out_packets, dedup


class QAuth5GExtraAttacksSimulator(base.QAuth5GPhase4AttackSimulator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra_attempted_ids: set[str] = set()
        self.extra_protocol_detected_ids: set[str] = set()
        self.extra_mds_detected_ids: set[str] = set()
        self.extra_successful_ids: set[str] = set()

    def bootstrap(self):
        super().bootstrap()
        self.attack_manager = CombinedAttackManager(self)
        self.attack_manager.schedule_default_events(self.obus, self.sim_time_s, self.scenario)

    def register_attack_attempts(self, events):
        super().register_attack_attempts(events)
        for ev in events:
            if event_label(ev) in {"MITM", "JAMMING", "MALWARE"}:
                self.extra_attempted_ids.add(ev.event_id)

    def mark_protocol_detected(self, ev):
        super().mark_protocol_detected(ev)
        if event_label(ev) in {"MITM", "JAMMING", "MALWARE"}:
            self.extra_protocol_detected_ids.add(ev.event_id)

    def mark_mds_detected(self, ev):
        super().mark_mds_detected(ev)
        if event_label(ev) in {"MITM", "JAMMING", "MALWARE"}:
            self.extra_mds_detected_ids.add(ev.event_id)

    def mark_event_successful(self, ev):
        super().mark_event_successful(ev)
        if event_label(ev) in {"MITM", "JAMMING", "MALWARE"}:
            self.extra_successful_ids.add(ev.event_id)

    def summarize_extra_attacks(self):
        by_id = {ev.event_id: ev for ev in self.attack_manager.events}
        attempts = Counter()
        protocol_detected = Counter()
        mds_detected = Counter()
        prevented = Counter()
        successful = Counter()

        for eid in self.extra_attempted_ids:
            ev = by_id.get(eid)
            if ev is not None:
                attempts[event_label(ev)] += 1

        for eid in self.extra_protocol_detected_ids:
            ev = by_id.get(eid)
            if ev is not None:
                protocol_detected[event_label(ev)] += 1

        for eid in self.extra_mds_detected_ids:
            ev = by_id.get(eid)
            if ev is not None:
                mds_detected[event_label(ev)] += 1

        final_status = getattr(self, "event_final_status", {}) or {}
        for eid, status in final_status.items():
            ev = by_id.get(eid)
            if ev is None:
                continue
            label = event_label(ev)
            if label not in {"MITM", "JAMMING", "MALWARE"}:
                continue
            if status == "prevented":
                prevented[label] += 1
            elif status == "successful":
                successful[label] += 1

        evidence = dict(getattr(self.phase4, "evidence_by_type", {}) or {})
        return {
            "attempts": dict(attempts),
            "protocol_detected": dict(protocol_detected),
            "mds_detected": dict(mds_detected),
            "prevented": dict(prevented),
            "successful": dict(successful),
            "evidence": evidence,
        }


def flatten_extra_row(sim: QAuth5GExtraAttacksSimulator, metrics, phase4, runtime_s: float, run_idx: int):
    row = base.flatten_phase4_row(sim, metrics, phase4, runtime_s, run_idx)
    extra = sim.summarize_extra_attacks()
    row["extra_attempts_by_attack"] = extra["attempts"]
    row["extra_protocol_detected_by_attack"] = extra["protocol_detected"]
    row["extra_mds_detected_by_attack"] = extra["mds_detected"]
    row["extra_prevented_by_attack"] = extra["prevented"]
    row["extra_successful_by_attack"] = extra["successful"]
    row["phase4_evidence_by_type"] = extra["evidence"]
    row["extra_attacks_note"] = (
        "Combined companion experiment for MITM, JAMMING, and MALWARE attacks "
        "using the tuned Q-Auth5G Phase-4 simulator."
    )
    return row


def average_extra_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    avg: Dict[str, Any] = {
        "scenario": rows[0]["scenario"],
        "runs": len(rows),
        "extra_attacks_note": rows[0]["extra_attacks_note"],
    }

    numeric_fields = [
        "runtime_s",
        "phase4_reports_created_total",
        "phase4_gnb_requests_created_total",
        "phase4_revocation_commands_issued_total",
        "phase4_legit_bsm_pdr_percent",
        "phase4_malicious_bsm_accept_rate_percent",
    ]

    for key in numeric_fields:
        avg[key] = float(np.mean([float(r.get(key, 0.0)) for r in rows]))

    dict_fields = [
        "extra_attempts_by_attack",
        "extra_protocol_detected_by_attack",
        "extra_mds_detected_by_attack",
        "extra_prevented_by_attack",
        "extra_successful_by_attack",
        "phase4_evidence_by_type",
    ]

    for key in dict_fields:
        acc = Counter()
        for r in rows:
            acc.update(r.get(key, {}))
        avg[key] = dict(acc)

    return avg


def print_run_summary(prefix, row, runtime_s):
    print("=" * 120)
    print(f"{prefix} Scenario: {row['scenario']} | Run {row['run_idx']} | Runtime={runtime_s:.2f} s")
    print(
        f"Reports={row['phase4_reports_created_total']} | "
        f"gNB req={row['phase4_gnb_requests_created_total']} | "
        f"revocations={row['phase4_revocation_commands_issued_total']}"
    )
    print(f"Attempts: {row['extra_attempts_by_attack']}")
    print(f"Protocol-detected events: {row['extra_protocol_detected_by_attack']}")
    print(f"MDS-detected events: {row['extra_mds_detected_by_attack']}")
    print(f"Prevented events: {row['extra_prevented_by_attack']}")
    print(f"Successful events: {row['extra_successful_by_attack']}")
    print(f"Evidence: {row['phase4_evidence_by_type']}")
    print(
        f"Legit BSM PDR={row['phase4_legit_bsm_pdr_percent']:.2f}% | "
        f"Malicious BSM accept={row['phase4_malicious_bsm_accept_rate_percent']:.2f}%"
    )


def print_avg_summary(prefix, row):
    print("\n" + "#" * 120)
    print(f"AVERAGED {prefix} SUMMARY | Scenario: {row['scenario']} | Runs: {int(row['runs'])}")
    print(f"Attempts: {row['extra_attempts_by_attack']}")
    print(f"Protocol-detected events: {row['extra_protocol_detected_by_attack']}")
    print(f"MDS-detected events: {row['extra_mds_detected_by_attack']}")
    print(f"Prevented events: {row['extra_prevented_by_attack']}")
    print(f"Successful events: {row['extra_successful_by_attack']}")
    print(f"Evidence: {row['phase4_evidence_by_type']}")
    print(
        f"Avg legit BSM PDR={row['phase4_legit_bsm_pdr_percent']:.2f}% | "
        f"Avg malicious BSM accept={row['phase4_malicious_bsm_accept_rate_percent']:.2f}%"
    )
    print("#" * 120)


def run_all():
    all_rows = []
    all_avg = []

    for scenario in base.ScenarioType:
        scenario_rows = []
        for run_idx in range(1, 4):
            seed_val = base.RNG_SEED + 6000 * list(base.ScenarioType).index(scenario) + run_idx
            random.seed(seed_val)
            np.random.seed(seed_val)

            sim = QAuth5GExtraAttacksSimulator(
                scenario=scenario,
                sim_time_s=base.DEFAULT_SIM_TIME_S,
                run_idx=run_idx,
                make_plots=(run_idx == 1),
                enable_attacks=True,
            )

            t0 = time.perf_counter()
            metrics, phase4 = sim.run()
            runtime_s = time.perf_counter() - t0

            row = flatten_extra_row(sim, metrics, phase4, runtime_s, run_idx)
            scenario_rows.append(row)
            all_rows.append(row)
            print_run_summary("Extra-Attacks", row, runtime_s)

        avg = average_extra_rows(scenario_rows)
        all_avg.append(avg)
        print_avg_summary("EXTRA-ATTACKS", avg)

    base.save_rows_csv(all_rows, os.path.join(RESULTS_DIR, "qauth5g_extra_attacks_runs.csv"))
    base.save_rows_json(all_rows, os.path.join(RESULTS_DIR, "qauth5g_extra_attacks_runs.json"))
    base.save_rows_csv(all_avg, os.path.join(RESULTS_DIR, "qauth5g_extra_attacks_averages.csv"))
    base.save_rows_json(all_avg, os.path.join(RESULTS_DIR, "qauth5g_extra_attacks_averages.json"))

    print("\nSaved:")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_extra_attacks_runs.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_extra_attacks_runs.json')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_extra_attacks_averages.csv')}")
    print(f"  {os.path.join(RESULTS_DIR, 'qauth5g_extra_attacks_averages.json')}")


def main():
    print("Loaded base simulator: qauth5g_attack_revision.py")
    print("Running combined companion experiments for MITM, JAMMING, and MALWARE attacks...")
    run_all()


if __name__ == "__main__":
    main()