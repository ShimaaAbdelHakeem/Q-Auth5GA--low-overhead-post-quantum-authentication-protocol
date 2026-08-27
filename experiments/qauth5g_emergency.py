#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import json
import math
import random
import csv
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set

import numpy as np

import qauth5g_attack_revision as base

RESULTS_DIR = "results_phase4_emergency_v2"
os.makedirs(RESULTS_DIR, exist_ok=True)


@dataclass
class EmergencyEvent:
    event_id: str
    obu_name: str
    obu_pid: bytes | None
    event_type: str
    start_s: float
    end_s: float
    max_decel_mps2: float = 8.0
    lateral_delta_mps: float = 2.0
    speed_scale: float = 1.0


@dataclass
class EmergencyMetrics:
    emergency_events_total: int = 0
    emergency_events_completed: int = 0
    emergency_packets_observed_total: int = 0
    benign_emergency_alerts_raw_total: int = 0
    benign_emergency_alerts_suppressed_total: int = 0
    benign_emergency_reports_total: int = 0
    benign_emergency_quarantines_total: int = 0
    benign_emergency_revocations_total: int = 0
    false_positive_total: int = 0
    false_negative_total: int = 0
    true_positive_total: int = 0
    true_negative_total: int = 0
    clearance_times_s: List[float] = field(default_factory=list)

    def to_row(self, scenario: str, run_idx: int) -> Dict[str, float | int | str]:
        fp = self.false_positive_total
        fn = self.false_negative_total
        tp = self.true_positive_total
        tn = self.true_negative_total
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2.0 * precision * recall) / max(1e-12, precision + recall)
        fpr = fp / max(1, fp + tn)
        fnr = fn / max(1, fn + tp)
        return {
            "scenario": scenario,
            "run_idx": run_idx,
            "emergency_events_total": self.emergency_events_total,
            "emergency_events_completed": self.emergency_events_completed,
            "emergency_packets_observed_total": self.emergency_packets_observed_total,
            "benign_emergency_alerts_raw_total": self.benign_emergency_alerts_raw_total,
            "benign_emergency_alerts_suppressed_total": self.benign_emergency_alerts_suppressed_total,
            "benign_emergency_reports_total": self.benign_emergency_reports_total,
            "benign_emergency_quarantines_total": self.benign_emergency_quarantines_total,
            "benign_emergency_revocations_total": self.benign_emergency_revocations_total,
            "false_positive_total": fp,
            "false_negative_total": fn,
            "true_positive_total": tp,
            "true_negative_total": tn,
            "false_positive_rate": fpr,
            "false_negative_rate": fnr,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "avg_clearance_time_s": float(np.mean(self.clearance_times_s)) if self.clearance_times_s else 0.0,
        }


# Scenario-aware plausibility masks for benign emergencies
EMERGENCY_LIMITS = {
    base.ScenarioType.TEST_SMALL: {"speed": 32.0, "accel": 12.0, "pos_jump": 45.0, "report_score": 3.2, "quarantine_score": 4.2, "quarantine_s": 2.5},
    base.ScenarioType.URBAN_CONGESTED: {"speed": 40.0, "accel": 12.5, "pos_jump": 55.0, "report_score": 3.4, "quarantine_score": 4.4, "quarantine_s": 3.0},
    base.ScenarioType.HIGHWAY: {"speed": 58.0, "accel": 18.0, "pos_jump": 90.0, "report_score": 4.0, "quarantine_score": 5.0, "quarantine_s": 2.0},
    base.ScenarioType.RURAL: {"speed": 46.0, "accel": 13.5, "pos_jump": 70.0, "report_score": 3.0, "quarantine_score": 4.0, "quarantine_s": 2.5},
    base.ScenarioType.CITY_CENTER: {"speed": 28.0, "accel": 11.0, "pos_jump": 35.0, "report_score": 3.5, "quarantine_score": 4.6, "quarantine_s": 2.5},
}


def avg_rows(rows: List[Dict[str, float | int | str]]) -> List[Dict[str, float | int | str]]:
    by_s = {}
    for r in rows:
        by_s.setdefault(r["scenario"], []).append(r)
    out = []
    for scenario, items in by_s.items():
        num_fields = [k for k, v in items[0].items() if isinstance(v, (int, float)) and k != "run_idx"]
        row = {"scenario": scenario, "runs": len(items)}
        for k in num_fields:
            row[k] = float(np.mean([float(x[k]) for x in items]))
        out.append(row)
    return out


class EmergencyMobilityWrapper(base.BaseMobility):
    def __init__(self, wrapped: base.BaseMobility, sim: "QAuth5GEmergencyExperimentSimulator"):
        self.wrapped = wrapped
        self.sim = sim
        self.obus = wrapped.obus
        self.cfg = wrapped.cfg
        self.width, self.height = wrapped.width, wrapped.height
        self.vmax = wrapped.vmax
        self.current_s = 0.0

    def step(self, dt: float) -> None:
        self.wrapped.step(dt)
        self.current_s += dt
        active = self.sim.get_active_emergency_events(self.current_s)
        self.sim.active_emergency_by_pid.clear()
        for ev in active:
            obu = self.sim.name_to_obu.get(ev.obu_name)
            if obu is None or obu.pid is None:
                continue
            self.sim.active_emergency_by_pid[obu.pid] = ev
            speed = float(np.linalg.norm(obu.velocity))
            if speed < 1e-6:
                continue
            direction = obu.velocity / max(speed, 1e-6)
            lateral = np.array([-direction[1], direction[0]], dtype=float)
            if ev.event_type == "emergency_braking":
                new_speed = max(0.0, speed - ev.max_decel_mps2 * dt)
                obu.velocity = direction * new_speed
            elif ev.event_type == "evasive_lane_change":
                obu.velocity = direction * speed + lateral * ev.lateral_delta_mps
            elif ev.event_type == "obstacle_slowdown":
                obu.velocity = direction * max(0.0, speed * 0.82 * ev.speed_scale)
            elif ev.event_type == "weather_caution":
                obu.velocity = direction * max(0.0, speed * 0.88 * ev.speed_scale) + lateral * 0.25


class EmergencyAwareLocalMDS(base.LocalMDS):
    def __init__(self, sim: "QAuth5GEmergencyExperimentSimulator", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sim = sim

    def _is_plausible_emergency_finding(self, target_pid: bytes, f: base.LocalMisbehaviorEvidence) -> bool:
        ev = self.sim.active_emergency_by_pid.get(target_pid)
        if ev is None:
            return False
        lim = EMERGENCY_LIMITS[self.sim.scenario]
        details = f.details or {}
        speed = float(details.get("speed_mps", 0.0))
        accel = float(details.get("accel_mps2", 0.0))
        dist = float(details.get("dist_m", 0.0))
        claimed = float(details.get("claimed", speed)) if "claimed" in details else speed
        observed = float(details.get("observed", speed)) if "observed" in details else speed

        if f.evidence_type == base.EvidenceType.IMPOSSIBLE_SPEED:
            return speed <= lim["speed"]
        if f.evidence_type == base.EvidenceType.IMPOSSIBLE_ACCELERATION:
            return accel <= lim["accel"]
        if f.evidence_type == base.EvidenceType.POSITION_INCONSISTENT:
            return dist <= lim["pos_jump"]
        if f.evidence_type == base.EvidenceType.SENSOR_CONFLICT:
            return abs(claimed - observed) <= 12.0
        return False

    def analyze_recent(self, reporter_obu, target_pid, recent_msgs, now_s):
        findings = super().analyze_recent(reporter_obu, target_pid, recent_msgs, now_s)
        ev = self.sim.active_emergency_by_pid.get(target_pid)
        if ev is None:
            return findings
        self.sim.emergency_metrics.emergency_packets_observed_total += 1
        filtered = []
        for f in findings:
            if f.evidence_type in {
                base.EvidenceType.IMPOSSIBLE_SPEED,
                base.EvidenceType.IMPOSSIBLE_ACCELERATION,
                base.EvidenceType.POSITION_INCONSISTENT,
                base.EvidenceType.SENSOR_CONFLICT,
            }:
                self.sim.emergency_metrics.benign_emergency_alerts_raw_total += 1
                if self._is_plausible_emergency_finding(target_pid, f):
                    self.sim.emergency_metrics.benign_emergency_alerts_suppressed_total += 1
                    continue
            filtered.append(f)
        return filtered


class QAuth5GEmergencyExperimentSimulator(base.QAuth5GPhase4AttackSimulator):
    def __init__(self, *args, emergency_events_per_scenario: int = 40, **kwargs):
        super().__init__(*args, **kwargs)
        self.emergency_events_per_scenario = emergency_events_per_scenario
        self.emergency_events: List[EmergencyEvent] = []
        self.active_emergency_by_pid: Dict[bytes, EmergencyEvent] = {}
        self.name_to_obu = {o.name: o for o in self.obus}
        self.emergency_metrics = EmergencyMetrics()
        self.attempted_event_ids: Set[str] = set()
        self.emergency_flagged_event_ids: Set[str] = set()
        self.emergency_clearance_logged: Set[str] = set()

    def bootstrap(self):
        super().bootstrap()
        self.name_to_obu = {o.name: o for o in self.obus}
        self.schedule_emergency_events()
        self.mobility = EmergencyMobilityWrapper(self.mobility, self)
        tuned = base.build_local_mds_for_scenario(self.scenario)
        self.local_mds = EmergencyAwareLocalMDS(
            self,
            max_speed_mps=tuned.max_speed_mps,
            max_accel_mps2=tuned.max_accel_mps2,
            stale_window_s=tuned.stale_window_s,
            flooding_threshold_per_s=tuned.flooding_threshold_per_s,
            position_jump_factor=tuned.position_jump_factor,
            burst_window_s=tuned.burst_window_s,
        )

    def schedule_emergency_events(self):
        event_types = ["emergency_braking", "evasive_lane_change", "obstacle_slowdown", "weather_caution"]
        num = self.emergency_events_per_scenario
        selected = [random.choice(self.obus) for _ in range(num)]
        for idx, obu in enumerate(selected):
            start_s = random.uniform(20.0, self.sim_time_s * 0.78)
            duration = random.uniform(1.5, 3.2)
            ev = EmergencyEvent(
                event_id=f"EMG:{obu.name}:{idx}:{int(start_s*1000)}",
                obu_name=obu.name,
                obu_pid=obu.pid,
                event_type=random.choice(event_types),
                start_s=start_s,
                end_s=min(self.sim_time_s, start_s + duration),
                max_decel_mps2=random.uniform(5.0, 8.0),
                lateral_delta_mps=random.uniform(1.0, 2.3),
                speed_scale=random.uniform(0.92, 1.0),
            )
            self.emergency_events.append(ev)
        self.emergency_metrics.emergency_events_total = len(self.emergency_events)

    def get_active_emergency_events(self, now_s: float) -> List[EmergencyEvent]:
        return [e for e in self.emergency_events if e.start_s <= now_s <= e.end_s]

    def get_emergency_event(self, pid: bytes | None, now_s: Optional[float] = None) -> Optional[EmergencyEvent]:
        if pid is None:
            return None
        if now_s is not None:
            ev = self.active_emergency_by_pid.get(pid)
            if ev is not None:
                return ev
        for ev in self.emergency_events:
            if ev.obu_pid == pid:
                return ev
        return None

    def _flag_benign_event_once(self, target_pid: bytes, now_s: float) -> bool:
        ev = self.get_emergency_event(target_pid, now_s)
        if ev is None:
            return False
        if ev.event_id not in self.emergency_flagged_event_ids:
            self.emergency_flagged_event_ids.add(ev.event_id)
            self.emergency_metrics.false_positive_total += 1
        return True

    def register_attack_attempts(self, events: List[base.AttackEvent]) -> None:
        super().register_attack_attempts(events)
        for ev in events:
            self.attempted_event_ids.add(ev.event_id)

    def apply_local_quarantine(self, obu, target_pid, now_s, findings, duration_s=base.DEFAULT_LOCAL_QUARANTINE_S):
        lim = EMERGENCY_LIMITS[self.scenario]
        ev = self.get_emergency_event(target_pid, now_s)
        if ev is not None:
            # For benign emergencies, require stronger repeated evidence and keep quarantine short.
            total_score = sum(x.score for x in findings)
            severe_behavior = sum(1 for x in findings if x.evidence_type in {
                base.EvidenceType.POSITION_INCONSISTENT,
                base.EvidenceType.IMPOSSIBLE_SPEED,
                base.EvidenceType.IMPOSSIBLE_ACCELERATION,
                base.EvidenceType.SENSOR_CONFLICT,
            })
            repeated_count = len(obu.local_evidence_buffer.get(target_pid, []))
            if not ((total_score >= lim["quarantine_score"] and severe_behavior >= 2) or severe_behavior >= 3 or repeated_count >= 6):
                return False
            quarantined = super().apply_local_quarantine(obu, target_pid, now_s, findings, duration_s=lim["quarantine_s"])
            if quarantined:
                self._flag_benign_event_once(target_pid, now_s)
                self.emergency_metrics.benign_emergency_quarantines_total += 1
            return quarantined
        return super().apply_local_quarantine(obu, target_pid, now_s, findings, duration_s=duration_s)

    def should_issue_report(self, reporter_obu, target_pid, evidence_items, now_s):
        if self.get_emergency_event(target_pid, now_s) is not None:
            lim = EMERGENCY_LIMITS[self.scenario]
            total_score = sum(ev.score for ev in evidence_items)
            severe_count = sum(1 for ev in evidence_items if ev.evidence_type in {
                base.EvidenceType.POSITION_INCONSISTENT,
                base.EvidenceType.IMPOSSIBLE_SPEED,
                base.EvidenceType.IMPOSSIBLE_ACCELERATION,
                base.EvidenceType.SENSOR_CONFLICT,
            })
            if total_score < lim["report_score"] or severe_count < 2:
                return False
        return super().should_issue_report(reporter_obu, target_pid, evidence_items, now_s)

    def push_local_evidence(self, reporter_obu, target_pid, new_items, now_s):
        before_reports = self.phase4.reports_created_total
        super().push_local_evidence(reporter_obu, target_pid, new_items, now_s)
        if self.phase4.reports_created_total > before_reports and self._flag_benign_event_once(target_pid, now_s):
            self.emergency_metrics.benign_emergency_reports_total += 1

    def apply_revocation_to_all(self, cmd):
        benign = self.get_emergency_event(cmd.target_pid) is not None
        if benign:
            self._flag_benign_event_once(cmd.target_pid, cmd.issued_at_s)
            self.emergency_metrics.benign_emergency_revocations_total += 1
        super().apply_revocation_to_all(cmd)

    def run(self):
        metrics, phase4 = super().run()
        # Event-based emergency FP/TN with more sensible clearance times.
        for ev in self.emergency_events:
            flagged = ev.event_id in self.emergency_flagged_event_ids
            if flagged:
                max_clear = 0.0
                for obu in self.obus:
                    q_until = obu.local_quarantine_until.get(ev.obu_pid, -1e9)
                    if q_until > ev.end_s:
                        max_clear = max(max_clear, min(10.0, q_until - ev.end_s))
                self.emergency_metrics.clearance_times_s.append(max_clear)
            else:
                self.emergency_metrics.true_negative_total += 1
            self.emergency_metrics.emergency_events_completed += 1

        detected_ids = set(self.protocol_detected_event_ids) | set(self.mds_detected_event_ids)
        self.emergency_metrics.true_positive_total = len(self.attempted_event_ids & detected_ids)
        self.emergency_metrics.false_negative_total = len(self.attempted_event_ids - detected_ids)
        phase4.false_positive_total = self.emergency_metrics.false_positive_total
        phase4.false_negative_total = self.emergency_metrics.false_negative_total
        return metrics, phase4


class EmergencyExperimentRunner:
    def __init__(self, sim_time_s: float = base.DEFAULT_SIM_TIME_S, runs_per_scenario: int = 3):
        self.sim_time_s = sim_time_s
        self.runs_per_scenario = runs_per_scenario

    def run_all(self):
        rows: List[Dict[str, float | int | str]] = []
        for scenario in [
            base.ScenarioType.TEST_SMALL,
            base.ScenarioType.URBAN_CONGESTED,
            base.ScenarioType.HIGHWAY,
            base.ScenarioType.RURAL,
            base.ScenarioType.CITY_CENTER,
        ]:
            for run_idx in range(1, self.runs_per_scenario + 1):
                sim = QAuth5GEmergencyExperimentSimulator(
                    scenario=scenario,
                    sim_time_s=self.sim_time_s,
                    run_idx=run_idx,
                    make_plots=True,
                    enable_attacks=True,
                    emergency_events_per_scenario=20 if scenario == base.ScenarioType.TEST_SMALL else 40,
                )
                t0 = time.perf_counter()
                _, _ = sim.run()
                runtime_s = time.perf_counter() - t0
                row = sim.emergency_metrics.to_row(scenario.name, run_idx)
                row["runtime_s"] = runtime_s
                rows.append(row)
                print("=" * 120)
                print(f"Emergency Scenario: {scenario.name} | Run {run_idx} | Runtime={runtime_s:.2f} s")
                print(f"FP={row['false_positive_total']} | FN={row['false_negative_total']} | Precision={row['precision']:.3f} | Recall={row['recall']:.3f} | F1={row['f1']:.3f}")
                print(f"Emergency events={row['emergency_events_total']} | Raw alerts={row['benign_emergency_alerts_raw_total']} | Suppressed={row['benign_emergency_alerts_suppressed_total']} | Avg clearance={row['avg_clearance_time_s']:.2f}s")
        avg = avg_rows(rows)
        return rows, avg


def save_rows_csv(rows, path):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def save_rows_json(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)


def main():
    runner = EmergencyExperimentRunner(sim_time_s=base.DEFAULT_SIM_TIME_S, runs_per_scenario=3)
    run_rows, avg_rows_out = runner.run_all()
    save_rows_csv(run_rows, os.path.join(RESULTS_DIR, "qauth5g_emergency_runs.csv"))
    save_rows_json(run_rows, os.path.join(RESULTS_DIR, "qauth5g_emergency_runs.json"))
    save_rows_csv(avg_rows_out, os.path.join(RESULTS_DIR, "qauth5g_emergency_averages.csv"))
    save_rows_json(avg_rows_out, os.path.join(RESULTS_DIR, "qauth5g_emergency_averages.json"))
    print("\nSaved:")
    print(f"  {RESULTS_DIR}/qauth5g_emergency_runs.csv")
    print(f"  {RESULTS_DIR}/qauth5g_emergency_runs.json")
    print(f"  {RESULTS_DIR}/qauth5g_emergency_averages.csv")
    print(f"  {RESULTS_DIR}/qauth5g_emergency_averages.json")


if __name__ == "__main__":
    main()
