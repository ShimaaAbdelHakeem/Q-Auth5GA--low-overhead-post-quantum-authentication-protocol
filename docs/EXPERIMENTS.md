# Experiment map

| Track | Entry point | Main purpose | Historical data |
|---|---|---|---|
| Baseline | `experiments/qauth5g_baseline.py` | 1200-s clean performance/message-overhead evaluation | `results/baseline/` |
| Revision attacks | `experiments/qauth5g_attack_revision.py` | Integrated Phase-4 misbehavior/attack evaluation | `results/attacks/` + provenance notebook |
| Extra attacks | `experiments/qauth5g_extra_attacks.py` | MitM, malware-like, jamming companion test | `results/extra_attacks/` |
| Emergency | `experiments/qauth5g_emergency.py` | Benign emergency dynamics / false-positive robustness | `results/emergency/` |
| Crypto benchmark | `benchmarks/qauth5g_crypto_benchmark.py` | PQ/classical operation and prior-work comparison | generated on host |
| Formal verification | `formal/qauth5g_security_full_v4.pv` | ProVerif security properties | saved ProVerif output |

The original notebooks are retained only as provenance. New users should run the cleaned Python entry points.
