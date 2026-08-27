# File provenance

The public entry points were extracted without changing their core experiment logic from the archived research notebooks:

- `experiments/qauth5g_baseline.py` ← code cell 0 of `qauth-tuned-noattacks and prior work implementation .ipynb` (stored 1200-s outputs).
- `experiments/qauth5g_attack_revision.py` ← code cell 2 of `qauth5g_attack_emergcney misbehviour implementation.ipynb` (final integrated revision attack experiment).
- `experiments/qauth5g_extra_attacks.py` ← code cell 0 of the same misbehavior notebook (revision companion MitM/malware/jamming experiment), with only the base-module import renamed to the cleaned public module.
- `experiments/qauth5g_emergency.py` ← code cell 1 of the same misbehavior notebook, with only the base-module import renamed.
- `benchmarks/qauth5g_crypto_benchmark.py` ← code cell 1 of the baseline/prior-work notebook, with the verification timing defect corrected.
- `formal/qauth5g_security_full_v4.pv` ← archived final V4 ProVerif model.

Older duplicated, failed, checkpoint, V1/V2/V3, and tuning files are intentionally not part of the public execution path. The two key notebooks with stored output are retained under `notebooks/provenance/` for auditability.
