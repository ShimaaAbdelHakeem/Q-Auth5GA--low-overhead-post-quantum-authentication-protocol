# Q-Auth5G Reproducibility Repository

Reproducibility material for **Q-Auth5G: A Low-Overhead Post-Quantum Authentication Protocol for 5G-V2X Systems**, published in *IEEE Internet of Things Journal* (2026), DOI `10.1109/JIOT.2026.3698543`.

Q-Auth5G combines 5G-AKA-derived keying material with post-quantum credentials and a dual-beacon V2V design. The repository separates the clean performance baseline, Phase-4 adversarial experiments, revision-stage companion attacks, benign emergency-behavior tests, cryptographic benchmarking, and ProVerif formal verification.

## Repository layout

```text
Q-Auth5G-Reproducibility/
├── README.md
├── INSTALL.md
├── requirements.txt
├── requirements-paper.txt
├── CITATION.cff
├── experiments/
│   ├── qauth5g_baseline.py
│   ├── qauth5g_attack_revision.py
│   ├── qauth5g_extra_attacks.py
│   └── qauth5g_emergency.py
├── benchmarks/
│   └── qauth5g_crypto_benchmark.py
├── formal/
│   ├── qauth5g_security_full_v4.pv
│   ├── qauth5g_proverif_output_20260418_174017.txt
│   └── README_V4_ORIGINAL.txt
├── results/
│   ├── baseline/
│   ├── attacks/
│   ├── extra_attacks/
│   └── emergency/
├── notebooks/
│   └── provenance/
├── scripts/
│   ├── check_environment.py
│   ├── run_baseline.sh
│   ├── run_attacks.sh
│   ├── run_extra_attacks.sh
│   ├── run_emergency.sh
│   └── run_proverif.sh
├── docs/
│   ├── EXPERIMENTS.md
│   ├── REPRODUCIBILITY_NOTES.md
│   └── FILE_PROVENANCE.md
└── paper/
    └── PAPER.md
```

## Quick start

For exact paper-oriented reproduction, follow [INSTALL.md](INSTALL.md). The published setup used Python 3.11.5 and liboqs/liboqs-python 0.8.0 with `Dilithium3` and `Kyber768`.

After activation of the environment:

```bash
python scripts/check_environment.py
```

Then run the desired experiment from the repository root:

```bash
bash scripts/run_baseline.sh
bash scripts/run_attacks.sh
bash scripts/run_extra_attacks.sh
bash scripts/run_emergency.sh
bash scripts/run_proverif.sh
```

The cleaned scripts are the primary entry points. The original notebooks with stored outputs are kept in `notebooks/provenance/` so that the development lineage and revision outputs remain auditable.

## Experiments

### 1. Clean baseline and performance evaluation

```bash
python experiments/qauth5g_baseline.py
```

This is extracted from the 1200-s no-attack notebook that generated the historical baseline/effective-beacon outputs. It evaluates the four paper scenarios plus the small sanity-check scenario and records timing, PDR, FULL/REF use, message sizes, and generated plots.

Historical outputs are under `results/baseline/`.

### 2. Phase-4 attack/misbehavior evaluation

```bash
python experiments/qauth5g_attack_revision.py
```

This is extracted from the final large revision cell in the misbehavior notebook. It contains the integrated Phase-4 evidence pipeline and attack experiments used during revision, including replay, tampering, impersonation, Sybil, coordinated burst, DoS, MitM, malware-like behavior, jamming, and eavesdropping handling.

Historical outputs are under `results/attacks/`. The exact notebook with stored revision outputs is retained in `notebooks/provenance/`.

### 3. Revision companion attacks

```bash
python experiments/qauth5g_extra_attacks.py
```

This companion experiment evaluates MitM, malware-like compromised-node behavior, and localized jamming. The repository version uses the actual simulation time for jamming decisions; it does **not** retain the older wrapper defect in which a local `now_s` remained at zero.

Historical companion outputs are under `results/extra_attacks/`.

### 4. Benign emergency-behavior experiment

```bash
python experiments/qauth5g_emergency.py
```

This evaluates emergency braking, evasive lane changes, obstacle slowdown, and weather caution as benign unusual dynamics and reports false positives, false negatives, precision, recall, F1, and clearance behavior.

Historical outputs are under `results/emergency/`.

### 5. Cryptographic benchmark

```bash
python benchmarks/qauth5g_crypto_benchmark.py
```

The benchmark measures Dilithium3, Falcon-512, Kyber768, ECDSA P-256, and HMAC-SHA256 operations used in the prior-work comparison. In this cleaned version, signatures for verification are generated **outside** the timed verification closure. This fixes a historical notebook issue where Dilithium/Falcon "verify" timing included a fresh signing operation.

Because this correction changes benchmark numbers, treat newly generated benchmark results as corrected reproducibility results rather than as a bit-for-bit reproduction of the historical printed benchmark table.

### 6. ProVerif

```bash
proverif formal/qauth5g_security_full_v4.pv
```

The V4 model is the canonical formal model from the archived development sequence. The saved output is included for comparison.

## Reproducibility policy

The repository distinguishes **historical outputs** from **new reruns**. Do not edit constants or timing values merely to force a new machine to reproduce old timings. Cryptographic timings depend on CPU, compiler, liboqs version, and system load. The Python `random`/NumPy seed controls simulated mobility/channel decisions, but liboqs/secrets-based cryptographic randomness is not made deterministic by that seed.

The simulator also contains modeled control-plane latency components for some end-to-end metrics. These are kept because they were part of the experimental implementation; they should not be described as raw CPU cryptographic measurements. See `docs/REPRODUCIBILITY_NOTES.md`.

## Paper/version compatibility

The paper used the Round-3 algorithm identifiers `Dilithium3` and `Kyber768` in liboqs 0.8.0. Current OQS releases increasingly use standardized ML-DSA and ML-KEM identifiers. For exact reproduction, use the paper environment. For a modernized implementation, create a separate branch/version and report the changed sizes and timings as new experimental results.

## Citation

See `CITATION.cff`, or cite:

> S. A. Abdel Hakeem and H. Kim, “Q-Auth5G: A Low-Overhead Post-Quantum Authentication Protocol for 5G-V2X Systems,” *IEEE Internet of Things Journal*, vol. 13, no. 16, 2026, doi: 10.1109/JIOT.2026.3698543.

## License

A software license has **not** been selected automatically. Before making the repository public, add the license you and the coauthor/institution approve (for example, MIT, BSD-3-Clause, Apache-2.0, or a more restrictive research license). Until then, normal copyright rules apply.
