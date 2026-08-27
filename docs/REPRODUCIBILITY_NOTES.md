# Reproducibility notes

1. **Historical vs. new measurements.** Files under `results/` are archived outputs from the development/revision environment. Fresh timing results can differ across CPUs and OQS versions.
2. **PQC version.** The paper environment used liboqs 0.8.0, `Dilithium3`, and `Kyber768`. Do not silently substitute ML-DSA/ML-KEM when claiming exact reproduction.
3. **Randomness.** `RNG_SEED = 42` controls Python and NumPy stochastic simulation paths. `secrets` and liboqs cryptographic randomness remain nondeterministic.
4. **Modeled latency.** Some end-to-end metrics include explicit modeled components such as 5G-AKA/registration values. These are not pure CPU timings. Raw cryptographic operation timing is handled separately by the benchmark script.
5. **Benchmark verification fix.** The historical benchmark notebook timed `sign()` inside the Dilithium/Falcon verify closure. The public benchmark precomputes the signature before timing verification.
6. **Jamming companion fix.** Older standalone wrappers used a `now_s` field that remained at zero. The extracted revision companion experiment checks jamming against the actual simulation time and is the public version.
7. **PDR terminology.** The baseline simulator's beacon aggregate includes a broadcast-success-any metric (`beacon_tx_success_any / beacon_tx_with_neighbors`). Keep this definition when comparing to archived baseline output; do not silently reinterpret it as receiver-link PDR. Attack experiments additionally expose legitimate receiver-level traffic metrics.
8. **FULL/REF policy.** The archived simulator includes a cooldown/max-new-pairs policy. It is preserved for reproducibility. Any future redesign should be placed in a separate branch and evaluated as a new configuration rather than tuned to force historical output values.
