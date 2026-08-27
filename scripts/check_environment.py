#!/usr/bin/env python3
import sys

def fail(msg):
    print(f"[FAIL] {msg}")
    raise SystemExit(1)

print(f"Python: {sys.version.split()[0]}")
try:
    import numpy as np
    print(f"NumPy: {np.__version__}")
except Exception as e:
    fail(f"NumPy unavailable: {e}")
try:
    import matplotlib
    print(f"Matplotlib: {matplotlib.__version__}")
except Exception as e:
    fail(f"Matplotlib unavailable: {e}")
try:
    import oqs
    print("oqs Python binding: available")
except Exception as e:
    fail(f"Could not import oqs: {e}")

try:
    kems = set(oqs.get_enabled_KEM_mechanisms()) if hasattr(oqs, 'get_enabled_KEM_mechanisms') else set(oqs.get_enabled_kem_mechanisms())
    sigs = set(oqs.get_enabled_sig_mechanisms()) if hasattr(oqs, 'get_enabled_sig_mechanisms') else set(oqs.get_enabled_SIG_mechanisms())
except Exception as e:
    fail(f"Could not enumerate OQS algorithms: {e}")

for alg, enabled in [('Kyber768', 'Kyber768' in kems), ('Dilithium3', 'Dilithium3' in sigs)]:
    print(f"{alg}: {'enabled' if enabled else 'NOT ENABLED'}")
    if not enabled:
        fail(f"{alg} is required for exact paper reproduction. Follow INSTALL.md and use liboqs 0.8.0.")
print("[OK] Q-Auth5G paper-reproduction environment looks usable.")
