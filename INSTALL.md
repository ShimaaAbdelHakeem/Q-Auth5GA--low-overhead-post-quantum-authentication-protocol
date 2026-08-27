# Installation

Q-Auth5G uses the Open Quantum Safe (OQS) Python bindings and the `liboqs` C library for post-quantum cryptography. The published experiments used **Python 3.11.5**, **liboqs 0.8.0**, `Dilithium3`, and `Kyber768`.

## Recommended: paper-reproduction environment on Ubuntu

The following path is intended for reproducing the published implementation as closely as possible.

### 1. Install system packages

```bash
sudo apt update
sudo apt install -y git cmake ninja-build build-essential libssl-dev \
    python3 python3-venv python3-pip
```

### 2. Build and install liboqs 0.8.0

```bash
cd ~
git clone --branch 0.8.0 --depth 1 https://github.com/open-quantum-safe/liboqs.git
cmake -S liboqs -B liboqs/build \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_PREFIX=$HOME/.local
cmake --build liboqs/build --parallel
cmake --install liboqs/build
```

Expose the shared library:

```bash
export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"
export OQS_INSTALL_PATH="$HOME/.local"
```

To make those variables persistent:

```bash
echo 'export LD_LIBRARY_PATH="$HOME/.local/lib:$LD_LIBRARY_PATH"' >> ~/.bashrc
echo 'export OQS_INSTALL_PATH="$HOME/.local"' >> ~/.bashrc
source ~/.bashrc
```

### 3. Create the Python environment

```bash
cd Q-Auth5G-Reproducibility
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements-paper.txt
```

If the PyPI installation of the old wrapper is unavailable on your platform, use its matching source tag:

```bash
git clone --branch 0.8.0 --depth 1 https://github.com/open-quantum-safe/liboqs-python.git
pip install ./liboqs-python
```

### 4. Verify the PQC environment

```bash
python scripts/check_environment.py
```

The check should confirm that `Kyber768` and `Dilithium3` are enabled.

## Current OQS releases

Current OQS releases increasingly use the standardized names **ML-KEM** and **ML-DSA**. This repository intentionally retains `Kyber768` and `Dilithium3` because those are the mechanisms used by the published 2026 Q-Auth5G experiments. Do not silently change the algorithms if your goal is exact paper reproduction.

For new research rather than exact reproduction, porting the simulator to ML-KEM/ML-DSA is recommended as a separate version and the resulting sizes/timings should be reported as new results.

## ProVerif

Formal verification is independent of the Python simulator. On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install -y opam graphviz
opam init -y
# Load the opam environment into the current shell
eval "$(opam env)"
opam update
opam install -y proverif
```

If `opam: command not found` appears, install `opam` first as shown above. After installation:

```bash
proverif --version
proverif formal/qauth5g_security_full_v4.pv
```

The historical output used in the audit is retained at:

```text
formal/qauth5g_proverif_output_20260418_174017.txt
```

## Other Python dependencies

`numpy` is used for mobility and numerical aggregation, `matplotlib` for figures, and `cryptography` for classical-comparison benchmarking. Jupyter is not required for the cleaned scripts; the original notebooks are retained only under `notebooks/provenance/`.
