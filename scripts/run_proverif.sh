#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v proverif >/dev/null 2>&1 || { echo "ProVerif not found. Follow INSTALL.md." >&2; exit 1; }
proverif formal/qauth5g_security_full_v4.pv
