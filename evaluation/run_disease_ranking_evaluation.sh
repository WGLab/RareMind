#!/usr/bin/env bash
set -euo pipefail

# CPU-only wrapper. Run from any directory; all user paths are forwarded to
# evaluate_disease_ranking.py unchanged.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "${SCRIPT_DIR}/evaluate_disease_ranking.py" "$@"
