#!/usr/bin/env bash
# One-time setup: virtualenv + dependencies + a check that everything works.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
"$PY" -m venv .venv
# shellcheck disable=SC1091
. .venv/bin/activate
pip install --quiet --upgrade pip
pip install -r requirements.txt
pip install -e .
python check_setup.py
echo
echo "Done. Next:"
echo "  source .venv/bin/activate"
echo "  python play.py"
