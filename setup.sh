#!/usr/bin/env bash
# One-time setup: uv virtualenv + dependencies + a check that everything works.
set -euo pipefail
cd "$(dirname "$0")"

# numpy 1.26 and torch 2.5.1 have no wheels for Python 3.13+.
uv venv --python 3.12 --clear .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python check_setup.py
echo
echo "Done. Next:"
echo "  source .venv/bin/activate"
echo "  python play.py"
