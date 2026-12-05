#!/usr/bin/env bash
# Creates (or updates) the project's Python virtual environment and installs
# everything listed in requirements.txt.
#
# Usage:
#   ./setup_venv.sh            # create .venv if missing, then install/update deps
#   ./setup_venv.sh --recreate # delete .venv and build it from scratch
#
# Environment overrides:
#   VENV_DIR=path   where to put the venv   (default: .venv in the repo root)
#   PYTHON=python3  which interpreter to use (default: python3)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON="${PYTHON:-python3}"
REQUIREMENTS="$REPO_ROOT/requirements.txt"

if [[ "${1:-}" == "--recreate" ]]; then
    echo ">> Removing existing venv at $VENV_DIR"
    rm -rf "$VENV_DIR"
fi

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "error: '$PYTHON' not found. Install Python 3 first." >&2
    exit 1
fi

# On Debian/Ubuntu the venv module ships separately (python3-venv).
if ! "$PYTHON" -c "import venv, ensurepip" >/dev/null 2>&1; then
    PYVER="$("$PYTHON" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    echo "error: Python's venv/ensurepip modules are missing." >&2
    echo "       On Ubuntu/Debian run:  sudo apt install python${PYVER}-venv" >&2
    exit 1
fi

if [[ ! -d "$VENV_DIR" ]]; then
    echo ">> Creating venv at $VENV_DIR"
    "$PYTHON" -m venv "$VENV_DIR"
else
    echo ">> Using existing venv at $VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

echo ">> Upgrading pip"
pip3 install --upgrade pip

echo ">> Installing requirements from $REQUIREMENTS"
pip3 install -r "$REQUIREMENTS"

echo
echo "Done. Activate the venv with:"
echo "    source ${VENV_DIR#"$REPO_ROOT"/}/bin/activate"
