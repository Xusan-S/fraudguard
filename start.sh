#!/usr/bin/env bash
# FraudGuard, macOS / Linux: install everything and start the app with one command.
#   ./start.sh           the app at http://127.0.0.1:8000
#   ./start.sh --demo    + the step-by-step demo presentation
# Finds Python 3.11-3.13 (installs 3.11 with Homebrew on macOS if there is none), then runs start.py.
set -euo pipefail
cd "$(dirname "$0")"

ok() { "$1" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; }

PY=""
for c in python3.11 python3.12 python3.13 python3 python; do
  if command -v "$c" >/dev/null 2>&1 && ok "$c"; then PY="$c"; break; fi
done

if [ -z "$PY" ]; then
  if [ "$(uname)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    echo "==> Python 3.11-3.13 not found, installing python@3.11 with Homebrew"
    brew install python@3.11
    PY="$(brew --prefix python@3.11)/bin/python3.11"
  else
    echo "Python 3.11, 3.12 or 3.13 is needed (3.14 is not supported by the pinned torch)."
    echo "  macOS:  install Homebrew (https://brew.sh), then run this script again"
    echo "          or the installer from https://www.python.org/downloads/release/python-3119/"
    echo "  Linux:  sudo apt install python3.11 python3.11-venv   (or your distro's equivalent)"
    exit 1
  fi
fi

exec "$PY" start.py "$@"
