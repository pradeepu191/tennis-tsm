#!/usr/bin/env bash
# Fresh-clone entry point. Use REPRO_PYTHON to reuse a prepared environment.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-saved}
case "$mode" in
    saved|full) if [ "$#" -gt 0 ]; then shift; fi ;;
    -h|--help) exec "${PYTHON:-python3}" scripts/reproduce.py --help ;;
    *) echo "Usage: bash scripts/reproduce.sh [saved|full] [options]" >&2; exit 2 ;;
esac
if [ -n "${REPRO_PYTHON:-}" ]; then
    py="$REPRO_PYTHON"
else
    # A dry run needs only the standard library and must not install anything.
    for arg in "$@"; do
        if [ "$arg" = "--dry-run" ]; then
            exec "${PYTHON:-python3}" scripts/reproduce.py "$mode" "$@"
        fi
    done
    env_dir="${REPRO_VENV:-.venv-reproduce}"
    if [ ! -x "$env_dir/bin/python" ]; then
        "${PYTHON:-python3}" -m venv "$env_dir"
    fi
    py="$env_dir/bin/python"
    requirements=requirements-results.txt
    if [ "$mode" = full ]; then requirements=requirements.txt; fi
    "$py" -m pip install -r "$requirements"
fi
exec "$py" scripts/reproduce.py "$mode" "$@"
