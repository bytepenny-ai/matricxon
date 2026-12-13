#!/usr/bin/env bash
# Runs a Hugging Face GGUF model in the terminal: starts Matricxon if needed, pulls the model, opens a chat.
# Usage: scripts/run.sh hf.co/<owner>/<repo>[:<quant or file>] [-p "one prompt"] [--url http://host:8420]
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
[ -x .venv/bin/python ] || { echo "ERROR: no .venv here. Set up first: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2; exit 1; }
exec .venv/bin/python -m app.cli.run_model "$@"
