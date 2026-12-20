#!/bin/sh
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
echo "Checking requirements. The first run takes a few minutes..."
.venv/bin/python -m pip install -q -r requirements.txt
if [ $# -eq 0 ]; then
    .venv/bin/python -m src.cli --all
else
    .venv/bin/python -m src.cli --input "$1"
fi
