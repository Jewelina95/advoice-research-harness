#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="$HOME/miniforge3/bin:$HOME/miniconda3/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
PYTHON="${ADVOICE_PYTHON:-python3}"
if [ -x ../.venv/bin/python ]; then PYTHON="$PWD/../.venv/bin/python"; fi
OUT="$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "选择已锁定的实验目录，必须包含 READY.json 和 plan.json")')"
"$PYTHON" -B launch.py test "$OUT"
/usr/bin/open "$OUT"
