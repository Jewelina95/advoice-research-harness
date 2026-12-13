#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
export PATH="$HOME/miniforge3/bin:$HOME/miniconda3/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
PYTHON="${ADVOICE_PYTHON:-python3}"
if [ -x ../.venv/bin/python ]; then PYTHON="$PWD/../.venv/bin/python"; fi
DS="$(/usr/bin/osascript -e 'set ds to choose from list {"PREPARE_DrivenData","PROCESS_2","TAUKADIAL","NCMMSC2021_AD","ADReSS_2020","ADReSSo_2021_diagnosis","DementiaBank_Pitt"} with prompt "本次仅运行一个已授权队列"' -e 'if ds is false then error number -128' -e 'return item 1 of ds')"
ROOT="$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "选择包含 data_audit 的本地非同步目录")')"
ART="$ROOT/artifacts"
if [ ! -d "$ART/$DS" ]; then
 ART="$(/usr/bin/osascript -e 'POSIX path of (choose folder with prompt "选择包含队列子目录的 artifacts 根目录")')"
fi
TIER="$(/usr/bin/osascript -e 'button returned of (display dialog "确认本轮数据来源" buttons {"取消","synthetic","local-research"} cancel button "取消")')"
MODE="$(/usr/bin/osascript -e 'button returned of (display dialog "选择监督基线或使用本地 GGUF 模型进行 Agent 评估" buttons {"取消","T + S","Agent"} cancel button "取消")')"
set --
if [ "$MODE" = Agent ]; then
 set -- --gguf
 while true; do
  MODEL="$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "按预定能力顺序选择下一个本地 GGUF 模型")')"
  set -- "$@" "$MODEL"
  MORE="$(/usr/bin/osascript -e 'button returned of (display dialog "同一实验内继续增加模型？" buttons {"取消","增加模型","完成"} cancel button "取消")')"
  [ "$MORE" = "完成" ] && break
 done
fi
BASE="$(/usr/bin/osascript -e 'button returned of (display dialog "是否使用预先提取的 mHuBERT、Whisper 嵌入作为强对照？" buttons {"取消","轻量基线","声学堆叠"} cancel button "取消")')"
if [ "$BASE" = "声学堆叠" ]; then
 MH="$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "选择 mHuBERT NPZ")')"
 WH="$(/usr/bin/osascript -e 'POSIX path of (choose file with prompt "选择 Whisper NPZ")')"
 set -- "$@" --audio "$MH" "$WH"
fi
OUT="$HOME/Library/Application Support/ADvoiceLocal/$DS-$(date +%Y%m%d-%H%M%S)"
echo "$DS  $TIER  $MODE  $BASE"
echo "本地输出 $OUT"
"$PYTHON" -B launch.py train "$ROOT" --dataset "$DS" --tier "$TIER" --artifacts "$ART" --output "$OUT" "$@"
/usr/bin/open "$OUT"
