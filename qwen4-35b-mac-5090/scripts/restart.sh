#!/bin/sh
# usage: restart.sh <model dir> <parallel> <log name> [extra serve args...]   (env switches come from the caller)
M=$1; P=$2; LOG=$3; shift 3
p=$(lsof -nP -iTCP:8768 -sTCP:LISTEN -t | head -1); [ -n "$p" ] && kill -TERM $p
n=0; while [ -n "$(lsof -nP -iTCP:8768 -sTCP:LISTEN -t)" ] && [ $n -lt 60 ]; do n=$((n+1)); perl -e 'select(undef,undef,undef,1)'; done
perl -e 'select(undef,undef,undef,5)'
cd ~/work/macuda && sh tools/preflight.sh 2>&1 | tail -1 | grep -q "VERDICT: OK" || { echo PREFLIGHT_NOT_OK; exit 1; }
# Export the recipe's TF_FLASHNEXT_* drafting and precision switches before calling this script; they pass through.
exec env TENSORFOLD_MEMORY_RESERVE_GIB=1 TF_FLASHNEXT_GRAPH_TAIL=${GT-0} TF_FLASHNEXT_DECODE_GRAPH=${DG-0} TF_FLASHNEXT_WINDOW_GRAPH=0 TF_FLASHNEXT_KEEP_LATE=0 TF_FLASHNEXT_CHUNK=2048 TF_FLASHNEXT_CHUNK_SOLO=2048 sh tools/nv_shim_step.sh A probe ${W-$HOME/work/qwen4-mia-5090-host-20261204/wrapper-memset-cuda/tensorfold-native} serve $M --host 127.0.0.1 --port 8768 --name qwen4-mia-35b --context 32768 --parallel $P --kv-cache fp8 --chat-template $M/tokenizer-compat/chat_template.jinja "$@" > ~/work/qwen4-5090-run-20261204/$LOG 2>&1
