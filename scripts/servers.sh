#!/usr/bin/env bash
# Start/stop the three local model servers: scripts/servers.sh start|stop|status [embed weak strong]
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/pids
BIN=.tools/llama/llama-server
# Prefer the NVIDIA card: on laptops the integrated GPU is often listed first.
[ $# -gt 0 ] && [ "$1" != start ] || : "${LLAMA_DEVICE:=$(LD_LIBRARY_PATH=.tools/llama $BIN --list-devices 2>/dev/null | grep -m1 NVIDIA | sed 's/^ *//; s/:.*//')}"
cmd=${1:-start}; shift || true
[ $# -gt 0 ] || set -- embed weak strong
for s in "$@"; do
  pidf=logs/pids/$s
  case $s in
    embed)  port=8090; args="-m models/bge-base-en-v1.5-f16.gguf --embedding --pooling cls -c 4096 -np 8 -b 4096 -ub 4096";;
    weak)   port=8091; args="-m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -c 16384 -np 8";;
    strong) port=8092; args="-m models/qwen2.5-3b-instruct-q4_k_m.gguf -c 16384 -np 8";;
  esac
  alive() { [ -f $pidf ] && kill -0 "$(cat $pidf)" 2>/dev/null; }
  case $cmd in
    start)
      alive || { LD_LIBRARY_PATH=.tools/llama setsid nohup $BIN $args -ngl 99 ${LLAMA_DEVICE:+--device $LLAMA_DEVICE} \
        --host 127.0.0.1 --port $port >logs/$s.log 2>&1 & echo $! >$pidf; }
      for _ in $(seq 90); do curl -sf 127.0.0.1:$port/health >/dev/null && break; alive || break; sleep 0.5; done
      curl -sf 127.0.0.1:$port/health >/dev/null && echo "$s ready on :$port" || { echo "$s FAILED, see logs/$s.log"; exit 1; };;
    stop) alive && kill "$(cat $pidf)" && echo "$s stopped"; rm -f $pidf;;
    status) alive && echo "$s running" || echo "$s stopped";;
  esac
done
