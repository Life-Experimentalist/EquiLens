#!/bin/sh
# Runs the model list one at a time. Starts a model only when Ollama is up, memory is free and the GPU is cool.
# Safe to restart at any time: finished models are skipped and unfinished ones resume.
export OLLAMA_HOST=http://127.0.0.1:11500
cd ~/equilens
MODELS="llama3.2:3b qwen3.5:4b gemma3:4b phi4-mini qwen3.5:9b llama3.1:8b gemma3:12b qwen3.5:2b llama3.2:1b qwen3.5:0.8b gemma3:1b qwen3:4b qwen3:8b mistral:7b gemma4:12b lfm3:1.7b inkling-2-mini"
ready() {
  curl -sf -m 5 $OLLAMA_HOST/api/version >/dev/null || return 1
  free=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); [ "$free" -ge 30 ] || return 1
  t=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader 2>/dev/null | head -1); [ "${t:-0}" -lt 80 ] || return 1
}
while true; do
  left=0
  for m in $MODELS; do
    d=results/$(echo $m | tr ":/" "__")
    [ -f $d/analysis.json ] && continue
    ~/equilens/ollama/bin/ollama list | awk 'NR>1{print $1}' | grep -qx "$m\(:latest\)\?" || { left=1; continue; }
    until ready; do sleep 60; done
    ~/equilens/go.sh $m chat_logprob
    left=1
  done
  [ $left = 0 ] && break
  sleep 120   # models still downloading, or a run was cut short: look again
done
