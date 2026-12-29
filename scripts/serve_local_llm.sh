#!/usr/bin/env bash
# Local OpenAI-compatible LLM server for the CGC LLM hooks (research only).
#
# Machine notes (2026-11-04): 4x V100-32GB (sm_70) shared with other jobs.
# Only the vllm141 env (torch 2.9.1+cu128) still ships sm_70 kernels; the base
# env's cu130 torch does not.  AWQ/Marlin need sm_75+/sm_80+, so a GPTQ
# checkpoint with the legacy exllama kernel in float16 is used.
#
# The GPUs are shared, so the server takes a small fixed slice of each card
# (MEM_FRACTION of total memory) and splits the model across cards when no
# single card has room.  The cards only connect through PCIe across CPU
# sockets (nvidia-smi topo: SYS), so pipeline parallelism (one activation
# hand-off per token) is used instead of tensor parallelism (an all-reduce in
# every layer).  Check nvidia-smi first; never evict other jobs.
#
# Usage: GPU=0,3 PP=2 MEM_FRACTION=0.25 scripts/serve_local_llm.sh
set -euo pipefail

MODEL_DIR=${MODEL_DIR:-"/media/abc/One Touch/ljp/llm_models/Qwen3-14B-GPTQ-Int4"}
SERVED_NAME=${SERVED_NAME:-qwen3-14b-gptq}
GPU=${GPU:-0,3}
TP=${TP:-1}
PP=${PP:-2}
PORT=${PORT:-8848}
MEM_FRACTION=${MEM_FRACTION:-0.25}
MAX_LEN=${MAX_LEN:-8192}
VLLM_ENV=${VLLM_ENV:-/home/abc/Mjm/miniconda3/envs/vllm141}

export CUDA_VISIBLE_DEVICES="$GPU"
exec "$VLLM_ENV/bin/vllm" serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host 127.0.0.1 --port "$PORT" \
  --dtype float16 --quantization gptq \
  --tensor-parallel-size "$TP" --pipeline-parallel-size "$PP" \
  --gpu-memory-utilization "$MEM_FRACTION" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs 16 \
  --seed 0
