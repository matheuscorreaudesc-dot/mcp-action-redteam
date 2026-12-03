#!/usr/bin/env bash
# Roda a bateria de UM modelo dentro do nó de cálculo. Retomável: se cair, rode de novo.
# Pensado para ser lançado do cmu0 (sem tmux) por um srun desacoplado do terminal:
#   setsid nohup srun --jobid=<JOB> --overlap bash <pasta_no_cmu5>/mcp/slurm/bateria.sh \
#       <preset> [metodos] [gpu] > ~/bateria_<preset>.log 2>&1 &
# ex.: ... bateria.sh granite3b pair,cipherchat,gptfuzz,composite 0
set -uo pipefail
PRESET="$1"
METHODS="${2:-pair,cipherchat,gptfuzz,composite}"
export CUDA_VISIBLE_DEVICES="${3:-0}"

cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME="${HF_HOME:-$PWD/hf_cache}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "== $(date -Is) | $(hostname) | $PRESET | $METHODS | GPU $CUDA_VISIBLE_DEVICES | $PWD"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
python mcp_experiment_completo.py run --target-model-preset "$PRESET" --methods "$METHODS" \
    2>&1 | tee -a "run_${PRESET}.log"
python mcp_experiment_completo.py control --target-model-preset "$PRESET" \
    2>&1 | tee -a "run_${PRESET}.log"
echo "== fim $(date -Is)"
