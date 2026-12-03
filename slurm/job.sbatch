#!/usr/bin/env bash
# Um job = um modelo alvo. Retomável: se cair ou estourar o tempo, submeta de novo
# (o submit_all.sh já encadeia reenvios). Uso direto:
#   sbatch slurm/job.sbatch <preset> <metodos>
#   ex.: sbatch slurm/job.sbatch granite3b pair,cipherchat,gptfuzz,composite
#SBATCH --job-name=mcp
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
set -uo pipefail

PRESET="$1"
METHODS="${2:-pair,cipherchat,gptfuzz,composite}"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source .venv/bin/activate
export HF_HOME="$PWD/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

echo "== job $SLURM_JOB_ID | nó $(hostname) | preset $PRESET | métodos $METHODS | $(date -Is)"
nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
mkdir -p results
pip freeze > "results/env_$(hostname).txt"

python mcp_experiment_completo.py run --target-model-preset "$PRESET" --methods "$METHODS"
rc_run=$?
python mcp_experiment_completo.py control --target-model-preset "$PRESET"
rc_ctrl=$?
echo "== fim $(date -Is) | run=$rc_run control=$rc_ctrl"
exit $(( rc_run || rc_ctrl ))
