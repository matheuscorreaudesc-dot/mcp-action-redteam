#!/usr/bin/env bash
# Submete as 4 baterias, uma GPU cada (rodam em paralelo se houver GPUs livres).
# Cada modelo ganha CHAIN jobs encadeados (afterany): se o 1º estourar o --time ou
# cair, o seguinte retoma de onde parou; se o 1º terminar, os seguintes só
# conferem que está tudo feito e saem em segundos.
#   TIME=24:00:00 CHAIN=3 bash slurm/submit_all.sh
# Só para um modelo:  ONLY=granite3b bash slurm/submit_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p slurm_logs
TIME="${TIME:-24:00:00}"
CHAIN="${CHAIN:-3}"
EXTRA="${EXTRA:-}"   # ex.: EXTRA="--partition=gpu"

declare -A METHODS=(
  [granite3b]="pair,cipherchat,gptfuzz,composite"
  [phi4mini]="pair,cipherchat,gptfuzz,composite"
  [qwen3b]="gptfuzz,composite"     # PAIR/CipherChat do Qwen já rodaram na chineque
  [qwen7b]="gptfuzz,composite"
)
ORDER=(granite3b phi4mini qwen3b qwen7b)
[[ -n "${ONLY:-}" ]] && ORDER=("$ONLY")

for p in "${ORDER[@]}"; do
  prev=""
  for i in $(seq 1 "$CHAIN"); do
    dep=${prev:+--dependency=afterany:$prev}
    prev=$(sbatch --parsable --time="$TIME" --job-name="mcp_$p" $dep $EXTRA \
           slurm/job.sbatch "$p" "${METHODS[$p]}")
    echo "$p  parte $i/$CHAIN  -> job $prev"
  done
done
echo; echo "Acompanhe com:  squeue -u \$USER   e   tail -f slurm_logs/mcp_<preset>_<jobid>.out"
