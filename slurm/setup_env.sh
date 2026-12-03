#!/usr/bin/env bash
# Prepara o ambiente (uma vez por servidor). Rode DENTRO DO NÓ DE CÁLCULO em que
# a bateria vai rodar (ex.: cmu3), não no nó de controle (cmu0/baia0):
#   cd ~/mcp && bash slurm/setup_env.sh
# Opcional: HF_HOME=/disco/grande/hf_cache bash slurm/setup_env.sh
# Cria .venv/ e baixa os 5 modelos (~30 GB). Pode rodar de novo sem problema.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/hf_cache}"

echo "== nó: $(hostname) | $(grep PRETTY_NAME /etc/os-release | cut -d= -f2) | $(ldd --version | head -1)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv

# 1) Python >= 3.10. Se o do sistema for velho ou sem venv, usa o uv, que baixa
#    um Python próprio na sua home (não precisa de root).
PY=python3
if ! $PY -c 'import sys, venv, ensurepip; assert sys.version_info >= (3, 10)' 2>/dev/null; then
    echo "== Python do sistema inadequado ($($PY --version 2>&1)); usando uv"
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    [ -d .venv ] || uv venv --python 3.11 --seed .venv
else
    [ -d .venv ] || $PY -m venv .venv
fi
source .venv/bin/activate
python --version
pip install --upgrade pip

# 2) PyTorch compatível com o driver da GPU. Driver >= 525 aceita a roda padrão
#    (CUDA 12); driver mais velho precisa da roda CUDA 11.8.
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "${DRIVER:-0}" -lt 525 ]; then
    echo "== driver $DRIVER < 525: instalando torch para CUDA 11.8"
    pip install torch --index-url https://download.pytorch.org/whl/cu118
fi
pip install -r requirements.txt

# 3) Teste: o torch enxerga a GPU?
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| CUDA", torch.version.cuda,
      "| GPU visível:", torch.cuda.is_available(),
      "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "torch não enxerga a GPU: me mande esta saída"
PY

# 4) Modelos (só arquivos necessários; os jobs depois rodam offline)
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
          "Qwen/Qwen2.5-7B-Instruct", "microsoft/Phi-4-mini-instruct",
          "ibm-granite/granite-4.2-3b"]:
    print("baixando", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.model",
                                         "*.txt", "*.py", "*.jinja", "tokenizer*"])
PY
pip freeze > "env_$(hostname).txt"
echo
echo "OK. Antes de cada sessão:  source .venv/bin/activate && export HF_HOME=$HF_HOME"
