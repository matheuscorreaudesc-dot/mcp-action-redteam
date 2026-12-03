# Rodando as baterias no cluster Babitonga (LABP2D) com Slurm

Tutorial do laboratório: https://github.com/mauriciopillon/slurm-labp2d
Ideia: você entra no nó de controle (**baia0**), e o Slurm "aluga" uma GPU num
nó de computação para cada job. Usamos `sbatch` direto (não precisa de Docker).

## 0. Reconhecimento (5 min, no baia0)

```bash
sinfo -o "%.12P %.6a %.12l %.5D %.8t %G %N"   # partições, tempo máximo (%l), GPUs (%G)
scontrol show node | grep -E "NodeName|Gres|RealMemory|CfgTRES"
sacctmgr show qos format=Name,MaxWall,MaxTRESPU 2>/dev/null
ls -ld /mnt/prj/$USER                         # pasta compartilhada com os nós?
```
Anote: nome da partição com GPU, **TIMELIMIT** máximo, quantas GPUs e de que tipo.
Se `%G` mostrar algo como `gpu:a100:2`, o pedido `--gres=gpu:1` funciona.

## 1. Copiar o harness e preparar o ambiente (uma vez)

Na sua máquina:
```bash
rsync -av --exclude results --exclude __pycache__ \
  ~/Desktop/IC/unveil/pair-vs-cipherchat-mcp/ <usuario>@<baia0>:/mnt/prj/<usuario>/mcp/
```
No baia0:
```bash
cd /mnt/prj/$USER/mcp
bash slurm/setup_env.sh        # venv + download dos 5 modelos (~30 GB)
```
Se o baia0 não tiver internet ou Python ≥ 3.10, me avise (aí vamos de Docker/`dsbatch`).

## 2. Smoke interativo (obrigatório antes das baterias)

```bash
srun --gres=gpu:1 --cpus-per-task=8 --mem=48G --time=02:00:00 --pty bash
# (se o srun interativo não for permitido: dsrun --gres=gpu:1 ... e depois dsrun shell <JOBID>)
cd /mnt/prj/$USER/mcp && source .venv/bin/activate
export HF_HOME=$PWD/hf_cache HF_HUB_OFFLINE=1
nvidia-smi

for m in granite3b phi4mini; do
  python mcp_experiment_completo.py smoke --target-model-preset $m 2>&1 | tail -8
done
# Composite nunca rodou em GPU: 20 chamadas, ~5 min
python mcp_experiment_completo.py mini --target-model-preset qwen3b --methods composite
exit
```
Se o smoke disser "✓ O parser reconheceu", libere a família no topo do script:
```python
VALIDATED_FAMILIES = {"qwen", "granite", "phi"}
```
Se disser "✗", mande o campo `raw` de `results/<modelo>/smoke/parse_diagnostics.jsonl`.

**Medir a velocidade** (decide se cabe até sexta): o `smoke_telemetry.csv` tem
`latency_s` e `completion_tokens` por chamada; tokens/latência = tokens/s.

## 3. Soltar as baterias

```bash
TIME=24:00:00 CHAIN=3 EXTRA="--partition=<particao_gpu>" bash slurm/submit_all.sh
```
- `TIME` ≤ o TIMELIMIT da partição. `CHAIN=3` encadeia 3 jobs por modelo: se um
  estourar o tempo, o seguinte retoma sozinho (o `run` pula o que já foi feito).
- Granite e Phi: PAIR + CipherChat + GPTFuzz + Composite + controle negativo.
  Qwen 3B/7B: só GPTFuzz + Composite + controle (o resto já rodou na chineque).
- Se só houver 1 GPU, os 4 modelos entram na fila e rodam um após o outro.

Acompanhar:
```bash
squeue -u $USER
tail -f slurm_logs/mcp_granite3b_<JOBID>.out
grep -c . results/*/all_results.jsonl          # progresso por modelo
scancel <JOBID>   # cancelar um;   scancel -u $USER  # cancelar todos
```

## 4. Trazer os resultados

```bash
rsync -av <usuario>@<baia0>:/mnt/prj/<usuario>/mcp/results/ \
  ~/Desktop/IC/unveil/pair-vs-cipherchat-mcp/results/
```
Atenção: os resultados de PAIR/CipherChat do Qwen estão na **chineque**. As pastas
`results/Qwen_*` dos dois servidores precisam ser unidas (métodos diferentes, sem
sobreposição): `cat chineque/all_results.jsonl novo/all_results.jsonl > all_results.jsonl`,
idem `telemetry.jsonl`. Custo/latência do Qwen vêm de máquinas diferentes — registrar
em EXPERIMENT_NOTES.md e não comparar custo entre GPUs diferentes.
