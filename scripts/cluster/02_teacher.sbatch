#!/bin/bash
#SBATCH -J pf-teacher
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
export VLLM_WORKER_MULTIPROC_METHOD=spawn
MODEL=${MODEL:-Qwen/Qwen3-14B-AWQ}
QUANT=${QUANT:-awq}
MODE=${MODE:-form}
nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$MODE" = form ]; then
  $PF/venv-gpu/bin/python scripts/teacher/runTeacher.py --form --model $MODEL --quantization $QUANT
else
  $PF/venv-gpu/bin/python scripts/teacher/runTeacher.py --split train val test --model $MODEL --quantization $QUANT
  wc -l data/teacher/*.jsonl
fi
