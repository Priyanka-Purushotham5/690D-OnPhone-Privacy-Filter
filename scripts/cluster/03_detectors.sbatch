#!/bin/bash
#SBATCH -J pf-detect
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
$PF/venv-det/bin/python scripts/teacher/runDetectors.py --device 0 \
  --screens data/teacher/train.jsonl data/teacher/val.jsonl data/teacher/test.jsonl --out data/teacher/detectors.json
for s in train val test; do
  $PF/venv-gpu/bin/python scripts/data/mergeLabels.py --teacher data/teacher/$s.jsonl \
    --detectors data/teacher/detectors.json --out data/merged/$s.jsonl
done
