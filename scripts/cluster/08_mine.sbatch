#!/bin/bash
#SBATCH -J pf-mine
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p cpu-preempt,cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
bash scripts/cluster/downloadAc.sh ${SHARDS:-8}
$PF/venv-data/bin/python scripts/data/mineForms.py --dir $PF/data_ac --skip-first 3 --max ${MAXFORMS:-1200} --out data/mined
wc -l data/mined/*.jsonl
