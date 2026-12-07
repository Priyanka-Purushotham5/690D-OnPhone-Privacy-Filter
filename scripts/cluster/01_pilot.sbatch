#!/bin/bash
#SBATCH -J pf-pilot
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
SCREENS=${SCREENS:-3000}
$PF/venv-data/bin/python scripts/data/buildPilotData.py --glob "$PF/data_ac/android_control*" --screens $SCREENS --variants 1
wc -l data/pilot/*.jsonl
