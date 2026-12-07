#!/bin/bash
#SBATCH -J pf-setup
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $(dirname $0)/common.sh 2>/dev/null || source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
for env in data det export; do
  if [ ! -x $PF/venv-$env/bin/python ]; then
    python -m venv $PF/venv-$env
    $PF/venv-$env/bin/pip install -q -U pip
    $PF/venv-$env/bin/pip install -q -r $REPO/requirements/$env.txt
  fi
  echo "venv-$env ready"
done
$PF/venv-export/bin/pip install -q ai-edge-quantizer ai-edge-litert numpy
$PF/venv-det/bin/python -m spacy download en_core_web_lg -q || true
$PF/venv-gpu/bin/python -c "
from huggingface_hub import hf_hub_download; import shutil
shutil.copy(hf_hub_download('nreimers/MiniLM-L6-H384-uncased','vocab.txt'), '$VOCAB'); print('vocab ok')"
bash $REPO/scripts/cluster/downloadAc.sh 3
echo SETUP DONE
