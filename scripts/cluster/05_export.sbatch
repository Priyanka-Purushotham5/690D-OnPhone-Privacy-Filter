#!/bin/bash
#SBATCH -J pf-export
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p cpu
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
py=$PF/venv-export/bin/python
CKPT=${CKPT:-checkpoints/student_full.pt}
TAG=${TAG:-v1}
outDir=$PF/models
$py -m pf.export.toLitert --ckpt $CKPT --tag $TAG --out $outDir
$py -m pf.export.parity --ckpt $CKPT --dir $outDir --tag $TAG || true
$py scripts/eval/evalTfliteForm.py --dir $outDir --tag $TAG --vocab $VOCAB --out results/form_tflite_$TAG.json
$py scripts/export/benchLitert.py --dir $outDir --tag $TAG --threads 4 > results/bench_unity_cpu_$TAG.json
cp $VOCAB configs/schema.json $outDir/ && ls -la $outDir
