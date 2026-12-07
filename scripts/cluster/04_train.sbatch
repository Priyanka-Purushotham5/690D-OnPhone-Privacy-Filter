#!/bin/bash
#SBATCH -J pf-train
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
py=$PF/venv-gpu/bin/python
EPOCHS=${EPOCHS:-15}
mkdir -p checkpoints results
Run () {
  $py -m pf.train.train --train data/$2/train.jsonl --val data/$2/val.jsonl --vocab $VOCAB \
      --out checkpoints/student_$1.pt --epochs $EPOCHS ${@:3}
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_$1.pt --vocab $VOCAB --out results/form_student_$1.json
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_$1.pt --vocab $VOCAB \
      --testset data/$2/test.jsonl --out results/testapps_student_$1.json
}
Run full merged
Run teacher_only teacher
Run no_task merged --no-task
Run no_context merged --no-context
