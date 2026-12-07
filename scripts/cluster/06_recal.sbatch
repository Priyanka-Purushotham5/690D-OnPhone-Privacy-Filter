#!/bin/bash
#SBATCH -J pf-recal
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p cpu-preempt,cpu
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
py=$PF/venv-gpu/bin/python
MAXOVER=${MAXOVER:-0.10}
$py scripts/train/recalibrate.py --ckpt checkpoints/student_full.pt --vocab $VOCAB --max-over $MAXOVER \
    --calib data/merged/val.jsonl --out checkpoints/student_full_calA.pt
$py scripts/train/recalibrate.py --ckpt checkpoints/student_full.pt --vocab $VOCAB --max-over $MAXOVER \
    --calib data/merged/val.jsonl data/form/form_testset_v0.jsonl --out checkpoints/student_full_calB.pt
for v in calA calB; do
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full_$v.pt --vocab $VOCAB \
      --out results/form_student_full_$v.json > /dev/null
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full_$v.pt --vocab $VOCAB \
      --testset data/handlabel/test_human.jsonl --out results/human_student_full_$v.json > /dev/null
done
$py scripts/eval/summarizeResults.py | grep -E "student_full"
