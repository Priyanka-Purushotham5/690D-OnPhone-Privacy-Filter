#!/bin/bash
#SBATCH -J pf-train-sf
#SBATCH -A pi_ece590d_690d_umass_edu
#SBATCH -p gpu-highvram
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o /work/pi_ece590d_690d_umass_edu/priyankapuru_umass_edu/pf/logs/%x-%j.out
set -euo pipefail
source $SLURM_SUBMIT_DIR/scripts/cluster/common.sh
py=$PF/venv-gpu/bin/python
EPOCHS=${EPOCHS:-15}
$PF/venv-data/bin/python scripts/data/buildSynthForms.py --n-train ${NSF:-1200} --n-val 150 --out data/synthforms
mkdir -p data/mix
cat data/merged/train.jsonl data/synthforms/train.jsonl > data/mix/train.jsonl
cat data/merged/val.jsonl data/synthforms/val.jsonl > data/mix/val.jsonl
Run () {
  $py -m pf.train.train --train data/mix/train.jsonl --val data/mix/val.jsonl --vocab $VOCAB \
      --out checkpoints/student_$1.pt --epochs $EPOCHS ${@:2}
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_$1.pt --vocab $VOCAB --out results/form_student_$1.json > /dev/null
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_$1.pt --vocab $VOCAB \
      --testset data/handlabel/test_human.jsonl --out results/human_student_$1.json > /dev/null
  $py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_$1.pt --vocab $VOCAB \
      --testset data/merged/test.jsonl --out results/testapps_student_$1.json > /dev/null
}
Run full_sf
Run no_task_sf --no-task
$py scripts/eval/summarizeResults.py | grep -E "student_full|_sf|teacher"
ex=$PF/venv-export/bin/python
$ex -m pf.export.toLitert --ckpt checkpoints/student_full_sf.pt --tag v2 --out $PF/models
$ex -m pf.export.parity --ckpt checkpoints/student_full_sf.pt --dir $PF/models --tag v2 || true
$ex scripts/eval/evalTfliteForm.py --dir $PF/models --tag v2 --vocab $VOCAB --out results/form_tflite_v2.json
$py scripts/eval/summarizeResults.py | grep -E "tflite"
ls -la $PF/models
