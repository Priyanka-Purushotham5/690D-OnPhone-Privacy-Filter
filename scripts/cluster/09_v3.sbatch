#!/bin/bash
#SBATCH -J pf-v3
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
py=$PF/venv-gpu/bin/python
$py scripts/teacher/runTeacher.py --split train val --src data/mined --dst data/teacher_mined \
    --model ${MODEL:-Qwen/Qwen3-14B-AWQ} --quantization ${QUANT:-awq}
for s in train val; do
  $py scripts/data/mergeLabels.py --teacher data/teacher_mined/$s.jsonl --out data/mined_merged/$s.jsonl
done
mkdir -p data/mix3
cat data/merged/train.jsonl data/synthforms/train.jsonl data/mined_merged/train.jsonl > data/mix3/train.jsonl
cat data/merged/val.jsonl data/synthforms/val.jsonl data/mined_merged/val.jsonl > data/mix3/val.jsonl
wc -l data/mix3/*.jsonl
$py -m pf.train.train --train data/mix3/train.jsonl --val data/mix3/val.jsonl --vocab $VOCAB \
    --out checkpoints/student_full_v3.pt --epochs ${EPOCHS:-15}
$py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full_v3.pt --vocab $VOCAB --out results/form_student_full_v3.json > /dev/null
$py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full_v3.pt --vocab $VOCAB \
    --testset data/handlabel/test_human.jsonl --out results/human_student_full_v3.json > /dev/null
$py scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full_v3.pt --vocab $VOCAB \
    --testset data/merged/test.jsonl --out results/testapps_student_full_v3.json > /dev/null
ex=$PF/venv-export/bin/python
$ex -m pf.export.toLitert --ckpt checkpoints/student_full_v3.pt --tag v3 --out $PF/models
$ex -m pf.export.parity --ckpt checkpoints/student_full_v3.pt --dir $PF/models --tag v3 || true
$ex scripts/eval/evalTfliteForm.py --dir $PF/models --tag v3 --vocab $VOCAB --out results/form_tflite_v3.json
$py scripts/eval/summarizeResults.py | grep -E "student_full|_sf|_v3|teacher|tflite"
