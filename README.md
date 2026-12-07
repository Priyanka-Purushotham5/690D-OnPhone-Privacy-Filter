# Task-Aware On-Device Privacy Filtering for Mobile GUI Agents

**ECE 690OD: On-Device Deep Learning, UMass Amherst, Fall 2026**
Priyanka Purushotham · Rohit Bangalore Vijaya

- Paper: [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source in [`paper/`](paper/))
- Demo video: **ADD YOUTUBE LINK**

Mobile GUI agents send the phone's screen (the Android accessibility tree) to a cloud LLM at every step,
including names, emails, balances and messages the task does not need. This project is a small model that runs
**on the phone** and, given the screen and the user's task, hides every item that is **sensitive and not needed
for the task** before anything leaves the device.

```
accessibility tree + task ──► serialize items ──► item encoder (MiniLM, int8, cached per item)
                                                        │
                                                        ▼
                         cloud agent ◄── hide if sensitive ∧ ¬needed ◄── screen layer (2-layer transformer, int8)
```

## Results

Human-reviewed test set: 186 screens from apps never seen in training, 4,842 items.

| Method | Leakage ↓ | Contextual leakage ↓ | Over-redaction ↓ | F1 ↑ |
|---|---|---|---|---|
| Presidio | 0.39 | 0.19 | 0.23 | 0.22 |
| GLiNER-PII-edge | 0.37 | 0.47 | 0.27 | 0.23 |
| **Base student (ours, 25M params, int8)** | **0.22** | **0.29** | **0.035** | **0.80** |
| Base+Forms student (ours, + synthetic forms) | 0.19 | 0.31 | 0.039 | 0.76 |
| Teacher, Qwen3-14B-AWQ | 0.18 | 0.28 | 0.018 | 0.86 |

Leakage is the share of should-hide items that were shown. Over-redaction is the share of task-needed items that were hidden.

**Ablations** (human test set, F1): full 0.80 · without fake-PII label repair 0.75 · without screen context 0.66 ·
without task input 0.79.
**Form Lab web form, over-redaction:** Base 0.545 → Base+Forms 0.250; Base+Forms without the task input stays at 0.545.

**Quantization (Form Lab):** int8 matches fp32 (F1 0.926 vs 0.926, encoder cosine 0.9993). It is 3.8× smaller
(89.9 → 23.5 MB). Int4 raises over-redaction from 0.25 to 0.43.

**On a Nothing Phone (2a)** (Dimensity 7200 Pro, Android 16, int8, CPU), over 91 runs:

| Measurement | Value |
|---|---|
| New screen | 776 ms (median) |
| Cached screen | 49 ms (median) |
| Memory (PSS) | 188 MB |
| CPU | 38% mean |

## What we implemented vs. what comes from libraries

The novel parts are written by us. Libraries are used only for infrastructure: tensors and autograd, pretrained
MiniLM weights, LLM serving, TFLite conversion and runtime, fake-data generation, and the two baselines.

| Our contribution | Where |
|---|---|
| Task-aware formulation: two heads, *sensitive* (6 classes) and *needed*, with the rule "hide ⇔ sensitive ∧ ¬needed" | `pf/model/student.py`, `pf/eval/metrics.py` |
| Two-level student for incremental inference: per-item encoder whose outputs are cached, plus a screen-level transformer with task/summary tokens, type embeddings and layout features | `pf/model/student.py`, `pf/model/features.py`, `pf/data/serialize.py` |
| Item serialization as a sentence pair (item, local context) so the encoder links a value to its field label | `pf/data/serialize.py`, `pf/tokenize.py` |
| Distillation pipeline: teacher prompt, soft labels from token log-probabilities, JSON validation and retry | `prompts/teacher_prompt_v1.txt`, `pf/teacher/label.py`, `scripts/teacher/runTeacher.py` |
| Fake-PII augmentation with span-level label repair (injected values are known to be sensitive) | `pf/data/synthPii.py`, `scripts/data/mergeLabels.py` |
| Synthetic web-form generator with task-dependent rule labels, used to fix the form domain gap | `pf/data/synthForms.py`, `scripts/data/buildSynthForms.py` |
| Training: class-weighted KL + BCE, per-epoch threshold calibration, folding the thresholds into the head biases so the phone uses a fixed 0.5 rule | `pf/train/train.py`, `scripts/train/recalibrate.py` |
| Metrics: leakage, contextual leakage, over-redaction, bootstrap CIs over screens | `pf/eval/metrics.py` |
| Export of the two models as separate fixed-shape LiteRT graphs (fp32 / int8 / int4) and a parity check against PyTorch | `pf/export/toLitert.py`, `pf/export/parity.py` |
| On-device runtime in Java: WordPiece tokenizer matching the Hugging Face Rust normalizer, serializer, screen builder, encoder with LRU cache, filter, AccessibilityService overlay | `android/privacyfilter/` |
| Java ↔ Python parity tests (tokens, segments, encoder inputs, layout rows, screens) | `android/privacyfilter/src/test/` |
| Evaluation sets: Form Lab rule labels, human-review tool | `pf/data/formLabels.py`, `tools/labelTool.html` |
| Phone measurement over adb: latency from logcat, memory, CPU, battery | `scripts/device/phoneMeasure.py` |

| Library | Used for |
|---|---|
| PyTorch, Hugging Face `transformers` | Training, pretrained MiniLM-L6 weights, reference tokenizer |
| vLLM + Qwen3-14B-AWQ | Serving the teacher |
| `ai-edge-torch`, `ai-edge-quantizer`, LiteRT | PyTorch → TFLite conversion, weight quantization, Android runtime |
| Faker | Fake names, emails, phone numbers |
| Presidio, GLiNER (`knowledgator/gliner-pii-edge-v1.0`) | Baselines only |

## Repository layout

```
pf/                     Python package
  data/                 AndroidControl reader, app-level split, serialization, fake PII, synthetic forms, Form Lab labels
  teacher/              Teacher labelling with vLLM
  model/                Student (item encoder + screen layer), layout features, checkpoint loading
  train/                Training, calibration, threshold folding
  eval/                 Metrics and baselines
  export/               LiteRT export and parity
  runtime/              Python LiteRT filter with item cache (laptop demo)
scripts/
  data/                 Build pilot data and synthetic forms, mine forms, merge labels, apply hand labels
  teacher/              Run the teacher and the rule detectors
  train/                Threshold recalibration
  eval/                 Evaluate the student and baselines, summarize results
  export/               LiteRT CPU benchmark, Android contract fixtures
  device/               Phone measurement over adb, laptop demo
  cluster/              Slurm jobs that ran the full pipeline on the Unity cluster, in order 00-09
android/privacyfilter/  Android library: Java/Kotlin on-device filter and parity tests
configs/                Shared schema (classes, shapes) between Python and Android
prompts/                Teacher prompt
requirements/           One requirements file per environment
data/                   Form Lab test set, a captured screen used by the tests, human-review files
tools/                  Labelling page and the need-label pre-fill script
tests/                  Python unit tests
paper/                  Workshop paper (LaTeX + PDF)
results/                Result JSON files
models/                 Deployed int8 models and vocabulary
```

**Code conventions.** Variables, parameters, attributes and constants are camelCase; functions and methods are
PascalCase; classes are PascalCase. Names fixed by outside APIs keep their original form: `forward` (PyTorch),
`main` and Android/Java overrides (`onAccessibilityEvent`, `onServiceConnected`), pytest's `tmp_path` fixture, keyword
arguments of library calls, Android resource file names, and command-line flags (`--n-train`). Data files keep
their snake_case JSON keys, so existing data, checkpoints and results load unchanged
(`pf.schema.SnakeKeys`/`CamelKeys`, `pf.model.student.LoadCheckpoint`).

## Setup

Python 3.12. Each stage has its own requirements file, because vLLM and the TFLite exporter pin different versions:

| File | Stage |
|---|---|
| `requirements/base.txt` | Training, evaluation, tests |
| `requirements/data.txt` | AndroidControl reading, synthetic data |
| `requirements/det.txt` | Presidio and GLiNER baselines |
| `requirements/export.txt` | LiteRT export (`ai-edge-torch` 0.7.2, `torch` 2.9.1) |

```bash
pip install -r requirements/base.txt
python -m pytest -q          # 21 tests (pytest.ini sets the test naming)
```

## Reproducing the pipeline

All experiments ran on the Unity cluster with the jobs in `scripts/cluster/`. Set `PF` to a work directory
(default: our course directory), then submit the jobs from the repository root in order:

| Job | What it does |
|---|---|
| `00_setup.sbatch` | Virtual environments, MiniLM vocabulary, first 3 AndroidControl shards |
| `01_pilot.sbatch` | Pilot screens with one fake-PII copy each, split 80/10/10 by app |
| `02_teacher.sbatch` | Teacher labels (`MODE=form` scores the teacher on Form Lab; `MODE=pilot` labels the splits) |
| `03_detectors.sbatch` | Detector votes and label merge (teacher + span-level fake-PII repair) |
| `04_train.sbatch` | Student v1 and ablations (`no_task`, `no_context`, `teacher_only`), evaluation |
| `05_export.sbatch` | TFLite fp32/int8/int4, parity, Form Lab accuracy per precision, CPU benchmark |
| `06_recal.sbatch` | Threshold recalibration study (validation only vs. validation + Form Lab) |
| `07_train_forms.sbatch` | Student v2 with 1,200 synthetic forms, no-task ablation, export of v2 |
| `08_mine.sbatch`, `09_v3.sbatch` | Optional: mine real form-like screens and train v3 (not reported in the paper) |

Example: `sbatch scripts/cluster/04_train.sbatch`.

### Human-reviewed test set

1. The test split was pre-filled: sensitivity from the teacher, and need labels written by an LLM (Claude) from
   written rules (`tools/prefillNeedLabels.py`).
2. One annotator reviewed every screen in `tools/labelTool.html` and changed 3 of 4,777 need labels.
3. To measure anchoring, the annotator also labelled 30 random screens (`data/human_test/blind_check_30.jsonl`)
   without the pre-fill.
4. Build and evaluate the test set:

```bash
python scripts/data/applyHandLabels.py --screens data/teacher/test.jsonl --labels hand_labels.json \
    --out data/handlabel/test_human.jsonl
python scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full.pt --vocab models/vocab.txt \
    --testset data/handlabel/test_human.jsonl --out results/human_student_full.json
python scripts/eval/runFormBaselines.py --testset data/handlabel/test_human.jsonl --out results/human_baselines.json
```

## Running on Android

`android/privacyfilter/` is a drop-in module. We integrated it into Rohit's TreeInspector app.

1. Copy `src/main/java/edu/umass/privacyfilter/` and the `res/` files into the app.
2. Add the service from `AndroidManifest.snippet.xml` and the LiteRT dependency from `build.gradle.snippet.kts`.
   The `.tflite` files must stay uncompressed.
3. Put `item_encoder_v1_int8.tflite`, `screen_layer_v1_int8.tflite` and `vocab.txt` in `app/src/main/assets/`.
   The deployed v2 weights are shipped under these file names; copy `models/*_v2_int8.tflite` and rename `v2` to `v1`.
4. Enable **Privacy filter** under Settings → Accessibility. The overlay shows the filtered tree and the latency
   per screen.

Java parity check (no Android device needed):

```bash
cd android/privacyfilter
mkdir -p /tmp/pfc && javac -d /tmp/pfc $(ls src/main/java/edu/umass/privacyfilter/*.java | grep -v PrivacyFilter.java) src/test/java/edu/umass/privacyfilter/*.java
R=src/test/resources/parity
java -cp /tmp/pfc edu.umass.privacyfilter.ParityCheck $R/vocab_test.txt $R/tok_cases.tsv $R/screens.tsv
java -cp /tmp/pfc edu.umass.privacyfilter.BuildCheck $R/build.tsv
```

Phone measurements (adb, phone connected over USB):

```bash
python scripts/device/phoneMeasure.py --package <app package> --seconds 90 --out results/phone_results.json
```

## Data and labels

- [AndroidControl](https://github.com/google-research/google-research/tree/master/android_control)
  provides the screens. They are downloaded by `scripts/cluster/downloadAc.sh` and are not in this repository.
- All personal data in Form Lab, the synthetic forms and the fake-PII copies is generated.
- The test labels were pre-filled by LLMs and reviewed by one person. The paper reports this and the
  blind-check agreement.

## Team contributions

- **Rohit Bangalore Vijaya:** TreeInspector accessibility app, Form Lab page, Android integration of the LiteRT
  models and overlay, on-device measurements, demo video.
- **Priyanka Purushotham:** Data pipeline and labels, teacher labelling, metrics and baselines, student
  architecture and training, export and quantization, Java tokenizer/serializer, parity tests, human-reviewed
  test set, cluster experiments.
