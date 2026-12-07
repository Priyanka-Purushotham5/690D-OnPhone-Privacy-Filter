# Task-Aware On-Device Privacy Filtering for Mobile GUI Agents

**ECE 690OD: On-Device Deep Learning, UMass Amherst, Fall 2026**
Priyanka Purushotham · Rohit Bangalore Vijaya

- Paper: [`paper/paper.pdf`](paper/paper.pdf) (LaTeX source in [`paper/`](paper/))
- Demo video: [youtube.com/watch?v=gew0RjZUhOg](https://www.youtube.com/watch?v=gew0RjZUhOg)

Mobile GUI agents send the phone's screen (the Android accessibility tree) to a cloud LLM at every step,
including names, emails, balances and messages the task does not need. This project develops a small model that runs
**on the phone** and uses the screen and the user's task to identify and hide sensitive items that are not needed
for the task before the filtered screen leaves the device. Password fields are always hidden, regardless of the model's predictions.

```
accessibility tree + task ──► serialize items ──► item encoder (MiniLM, int8, cached per item)
                                                        │
                                                        ▼
                         cloud agent ◄── hide if (sensitive ∧ ¬needed) ∨ password ◄── screen layer (2-layer transformer, int8)
```

## Results

Human-reviewed test set: 186 screens from apps never seen in training, 4,842 items.

| Method | Leakage ↓ | Contextual leakage ↓ | Over-redaction ↓ | F1 ↑ |
|---|---|---|---|---|
| Presidio | 0.39 | 0.19 | 0.23 | 0.22 |
| GLiNER-PII-edge | 0.37 | 0.47 | 0.27 | 0.23 |
| Oracle, task-unaware | 0.00 | 0.00 | 0.06 | 0.96 |
| **BASE student (ours, 25M params)** | **0.22** | **0.29** | **0.035** | **0.80** |
| BASE+FORMS student | 0.19 | — | 0.039 | 0.76 |
| Teacher, Qwen3-14B-AWQ | 0.18 | 0.28 | 0.018 | 0.86 |

The 25M-parameter student has approximately 560 times fewer parameters than the 14B teacher. The dash indicates a metric not reported in the paper.

Leakage is the share of should-hide items that were shown. Over-redaction is the share of task-needed items that were hidden.

**Ablations** (human test set, F1): full 0.80 · without fake-PII label repair 0.75 · without screen context 0.66 ·
without task input 0.79.

### Form Lab web-form evaluation (16 screens)

| Model | Leakage ↓ | Over-redaction ↓ | F1 ↑ |
|---|---:|---:|---:|
| BASE | 0.043 | 0.545 | 0.82 |
| BASE, recalibrated with Form Lab | 0.266 | 0.432 | 0.75 |
| **BASE+FORMS** | **0.087** | **0.250** | **0.93** |
| BASE+FORMS, no task input | 0.087 | 0.545 | 0.89 |
| BASE+FORMS, int8 LiteRT | 0.087 | 0.250 | 0.93 |
| BASE+FORMS, int4 encoder | 0.087 | 0.432 | 0.91 |
| Teacher | 0.033 | 0.000 | 0.98 |

Retraining with 1,200 synthetic web forms reduces over-redaction from 54.5% to 25.0% and improves F1 from
0.82 to 0.93. Without task input, over-redaction remains at 54.5%, demonstrating the importance of task awareness
on web forms. On native apps, however, retraining reduces leakage while lowering F1 from 0.80 to 0.76.
Form Lab is a single-layout, same-domain stress test; its post-retraining results are likely optimistic.

**Quantization (Form Lab):** Int8 LiteRT preserves accuracy for BASE (F1 0.817 vs. 0.819 for fp32) and produces
identical results for BASE+FORMS. The int8 encoder has a cosine similarity of 0.9993 with fp32 and is 3.8× smaller
(89.9 to 23.5 MB). Int4 reduces cosine similarity to 0.86, increases BASE leakage from 4.3% to 34.8%, and
increases BASE+FORMS over-redaction from 25.0% to 43.2%.

**On a Nothing Phone (2a)** (Dimensity 7200 Pro, Android 16, int8, CPU), over 91 runs while scrolling Form Lab for 90 s:

| Measurement | Median | p90 |
|---|---:|---:|
| New screen, total | 776 ms | 793 ms |
| Item encoder (new screen) | 747 ms | 763 ms |
| Cached screen, total | 49 ms | 55 ms |
| Screen layer | 28 ms | 30 ms |

| Other measurement | Value |
|---|---:|
| Throughput | 3.9 screens/s |
| App memory (PSS / native heap) | 188 / 67 MB |
| CPU usage (mean / p90) | 38% / 103% |

Caching individual item encodings makes filtering approximately 16× faster for cached screens and avoids about
97% of the computation for unchanged items.

All result files are in [`results/`](results/).

## What we implemented vs. what comes from libraries

The novel parts are written by us. Libraries are used only for infrastructure: tensors and autograd, pretrained
MiniLM weights, LLM serving, TFLite conversion and runtime, fake-data generation, and the two baselines.

| Our contribution | Where |
|---|---|
| Task-aware formulation: two heads, *sensitive* (6 classes) and *needed*, with the rule "hide ⇔ (sensitive ∧ ¬needed) ∨ password" | `pf/model/student.py`, `pf/eval/metrics.py` |
| Two-level student for incremental inference: per-item encoder whose outputs are cached, plus a screen-level transformer with task/summary tokens, type embeddings and layout features | `pf/model/student.py`, `pf/model/features.py`, `pf/data/serialize.py` |
| Item serialization as a sentence pair (item, local context) so the encoder links a value to its field label | `pf/data/serialize.py`, `pf/tokenize.py` |
| Distillation pipeline: teacher prompt, soft labels from token log-probabilities, JSON validation and retry | `prompts/teacher_prompt_v1.txt`, `pf/teacher/label.py`, `scripts/teacher/runTeacher.py` |
| Fake-PII augmentation with span-level label repair (injected values are known to be sensitive) | `pf/data/synthPii.py`, `scripts/data/mergeLabels.py` |
| Synthetic web-form generator with task-dependent rule labels, used to reduce the form domain gap | `pf/data/synthForms.py`, `scripts/data/buildSynthForms.py` |
| Training: class-weighted KL + BCE, per-epoch threshold calibration, folding the thresholds into the head biases so the phone uses a fixed 0.5 rule | `pf/train/train.py`, `scripts/train/recalibrate.py` |
| Metrics: leakage, contextual leakage, over-redaction, bootstrap CIs over screens | `pf/eval/metrics.py` |
| Export of the two models as separate fixed-shape LiteRT graphs (fp32 / int8 / int4) and a parity check against PyTorch | `pf/export/toLitert.py`, `pf/export/parity.py` |
| On-device runtime in Java: WordPiece tokenizer matching the Hugging Face Rust normalizer, serializer, screen builder, encoder with LRU cache, filter, AccessibilityService overlay | `android/privacyfilter/` |
| Java ↔ Python parity tests (tokens, segments, encoder inputs, layout rows, screens) | `android/privacyfilter/src/test/` |
| Evaluation sets: Form Lab rule labels, human-review tool | `pf/data/formLabels.py`, `tools/labelTool.html` |
| Phone measurement over adb: latency from logcat, memory and CPU | `scripts/device/phoneMeasure.py` |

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
  teacher/              Teacher labelling
  model/                Student (item encoder + screen layer), layout features, checkpoint loading
  train/                Training, calibration, threshold folding
  eval/                 Metrics and baselines
  export/               LiteRT export and parity
  runtime/              Python LiteRT filter with item cache
scripts/
  data/                 Build pilot data and synthetic forms, mine forms, merge labels, apply hand labels
  teacher/              Run the teacher and the rule detectors
  train/                Threshold recalibration
  eval/                 Evaluate the student and baselines, summarize results
  export/               LiteRT CPU benchmark, Android contract fixtures
  device/               Phone measurement over adb, laptop demo
  cluster/              Slurm jobs for the experimental pipeline and optional follow-up experiments
android/TreeInspector/  Android app used for the demo: accessibility service, overlay, Form Lab host
android/privacyfilter/  On-device filter as a standalone module, with parity tests
configs/                Shared schema (classes, shapes) between Python and Android
prompts/                Teacher prompt
requirements/           One requirements file per environment
data/
  form/                 Form Lab test set (16 screens)
  human_test/           Human-reviewed test set (test_human.jsonl), its labels and the screens given to the tool
  captures/             A captured phone screen used by the tests
tools/                  Labelling page
tests/                  Python unit tests
paper/                  Workshop paper (LaTeX + PDF)
results/                Result JSON files and the Base+Forms training log
models/                 Deployed int8 models (Base+Forms) and vocabulary
```

## Setup

Python 3.12. Each stage has its own requirements file:

| File | Stage |
|---|---|
| `requirements/base.txt` | Training, evaluation, tests |
| `requirements/data.txt` | AndroidControl reading, synthetic data |
| `requirements/det.txt` | Presidio and GLiNER baselines |
| `requirements/export.txt` | LiteRT export (`ai-edge-torch` 0.7.2, `torch` 2.9.1) |

```bash
pip install -r requirements/base.txt
python -m pytest -q
```

## Tests

### Python unit tests (21, `tests/`)

They run on a CPU in about a minute and need no downloads: they use a captured phone screen
(`data/captures/`), a small vocabulary and a randomly initialised student. `pytest.ini` sets the test naming.

| File | What it checks |
|---|---|
| `testData.py` | Parsing a captured accessibility tree and a uiautomator XML dump into items; item serialization stays stable; JSONL write/read round trip; Form Lab rule labels; fake-PII injection and its labels; the app-level train/val/test split is deterministic |
| `testAndroidControl.py` | Converting an AndroidControl accessibility forest into a screen |
| `testModel.py` | Tokenizer rules (segment caps, special tokens) and loading the full vocabulary; feature tensors (positions, layout, type ids, mask); student parameter count; a short training run; folding the thresholds into the head biases gives exactly the same decisions as the threshold rule; synthetic-form labels |
| `testTeacherMetrics.py` | The teacher prompt contains the screen; output parsing and validation; soft probabilities from log-probabilities; labelling with retry and a cache that is invalidated when a screen changes (with a fake LLM backend); leakage, over-redaction and F1 on a hand-checked example |

### Java ↔ Python parity tests (`android/privacyfilter/src/test/`)

The phone must feed the models exactly what training did. These checks run the Java code on fixtures produced by
the Python code and compare the results; no Android device is needed.

| Check | Result |
|---|---|
| `ParityCheck`: WordPiece tokenization | 505 / 505 texts identical |
| `ParityCheck`: item segments (item, context) | 239 / 239 identical |
| `ParityCheck`: encoder inputs (ids, mask, segment ids) | 253 / 253 identical |
| `ParityCheck`: layout feature rows | 910 / 910 identical |
| `BuildCheck`: accessibility nodes → screen items | 3 / 3 screens identical |

```bash
cd android/privacyfilter
mkdir -p /tmp/pfc && javac -d /tmp/pfc $(ls src/main/java/edu/umass/privacyfilter/*.java | grep -v PrivacyFilter.java) src/test/java/edu/umass/privacyfilter/*.java
R=src/test/resources/parity
java -cp /tmp/pfc edu.umass.privacyfilter.ParityCheck $R/vocab_test.txt $R/tok_cases.tsv $R/screens.tsv
java -cp /tmp/pfc edu.umass.privacyfilter.BuildCheck $R/build.tsv
```

### Model export parity

`python -m pf.export.parity --ckpt <checkpoint> --dir models --tag v2` runs the exported LiteRT models against
PyTorch on the same inputs and reports the largest difference, cosine similarity and decision agreement per
precision (fp32: identical; int8: cosine 0.9993, same decision on every item; int4: cosine 0.86).

## Reproducing the pipeline

All experiments ran on the Unity cluster with the jobs in `scripts/cluster/`. Set `PF` to a work directory
(default: our course directory), then submit the jobs from the repository root in order:

| Job | What it does |
|---|---|
| `00_setup.sbatch` | Virtual environments, MiniLM vocabulary, first 3 AndroidControl shards |
| `01_pilot.sbatch` | Pilot screens with one fake-PII copy where possible, split 80/10/10 by app |
| `02_teacher.sbatch` | Teacher labels (`MODE=form` scores the teacher on Form Lab; `MODE=pilot` labels the splits) |
| `03_detectors.sbatch` | Rule-detector experiments and teacher-label merge with span-level fake-PII repair |
| `04_train.sbatch` | Base student and ablations (`no_task`, `no_context`, `teacher_only`), evaluation |
| `05_export.sbatch` | TFLite fp32/int8/int4, parity, Form Lab accuracy per precision, CPU benchmark |
| `06_recal.sbatch` | Threshold recalibration study (validation only vs. validation + Form Lab) |
| `07_train_forms.sbatch` | Base+Forms student with 1,200 synthetic forms, no-task ablation, export |
| `08_mine.sbatch`, `09_v3.sbatch` | Optional: mine real form-like screens and retrain (not reported in the paper) |

The planned majority vote was abandoned because only one detector ran on the cluster.

Example: `sbatch scripts/cluster/04_train.sbatch`.

### Human-reviewed test set

The test set contains 186 screens from held-out apps and 4,842 items, of which 204 should be hidden and 282 are
needed. Sensitivity labels were prefilled by the teacher and subsequently reviewed and corrected by a human
annotator wherever necessary. Need labels were manually added and reviewed by the same annotator using
`tools/labelTool.html` and written annotation rules. The resulting annotations serve as the ground truth for the
human test evaluation and are stored in `data/human_test/test_human.jsonl`.

To rebuild it from the reviewed labels and evaluate a model:

```bash
python scripts/data/applyHandLabels.py --screens data/human_test/to_label.jsonl --labels data/human_test/hand_labels.json \
    --out data/human_test/test_human.jsonl
python scripts/eval/evalStudentForm.py --ckpt checkpoints/student_full.pt --vocab models/vocab.txt \
    --testset data/human_test/test_human.jsonl --out results/human_student_full.json
python scripts/eval/runFormBaselines.py --testset data/human_test/test_human.jsonl --out results/human_baselines.json
```

## Running on Android

`android/TreeInspector/` is the complete Android Studio app used for the demo and the phone measurements (by Rohit
Bangalore Vijaya). It contains the accessibility service with the privacy-filter overlay, a WebView host for the Form Lab page
(`FormLabActivity`), and the deployed Base+Forms int8 models in `app/src/main/assets/` (identical to
`models/*_v2_int8.tflite`, stored under the `v1` file names the service loads). The Form Lab test page itself is
hosted at [rohit-b-v.github.io/690D_controlled_form](https://rohit-b-v.github.io/690D_controlled_form/).

1. Open `android/TreeInspector/` in Android Studio and run the `app` configuration on a phone (Android 7.0+).
2. Enable **Privacy filter** under Settings → Accessibility.
3. Open the Form Lab page in Chrome and pick a task; the overlay shows what the cloud agent would receive, with the
   latency per screen.

`android/privacyfilter/` holds the same on-device filter as a standalone module, with the Java ↔ Python parity tests
(see [Tests](#tests)). To add the filter to another app, copy its `src/main/java/edu/umass/privacyfilter/` and `res/`
files, add the service from `AndroidManifest.snippet.xml` and the LiteRT dependency from `build.gradle.snippet.kts`
(the `.tflite` files must stay uncompressed), and put the models and `vocab.txt` in `app/src/main/assets/`.

Phone measurements (adb, phone connected over USB):

```bash
python scripts/device/phoneMeasure.py --package <app package> --seconds 90 --out results/phone_results.json
```

## Data and labels

- [AndroidControl](https://github.com/google-research/google-research/tree/master/android_control)
  provides the screens. They are downloaded by `scripts/cluster/downloadAc.sh` and are not in this repository.
- All personal data in Form Lab, the synthetic forms and the fake-PII copies is generated.
- The teacher supplies labels for all three AndroidControl splits. For the human-reviewed test set, teacher-prefilled
  sensitivity labels were reviewed and corrected, while need labels were manually added and reviewed by a team member.

## Team contributions

- **Rohit Bangalore Vijaya:** TreeInspector accessibility app (`android/TreeInspector/`), Form Lab page, Android integration of the LiteRT
  models and overlay, on-device measurements, demo video.
- **Priyanka Purushotham:** Data pipeline and labels, teacher labelling, metrics and baselines, student
  architecture and training, export and quantization, Java tokenizer/serializer, parity tests, human-reviewed
  test set, cluster experiments.
