# ACWA-Sense 0.4

**A lightweight, trainable audiovisual memory for multimodal models.**

[Tiếng Việt](README-VI.md) · [Evaluation](RESULTS.md) · [Practical test](tests/practical_review.py)

ACWA-Sense explores how a multimodal model can retain, retrieve and reason over sensory observations. It connects directly to the visual and acoustic encoders of a frozen foundation model, rather than converting audio into text first.

Version 0.4 is a research release built on Qwen2.5-Omni-3B. It provides a learned memory, a temporal event-retrieval interface and a three-choice question-answering comparison. It is intended for experiments and independent evaluation.

## Architecture

```text
Video + native audio
        │
        ▼
Frozen Qwen Omni sensory encoders
        │
        ▼
Time-indexed audiovisual tokens
        │
        ▼
ACWA learned memory
        │
        ├── Temporal event retrieval
        └── Question-answering readout
```

| Component | Parameters |
| --- | ---: |
| Qwen Omni Thinker (frozen) | 4,703,464,448 |
| ACWA joint readout | 40,771 per model |
| ACWA three-model ensemble | 122,313 |

The repository includes ACWA's trained weights, source code, and evaluation scripts. The foundation model is downloaded separately from its official source.

## Quick start

**Requirements:** Linux x86-64, Python 3.12, FFmpeg/FFprobe, curl, 12 GB RAM recommended, at least 18 GB free disk space. The CPU implementation uses PyTorch and NF4 quantization for the language backbone. A GPU is not required. Windows/WSL2 has not been verified.

```bash
git clone --branch sense-0.4 https://github.com/Seread335/Acwa-rc.git
cd Acwa-rc
sh SETUP-LINUX.sh
source .venv/bin/activate
```

Setup downloads and verifies approximately 10 GB of official Qwen weights. For this release, use a local 7–23-second video with an audio stream.

### 1. Build the memory

```bash
python reviewer_cli.py ingest --video video.mp4 --cache cache/my-video
```

### 2. Retrieve a sound or action

```bash
python reviewer_cli.py list-events
python reviewer_cli.py search --cache cache/my-video \
  --event "sound: Interaction:hitting"
```

Search returns up to three ranked candidate time intervals for a supported event label. It uses the stored memory without reloading Qwen.

### 3. Compare three-choice reasoning

```bash
python reviewer_cli.py compare --cache cache/my-video \
  --question "What happened to the object?" \
  --choices "It moved" "It stayed still" "It disappeared"
```

This is an example command, not a scored test. The output compares ACWA, a question-only control and native Omni. The input and cache are processed locally.

## Evaluation

Perception Test: 80 real clips (48 train, 16 development, 16 locked reserve), 308 official questions and 77,749 native audiovisual tokens.

| Locked reserve | ACWA | Strongest comparison |
| --- | ---: | ---: |
| Temporal event retrieval, top-1 overlap | 46/74 (62.2%) | 46/74 (class timing prior) |
| Three-choice QA | 37/63 (58.7%) | 39/63 (learned question-only) |
| Native Omni three-choice QA | — | 36/63 (57.1%) |

ACWA matched the timing prior in event retrieval but scored below the strongest question-only control. These results do not establish superiority. See [RESULTS.md](RESULTS.md) for the full protocol, baselines and limitations.

## Practical review

**Practical score: 68.8/100 (6.9/10).** A clean CPU-only installation and all inference commands ran successfully. Accuracy remains the main limitation.

| Practical test (3 unseen real clips) | Result |
| --- | ---: |
| Three-choice QA — ACWA / native Omni / text-only control | 7/11 / 9/11 / 7/11 |
| Temporal retrieval (top-1 interval overlap) | 2/6 |
| Clean installation | 10 min 15 s |
| First ingest, cold start | 88.17 s |
| First comparison, cold start | 93.03 s |
| Cached event search (median) | 2.12 s |
| Warm comparison (median) | 12.10 s |
| Peak process RAM | 7.36 GiB |

Tested on Linux x86-64, AMD EPYC CPU, 9 available logical CPUs, no GPU. The three clips total 51.50 seconds. The score uses a predeclared rubric: QA 40 points, event retrieval 25, workflow 15, CPU usability 20. This is an illustrative test, not a general benchmark score. See [practical test details](tests/PRACTICAL-RESULTS.md).

Run the same fixed three-clip evaluation:

```bash
python tests/practical_review.py
```

The test obtains three recordings and official annotations from the Perception Test publisher, verifies their hashes, and evaluates the published inference code. It does not train the model or use generated data. The resulting report is saved locally in `cache/practical-review/practical-report.json`.

## Scope and limitations

- Inference uses source-timestamped video samples at approximately 1 Hz and native audio features; it is not a real-time stream.
- Retrieval covers 45 learned action/sound labels, with approximately two-second candidate intervals. Ranking scores are not calibrated event-presence probabilities.
- Version 0.4 is a small learned readout, not a stand-alone foundation model. It does not reconstruct metric 3D geometry or verify physical events.
- The Qwen base is frozen. The code contains no raw training recordings or original Qwen weights.

## References and use

- [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), pinned revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`.
- [Google DeepMind Perception Test](https://github.com/google-deepmind/perception_test), dataset CC BY 4.0.

Research and evaluation only. The Qwen base is governed by the non-commercial Qwen Research License; see [LICENSE-QWEN.txt](LICENSE-QWEN.txt) and [NOTICE.txt](NOTICE.txt). Please report issues with your platform, hardware and reproducible steps; do not attach private recordings or feature caches.
