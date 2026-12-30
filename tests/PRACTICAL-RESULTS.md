# Practical review — ACWA-Sense 0.4

**Result: 68.79/100 (6.88/10).**

This is a small, reproducible test of the published research interface, not a leaderboard score or broad estimate of model accuracy. No fine-tuning, changes to weights, or synthetic recordings. All outcomes and failures are included.

## Test setup

- Published inference revision: `10331607dd992c5983974e6865b84b5d204f2959`, before this documentation/test update. All model code and weights unchanged.
- Three fresh actual Perception Test clips, chosen by official metadata before any predictions. All were outside the original 48 train, 16 development and 16 reserve clips. Source archives and each clip SHA-256 pinned in `practical_review.py`.
- Linux x86-64, AMD EPYC 9V45 CPU, 9 logical CPUs available, 9.73 GiB physical RAM, CPU-only; Python 3.12.16, Torch 2.7.1+cpu, Transformers 4.57.6, bitsandbytes 0.49.2.
- Clean setup using `SETUP-LINUX.sh`: **614.744 s**, approximately 10 GB original Qwen weights downloaded and checked against official SHA-256. No model cache reused.
- Source duration 51.500812 s, 1546 actual decoded frames, 824320 actual converted 16 kHz PCM samples, 2908 direct audiovisual tokens, 135 pooled memory tokens. Actual encoder time total 14.821 s; encoder time does not include loading, decoding, or full comparison.

## Accuracy and functionality

| Metric | Result |
| --- | ---: |
| ACWA three-choice QA | **7/11 (63.64%)** |
| Same native Omni | 9/11 (81.82%) |
| Learned question-only control | 7/11 (63.64%) |
| ACWA event top-1 interval overlap | **2/6 (33.33%)** |
| Three input clips ingested | 3/3 |
| Six supported event searches returned rankings | 6/6 |
| Unknown label returned explicit unknown status | Pass |
| Eleven comparison operations ran | 11/11 |

| Actual clip | QA correct | Event top-1 hits |
| --- | ---: | ---: |
| video_11608 | 1/3 | 0/2 |
| video_6257 | 2/4 | 1/2 |
| video_2267 | 4/4 | 1/2 |

## Measured CPU latency

| Operation | Wall time |
| --- | ---: |
| First ingest, standalone (cold model) | 88.167 s |
| First compare, standalone (cold model) | 93.029 s |
| Median cached search, standalone | 2.119 s |
| Median warm compare, model reused in test harness | 12.100 s |
| Maximum process RSS | 7,714,292 KiB (7.357 GiB) |

The stand-alone compare command reloads Qwen on each invocation; the warm measurements amortize this in the test harness and are not the default CLI latency. Clean setup produced a nonfatal optional CPU GEMM kernel warning (bitsandbytes fallback) and library deprecation warnings, but all commands completed. No Windows or GPU claim.

## Scoring rubric (fixed before prediction)

| Dimension | Rule | Points |
| --- | --- | ---: |
| QA accuracy | 40 × correct/11 | 25.45/40 |
| Event localization | 25 × overlap hits/6 | 8.33/25 |
| Workflow | 5 each for ingest, search/unknown guard, compare | 15/15 |
| CPU usability | 5 each: first cold ingest ≤90 s, median cached search ≤3 s, median warm comparison ≤20 s, peak RSS ≤12 GiB | 20/20 |
| **Total** | | **68.79/100** |

Passing the latency thresholds does not mean interactive real-time operation; first cold compare was about 93 seconds. The small sample is not suitable for claiming general superiority. ACWA matched the question-only control but lost to the native foundation model and missed four of six target event intervals. The interface is useful for testing; perception quality needs substantial improvement.

## Reproduce

After installing the repository's runtime:

```bash
source .venv/bin/activate
python tests/practical_review.py
```

The script verifies actual official recordings and annotation archive hashes, then runs the same cold/warm inference and scoring. It produces a local machine-readable report. A fresh replay of source preparation was verified separately (3 clips, 11 questions, 6 event queries). An independent check matched all 11 official answers and 6 human event interval references, all 3 source hashes and 6 stored cache hashes, and independently recomputed the same score.

Data: [Perception Test](https://github.com/google-deepmind/perception_test) (CC BY 4.0). No source videos, per-question ground truth, or feature caches are distributed here.
