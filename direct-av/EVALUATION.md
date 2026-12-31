# Direct AV 0.4 — evaluation report
**31 December 2026 · research preview · CPU**

## 1. Direct audio recognition (e249, e266)

The model receives audio waveforms directly, not transcript text. The preprocessing and encoder are those of frozen CLAP2-XXS. For e266, 16 environmental sound categories were fixed before waveform access, one distinct original recording per official fold (5 each), excluding all 40 prior source IDs. The dataset contains 80 five-second mono recordings at 44.1 kHz = 400 s, 17,640,000 PCM samples. Publisher Git revision: `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`. Two identical source fetches, Git blob hashes, independent SoundFile and FFmpeg PCM and FFprobe time checks passed 80/80. Titles associated with obviously synthetic, processed or musical material were excluded before access. Training-set overlap and physical original capture cannot be independently certified.

**Results (correct out of 80):**

| Readout | Top-1 (16) | Top-3 (16) | Top-1 (24) | Top-3 (24) |
|---|---:|---:|---:|---:|
| Full 5 seconds | 72 | 80 | 68 | 78 |
| 2/2/1 s groups, mean | 64 | 76 | 60 | 74 |
| 2/2/1 s groups, max | 64 | 77 | 60 | 74 |
| 0.5 s windows, mean | 48 | 64 | 42 | 64 |
| 0.5 s windows, max | 48 | 71 | 41 | 63 |

The 24-class column adds eight prior label descriptions as distractors without changing the 80 clips. Full-window accuracy is 90% with 16 candidates and 85% with 24; this is a closed-set ranking task, not open-set recognition.

| Class | Correct / 5, 16 candidates | Correct / 5, 24 candidates |
|---|---:|---:|
| Cat | 4 | 3 |
| Cow | 5 | 5 |
| Frog | 5 | 5 |
| Insects | 5 | 5 |
| Wind | 3 | 1 |
| Thunderstorm | 5 | 5 |
| Pouring water | 5 | 5 |
| Toilet flush | 3 | 3 |
| Coughing | 5 | 5 |
| Footsteps | 4 | 4 |
| Wooden-door knock | 5 | 5 |
| Mouse click | 4 | 4 |
| Keyboard typing | 5 | 5 |
| Vacuum cleaner | 5 | 5 |
| Washing machine | 4 | 3 |
| Clock ticking | 5 | 5 |

Typical errors: wind vs washing machine or sea waves, cat vs crying baby, toilet flush vs poured water, footsteps vs knock, mouse click vs typing. Full input provides better context than isolated 0.5-second segments. No onset/offset labels are available here, so temporal localization was not measured.

Earlier e249: 40 distinct ESC-10 recordings, eight fixed classes, five folds: CLAP full 38/40 (95%) top-1, 40/40 top-3; 2s group mean 37/40; 0.5s mean 26/40. Optional EmbeddingGemma2 full 16/40; equal-score fusion 35/40. Audits 40/40. These are different tasks and must not be pooled as one benchmark.

### CPU cost: e266

- Frozen CLAP2-XXS: 27,293,041 parameters; no new training.
- 1,120 native 224-dimensional embeddings; 1,003,520 bytes.
- 80 recordings: 27.22 seconds total including 12.52 s audit; model initialization 0.613 s, text query encoding 0.677 s.
- Mean preparation + forward per full 5s input: 35.3 ms; 0.5s 3.77 ms; group 12.0 ms.
- Peak process RSS: 790.5 MiB.
- All exact native bundles verified in the run; independent float64 score maximum absolute discrepancy 6.98e-8. Full recording required before full-window readout; the encoding cost is not streaming latency.

The measured recognition capability belongs to the pretrained encoder. No learned ACWA accuracy advantage is established.

[Machine-readable aggregate results and source hash manifest](evidence/audio-e266.json). The source manifest points to original publisher filenames and hashes only; no source recordings or native media tensors are distributed.

## 2. Video and audiovisual localization

Perception Test actual published videos; two annotated positive events per clip; top-1/top-3 by overlapping actual labelled event intervals. No generated observations used.

| 8 new videos, 16 events (e258) | Top-1 | Top-3 |
|---|---:|---:|
| Native XCLIP conditioned | 6/16 | 10/16 |
| CLAP audio | 12/16 | 15/16 |
| Native visual frame mean | 8/16 | 13/16 |
| Native visual frame max | 9/16 | 12/16 |
| Frame max + audio rank fusion | 11/16 | 14/16 |

On a separate 8-video temporal order test (e264), the best visual/audio rank method obtained 7/8 correct event order, but both localized event intervals were correct only in 2/8 clips. This does not establish broad video comprehension. The known positive queries and annotated intervals constrain the task. Open-ended captioning experiments with other pretrained models were not promoted into this release.

## 3. Native evidence reuse and performance

On the same three real videos, changing the decoder from two passes to a single pass reduced measured elapsed time 28.65 s → 20.55 s (28.27%) with exact native-array and ranking parity. On a replay of one 19.33-second video (580 source frames, 928,752 PCM samples/channel), Direct AV 0.4 indexed nine complete two-second windows, 72 genuine selected frames in 6.72 s + 1.50 s initialization. Three subsequent cached queries: 0.094 s search, 0.136 s verification, 1.25 s model loading. Peak ingestion/search RSS 1,939.44/886.5 MiB. The replay was known development media and is not an independent accuracy test. Native audits verified 162 arrays, 36 index streams, source hashes, PTS and integer PCM equivalence on common samples (16 padding samples).

Test environment: Linux CPU, 9 logical CPUs, 5 PyTorch threads. PyTorch 2.7.1 CPU. No GPU, Windows, Android or live streaming benchmark. The reported measurements do not include training or imply general AGI, complete source-frame understanding, or superior foundation-model intelligence.
