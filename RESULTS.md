# ACWA-Sense 0.4 — evaluation

**Verdict:** functioning research prototype, not a demonstrated general improvement over Omni or the strongest ordinary temporal baseline. The frozen reserve failed the superiority criterion. The following results include negative controls.

## Real data and methodology

Source: Google DeepMind [Perception Test](https://github.com/google-deepmind/perception_test), licensed CC BY 4.0, actual filmed audiovisual recordings, original human question answers and time-interval annotations. 48 TRAIN, 16 DEV, 16 fixed reserve clips selected before acquisition by metadata-only deterministic hashing across eight skills, excluding previously measured clips and cup-game/cut-needed cases. Whole clips are disjoint. This is one corpus; actor identity, other corpora and general-purpose transfer are not established.

TRAIN: 842.078 seconds, 187 questions, 731 annotated events, 292 clip-label queries, 2,225 pooled tokens. DEV: 250.127 seconds, 58 questions, 200 annotated events, 73 clip-label queries, of which 72 covered by TRAIN vocabulary. Reserve: 274.783 seconds, 63 questions, 182 actual annotated events, 75 clip-label queries, of which 74 covered (42 action, 32 sound). One unknown action excluded from comparable retrieval accuracy and reported separately. Across all 80 clips: 40,880 decoded native frames, 77,749 native audiovisual tokens, 21,884,871 derived PCM samples, 308 official questions. No synthetic data.

Official archive source generations and ZIP-member CRCs verified; each selected recording downloaded twice independently and SHA-256 checked. Original annotation archives verified against publisher MD5 and ZIP CRC. Reserve independent re-decode confirmed all 16 actual PCM hashes, 144 selected frame hashes/PTS, and complete stored native-token pooling exact (maximum absolute difference 0). Model weights, train-only PCA and protocol locked before reserve media and targets were evaluated. Separate independent code path reloaded joint weights and reproduced all 74 top-bin predictions and 46 true interval hits.

Frozen officially sourced Qwen2.5-Omni-3B Thinker (4.703B original parameters; CPU NF4 language layers, native AV encoders BF16). ACWA learned readout 40,771 trained parameters per joint seed × 3 seeds. Shared question-conditional memory keys and label-query projection learned by gradient updates on TRAIN only, joint QA and temporal loss; 10 epochs for joint, no reserve refitting. Model coordinates are approximate 2-second time bins. Actual video features come from full clips with 1 Hz sampled frames, offline, not causal streaming. The audio path consumes waveform without ASR.

## Three-choice QA (higher is better)

| Method | DEV (58) | Frozen reserve (63) |
|---|---:|---:|
| Native Omni full audiovisual | 31 (53.4%) | 36 (57.1%) |
| Native Omni question only | 30 | 29 |
| Learned text-only control | 38 (65.5%) | **39 (61.9%)** |
| Learned mean pooled | 36 | 36 |
| Learned last tokens | 34 | 32 |
| Learned attention | 36 | 37 |
| Learned attention vision-only | 36 | 35 |
| Learned attention audio-only | 35 | 38 |
| **ACWA joint** | 35 (60.3%) | 37 (58.7%) |

Reserve joint seeds individually got 32, 38 and 36 questions correct; probability ensemble 37. The learned question-only control is stronger than joint on both DEV and reserve. No claim sensory memory improves general QA.

## Temporal event retrieval (known event label; positive examples)

A hit means the top-ranked approximate time bin overlaps a reference annotation. This evaluates locating a supplied known class in a clip, not identifying whether the event occurred, and does not measure metric 3D or source location. There is no negative-example event-presence calibration.

| Method | DEV (72 known queries) hits | Reserve (74 known queries) hits | Reserve MRR |
|---|---:|---:|---:|
| Fixed label/native cosine | 31 | 28 | 0.5860 |
| Activity RMS/change | 37 | 33 | 0.6476 |
| Conventional ridge | 47 | 42 | 0.7264 |
| Class timing prior | 43 | **46** | **0.7637** |
| Learned temporal only | 50 | **46** | 0.7556 |
| **ACWA joint** | **52 (72.2%)** | **46 (62.2%)** | 0.7578 |

Joint: 24/42 action, 22/32 audio queries, three individual seeds 42/74, 47/74, 47/74. Against strongest reserve baseline class-timing prior, joint wins 13 queries, loses 13, matches the other 48. Thus no overall gain; positive DEV advantage did not survive stronger prior on reserve. Unknown label: 1/75 total; treating it as a miss yields 46/75 (61.3%). Results are small-sample same-corpus measurements, not broad generalization.

## Runtime (actual Linux CPU)

Reserve 16 clips / 274.783 seconds: native AV encode 88.56 seconds total, complete extraction including contextual candidate embeddings and decode 194.01 seconds. Peak measured process resident memory 7,591,692 KiB (~7.24 GiB). 730 pooled memory tokens stored. These timings exclude initial model load, downloading and installation. Stock full AV prefix 162.01 s and query 44.43 s over 63 questions (~0.705 s per cached query); question only prefix 4.15 s and query 35.70 s. No independently measured end-to-end streaming FPS or resource comparison against other foundation models.

The practical experiment is released only for independent criticism after owner's approval. No superiority claim, no AGI claim. Further research should reduce reliance on label timing and text artifacts, use negative examples, different source datasets, and independently evaluate direct sensory representation. No raw data, Qwen original shards, or per-clip feature cache is distributed.

Reviewer CLI smoke test: independently re-ingested a real DEV recording using the packaged entry point, 55 pooled memory tokens, 7.099 s native encoder, exact numeric memory and location match with original training extraction. The event search and actual three-choice comparison ran successfully on this input. This validates the new interface, not general accuracy. Installation from a completely clean user computer and Windows/WSL remain untested.
