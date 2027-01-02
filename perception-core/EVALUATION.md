# Evaluation — source preview 0.2.1 (2027-01-01)

All results below are retrospective regression on previously exposed real benchmark data, not independent held-out accuracy claims. No synthetic inputs or new training during the integration, except exact deterministic reconstruction of the prior video bridge from its original real TRAIN set. No raw data or learned ACWA checkpoints accompany this public source release.

## Light query readout (e315)

Retrospective regression on the same three genuine source clips as e314, independently re-downloaded and byte-audited. All 48 native pooled records rebuilt with exactly matching tensor hashes. No new model training and no change to the stored native evidence.

The initial subset loader copied initialized parameter tensors. It failed the resource gate: 4.4% load-plus-query wall reduction and 18.1% higher peak RSS despite loading fewer parameters. The corrected loader uses verified memory-mapped safetensors and meta-device construction with direct parameter assignment, retaining the same original architecture, dtype and values. This is a bounded engineering correction; it is not tuning against semantic labels.

Five alternating paired fresh-process runs, same shared-model baseline and identical 10 text queries per source (30 source/query combinations):

| Measurement (median CPU run) | Full shared pair | Light readout |
|---|---:|---:|
| Loaded parameters | 223,878,770 | 82,856,944 |
| Model load | 1.175 s | 0.335 s |
| Cached query | 1.450 s | 1.171 s |
| Load + query wall | 2.663 s | 1.519 s |
| Entire fresh-process wall incl. imports | 6.751 s | 5.495 s |
| Peak RSS | 831.77 MiB | 742.38 MiB |

The 4,590 returned-score comparisons across 10 runs had zero ranked-window or metadata disagreements; maximum score difference was 5.96e-8 (not bit-exact floating output). Locally extracted subset tensor files are 255,309,368 B and 76,152,680 B. They preserve exact original tensor types and values rather than compressing or quantizing weights. The source-only release does not distribute these generated subset files; users derive them locally from verified pretrained files. Raw video ingestion still needs the full encoder pair and does not receive this speedup.

## Unified audiovisual session integration (e314)

Retrospective integration regression on three predetermined, previously exposed real Perception Test clips. Publisher ZIP bytes were downloaded twice and matched the original receipts. The same existing pretrained XCLIP and CLAP2-XXS weights and Direct AV decoder/index/readouts were reused without training.

| Measurement | Result |
|---|---:|
| Original source videos / bytes | 3 / 22,933,142 |
| Decoded video frames / physically selected frames | 1,561 / 192 |
| Actual decoded PCM samples per channel (sum over sources) | 2,360,297 |
| Full synchronized 2-second windows / typed records | 24 / 48 |
| Audited native arrays / bytes | 432 / 31,833,888 |
| Exact cached query results vs existing standalone Direct AV | 15/15 queries, 234 returned ranked entries |
| Causal lookup and missing observation checks | 104/104 |
| Original media removed; typed cache inspection with encoder weights absent | 48/48 |
| CPU total ingestion across three clips, excluding shared model load | 15.30 s |
| Standalone three-source query wall (separate model loads) | 4.152 s |
| Unified final-code query wall (one shared model load) | 2.399 s |

Query results preserved all returned scores and ranks exactly. The indicative wall-time reduction (42.2%) is from sharing model loads and existing cache reuse, not a new model-accuracy improvement. These were single-run timings, not a statistically controlled speed benchmark. Source-independent cache inspection with model weights unavailable was also verified through the actual CLI. New query search still needs the corresponding official encoder checkpoints for text-side readout; it does not require original recordings. The default raw AV command was independently smoke-tested on one real recording.

This demonstrates **one reusable AV session** rather than another isolated experimental model. No independent semantic accuracy claim or novel model-training achievement. The original 2-second sampling and model-specific representation limitations remain. No protected media, private benchmark identifiers, derived native arrays or trained weights are distributed.

## Direct raw file integration (e304)

| Measurement | Result |
|---|---:|
| Original verified source files | 18 (6 videos, 12 audio recordings) |
| Exact byte hashes against previous publisher receipts | 18/18 (each downloaded twice) |
| Source bytes | 51,094,995 |
| Actual decoded video frames / frame selections | 3,590 / 48 |
| Actual audio PCM samples | 2,646,000 |
| Stored native arrays / bytes | 180 / 19,057,888 |
| Exact native pooled vector vs prior real cache | 18/18 |
| Exact LLM outputs and full-vocabulary hashes vs matched prior cache | 18/18 |
| Exact cache replay after raw media and encoder paths removed | 18/18 |
| Video canonical free-word prefix correct | 5/6 |
| Audio canonical free-word prefix correct | 7/12 |
| CPU raw file ingest including encoder loads | 18.05 s |
| CPU raw ingest peak RSS | 1,209 MiB |
| CPU LLM cache replay (18 queries, incl. model load and cache audit) | 3.60 s |

Source encoders: official Microsoft XCLIP base patch32 (196,585,729 params); official LAION CLAP2-XXS (27,293,041 params). Their weights were unchanged. Audio waveform is directly encoded without ASR. Native final audio and video hidden representations are retained; each video window still samples 8 real frames because that is the frozen encoder's expected input. The standalone public CLI was run on one actual video and one actual audio file; its pooled tensors and locally supplied private checkpoint outputs exactly matched the integrated runtime.

## Blind untrimmed timeline diagnostic (e304)

Two predetermined previously exposed videos, 919 actual frames decoded, 27 full 2-second windows at 1-second stride, 216 actual frame selections, 34,950,496 native bytes. No target annotation used at ingest or query; annotations opened for scoring after replay. All 27 query outputs replayed exactly after hiding original video and encoder. CPU timeline ingest 12.98 s. Strict top-1 localization (IoU ≥ 0.5) **0/2**, top-3 1/2. The correct action was often predicted outside its annotated interval (annotations may not be exhaustive). This demonstrates functional timeline memory, **not reliable temporal understanding**.

## Frozen LLM integration (e303)

One SmolLM2-135M text-only base (134,515,008 parameters, exact upstream BF16 expanded to FP32), video 1,182,976 learned bridge params, audio 259,648, spatial 75,008, total 1,517,632 learned bridge params. No additional base parameters changed. Feature encoders not counted in LLM params.

| Previously tested regression | Correct |
|---|---:|
| Video canonical prompt | 10/12 |
| Audio canonical prompt | 59/85 |
| Typed spatial relations on YCB | 462/462 |
| Typed spatial relations on HomebrewedDB | 471/634 (546 covered) |

397 typed records, 374 observed and 23 explicit unknown; all 7,501 full-vocabulary rows and generated outputs reproduced exactly after original feature inputs were hidden in the same runtime. The 634 external spatial questions included 88 without sufficient observations; a correct language decoder does not repair inaccurate geometry. Actual general reasoning improvements have not been demonstrated. Audio alternate prompt accuracy is markedly weaker than canonical.

Primary source provenance: [Perception Test](https://github.com/google-deepmind/perception_test), [ESC-50](https://github.com/karolpiczak/ESC-50), [BOP](https://bop.felk.cvut.cz/datasets/), [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), [XCLIP](https://huggingface.co/microsoft/xclip-base-patch32), [CLAP2-XXS](https://huggingface.co/laion/clap2-xxs-audioxl-s1B). Source terms apply separately; this public release does not redistribute benchmark media or derived weights.


## Calibrated spatial memory (0.3; e316)

One real [TUM RGB-D sequence](https://cvg.cit.tum.de/data/datasets/rgbd-dataset), Freiburg3 structure texture far, previously exposed recording family; static scene diagnostic, not an independent dataset transfer. [Publisher archive](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_structure_texture_far.tgz) (520,806,553 bytes, two independent exact reads, SHA-256 `3f58c707f54c93b68fecd77293630e96a76d7b0f2703eb8ad9cff45ba4bbb81a`); [publisher pose file](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_structure_texture_far-groundtruth.txt) (two exact reads, 3,156 poses, SHA-256 `9012614c9fcc6ac8b1e6908cd771893443d8da23740f73a620f29f88e479b17f`). [Official calibration](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats): native 640x480 registered RGB-D, fx 535.4, fy 539.2, cx 320.1, cy 247.6, depth divisor 5000 m conversion.

60 predetermined slots from pose metadata before pixel inspection; 40 admitted observations and 18/20 selected held depth queries (2 failed timestamp tolerance, not replaced). Each query used at most five earlier available observations with known measured camera pose, never its own depth for prediction. Actual 10,531,512 valid world points, 4,740,002 valid held target depth pixels. No synthetic inputs, new learned parameters or estimated unseen geometry.

| Historical projection | Coverage of held valid pixels | Within 10 cm of all held valid pixels | MAE covered | MAE common pixels |
|---|---:|---:|---:|---:|
| Ordinary latest frame | 89.93% | 87.80% | 2.339 cm | 2.339 cm |
| Ordinary union z-buffer | 94.73% | 91.59% | 3.037 cm | 3.021 cm |
| Ordinary 5-frame lower median | 94.73% | **92.45%** | **2.291 cm** | **2.241 cm** |
| Preserve-latest fill | 94.73% | 92.43% | 2.392 cm | 2.339 cm |

The conservative fill rule did **not** beat the strongest ordinary baseline and was not promoted as an accuracy improvement. The new reusable functionality is exact time-indexed spatial memory and cache-only geometric readout. The ordinary median increases whole-target within-10-cm coverage by 4.65 percentage points versus a single previous frame, but is a conventional multi-frame method, not novel ACWA reasoning. The data are calibrated sensor measurements with publisher camera poses, not a monocular 3D inference test. RGB/depth timestamps remain separate.

Audit: independent PNG decoder (OpenCV vs Pillow) and independent quaternion transform checked all 40 observations; held prediction hashes frozen before target image reads; exact 18/18 query replay after raw source directory detached and cache relocated; explicit unknown and clock/coordinate mismatch handling. CPU wall 9.91 s for admission, projection, verification/replay and scoring (excluding data downloads/extraction); mean query 112 ms for four methods combined; peak RSS 879 MiB; native cache 346,001,666 bytes. One CPU run only, no claimed real-time or GPU benchmark. Full source-only reproducibility script and pre-registered scope are included; source archives, native cache and captures are not redistributed.


## Unified catalog integration regression (0.3.1; E317)

The same three previously evaluated genuine Perception Test recordings from the AV integration test and the same genuine calibrated TUM RGB-D sequence from the spatial test were restored from their publishers (two independently verified original byte reads each). These are four separate recordings, not one synchronized three-sensor recording. No model training, synthetic data, new labels or new accuracy result.

| Practical regression | Result |
|---|---:|
| AV typed records / native streams | 48 / 96 |
| Spatial records / actual world points | 40 / 10,531,512 |
| Exact same-cache native bundles read via catalog | 88/88 |
| AV causal checks / spatial exact and future checks | 104 / 80 |
| Domain and missing-evidence checks | 6 |
| AV query readouts | 15 queries, 234 rows, exact same-cache scores/ranks/metadata |
| Historical spatial projection | 18 queries, 72 exact projection array hashes |
| Original native cache bytes / extra catalog bytes | 391,528,666 / 1,881 |
| Catalog build / reopen verification | 0.760 s / 0.597 s |
| Five paired full-model readout runs, standalone vs catalog median | 2.237 s / 2.296 s (+2.65%) |

All original-media paths detached, catalog parent relocated, exact cached numerical bundles remained usable. Manifest mismatch and path escape are refused. Existing source-specific APIs remain unchanged. Measured readout combines five AV query terms across three recordings and 18 spatial projections, using the same loaded encoders and existing spatial cache; no speed win. The catalog adds only its small manifest, not duplicate native tensors.

**Historical re-encoding qualification:** the stricter pre-registered cross-run AV feature-hash check did not pass: 28/48 pooled feature hashes matched the earlier E314 cache (24 video and 4 audio); 20 audio feature hashes differed despite two current re-encodes being byte-exact to one another and genuine source-byte verification. Diagnostic thread-count changes did not recover the historical exact audio bytes. All 234 query ranks/metadata matched E314, with maximum score difference 4.47e-8, below the fixed 1e-6 readout tolerance. Exact same-cache preservation is verified; cross-environment bitwise encoder reproducibility is not established. The 40 historical spatial observations and 72 projection hashes all matched E316 exactly. No candidate accuracy or compute promotion is claimed. This release is a source-only implementation preview of the working catalog interface.


## Same-device native Aria observation integration (0.3.2; E318)

One genuine [official Aria Gen2 tutorial sample](https://github.com/facebookresearch/projectaria_gen2_depth_from_stereo/tree/1d9e472adccd587dd75a821a01a997eeb9bbc315), previously used by RC16, with publisher-provided open-loop estimated pose. VRS 268,194,147 bytes and matching MPS archive 384,609,694 bytes each verified by two independent original downloads. Only the open-loop trajectory from the MPS archive was read for geometry; 32,470 actual timestamped estimated poses. The publisher pose is precomputed offline, not independent physical truth. No derived source data or private source files are published.

| Real same-device test | Result |
|---|---:|
| Fixed RGB positions (indices 0, 5, ..., 115) | 24 |
| Actual native RGB / 8-channel PCM / estimated stereo observations | 24 / 23 / 22 |
| Fully available synchronized slots | 22/24 |
| Total retained and verified native bundles | 69 |
| All valid estimated world points across 22 stereo views | 531,499 |
| Maximum left/right stereo skew | 0.00222 ms |
| Stereo age range at aligned RGB query | 0.911–4.334 ms |
| Actual prior supplied pose age range at stereo time | 0.000036–0.002338 ms |
| Actual latest PCM sample age at aligned RGB query | 0.012–0.061 ms |
| Original source PCM stream, samples per channel | 640,320 |
| Native cache / catalog manifest | 410,988,259 B / 665 B |
| CPU ingest including source hash / second source verification | 6.328 s / 7.079 s |
| Ingest / source verification peak RSS | 256.875 / 311.113 MiB |
| Cache-only reopen verification | 1.202 s |
| Five repeated warm metadata query median (per aligned slot) | 0.0195 ms |
| Five repeated warm readout median for all three native bundles (per aligned slot) | 35.723 ms |

The first RGB query has no full causal PCM window and the first two have no eligible prior publisher pose. These are 3 explicitly missing modality records, not fabricated replacements. All 23 actual PCM windows contain exactly 8,000 samples/channel; each sample's integer source timestamp is retained and consecutive timestamps are exactly 62,500 ns apart. Cache access is conservatively allowed at the selected RGB query instant, not before. No source samples after that instant, future pose interpolation, or RGB frame substitution. All valid depth estimates are derived from ordinary calibrated left/right-consistent stereo; no 3D reconstruction quality or physical-truth accuracy claim.

A second native SDK decode of the actual VRS checked all 24 RGB arrays, 23 actual waveform windows and original timestamp indices, 22 stereo pairs and all derived spatial arrays. Full decoded 8-channel PCM and timestamp-stream hashes matched the initial causal reader. Independent quaternion formula pose conversion max error 5.55e-16, independent homogeneous backprojection max error 0 m. The cache was relocated after the original input paths were detached, with 69/69 exact native bundles and 72 slot-level causal checks; wrong clock/frame, future, missing and unknown-source cases rejected. The measurements are local CPU implementation tests, not network latency, live camera tracking throughput or semantic recognition. No additional learned parameters or semantic accuracy improvement.

Backward-compatibility regression: rebuilt the same three earlier real AV recordings and one calibrated TUM RGB-D sequence (all source bytes independently verified). The new catalog opened the existing 0.3.1 manifest without migration: 88 existing typed records, 176 causal checks, 234 same-cache AV readout rows and 72 spatial projection hashes exactly matched earlier API behavior. A mixed catalog containing those four recordings and the Aria source (five distinct source identities, 157 records) preserved all three old readout paths and 69 actual Aria native bundles; 48 wrong source-clock domain requests returned unknown. The mixed manifest was 2,485 bytes, without duplicating the underlying native caches. It does not create false alignment between independent recordings.


## Same-source frozen model-native evidence (0.3.3; E319)

The same previously exposed E318 Aria recording and matching publisher open-loop pose archive were independently re-downloaded exactly twice. The E318 raw cache manifest was rebuilt byte-exact. Ten fixed actual RGB query indices (20, 30, ..., 110) were chosen from source metadata only, with two-second causal windows. All ten were available. These overlapping windows span **10.999 seconds of one recording**, not ten independent events. At the sample's approximately 10 RGB frames/sec source rate, the encoder consumes four selected actual frames/sec within each window; this does not establish real-time native-FPS processing.

| Actual integration check | Result |
|---|---:|
| Aligned query windows (video, audio, estimated spatial) | 10/10 |
| Unique source RGB frames / repeated selections | 44 / 80 |
| Unique retained native PCM samples per channel (8 channels) | 175,977 |
| Native feature streams / saved feature arrays | 20 / 190 |
| Native readout bundles including existing linked geometry | 30 (320 arrays) |
| Independent original SDK decode audit | all 44 selected RGB and 175,977 PCM samples/channel exact |
| Same-cache new text query readout rows | 75/75 exact |
| Re-encode same actual input from local retained arrays | 190/190 exact; 75/75 scores and ranks exact |
| Availability and wrong-domain checks | 22 |
| Raw selected AV bytes / native encoded evidence bytes | 653,035,736 / 13,519,692 |
| Total additional linked cache bytes | 666,605,143 |
| CPU prepare / independent source re-decode | 7.325 s / 7.028 s |
| CPU encoding including input audit and full encoder load | 8.904 s (RSS 2,328 MiB) |
| CPU visual preprocessing / visual forward (10 windows) | 1.074 s / 3.102 s |
| CPU CLAP audio preparation + encoding batch | 0.107 s |
| Ordinary direct vs linked query (5 query terms, 75 rows) | 0.175 s / 0.230 s |
| Re-encode and comparison (10 windows) | 5.523 s (same runtime) |

Actual frozen XCLIP parameter count 196,585,729 and frozen CLAP2-XXS 27,293,041 (223,878,770 total reused parameters; no extra learned parameters). Example native XCLIP shapes per window: `vision_last_hidden` 8 × 50 × 768, `mit_last_hidden` 1 × 8 × 512, `mit_pool` and `video_embeds` 1 × 512; CLAP direct waveform embedding 1 × 224. The raw native source arrays and pre-existing estimated spatial bundles are still accessible without compression by ACWA. CLAP model-native output is the existing encoder's returned embedding, not every hidden activation.

Same recording, original source bytes, actual frame and sample timestamps, source identity, geometry stream key and parent manifest verified. Source paths detached and entire parent/catalog relocated; exact same-cache verification and independent re-encoding from retained real input passed. A different source identity, changed parent hash, changed scope or feature index hash, and path outside the catalog root are rejected. The five new text queries were not seed queries during encoding; all relative ranked rows exactly match ordinary readout, not ground-truth labels. No accuracy improvement, speed win, semantic generalization or successful language-model joint reasoning is claimed. This is verified direct model-native data access for future downstream model testing.


### 0.3.4 — physical acoustic memory

PTDB-TUG: eight original 48 kHz PCM16 microphone recordings, four previously unseen speakers for this pitch experiment, 2,851,200 samples (59.4 s), 5,702,752 original WAV bytes. Each original microphone and independent laryngograph-derived pitch reference file was retrieved twice with identical bytes; independent FFmpeg and SoundFile decoding agreed exactly. Reference alignment (+20 ms) and 60–600 Hz pitch range were preselected from previous development; no tuning on these eight files. The laryngograph-derived reference is an imperfect measurement, not semantic ground truth.

- Frame agreement (correct unvoiced or voiced within 50 cents): 5,530/5,876 (94.11%).
- Pitch change over 400 ms (eligible groups with at least ten voiced reference frames in each half, ±100 cents): 23/28 (82.14%). These are ordinary Praat-based physical estimates, not a recognition gain from ACWA.
- Native waveform, original Praat arrays and grid values exactly preserved; all 384 interval summaries exact after source removal. Query replay 0.04756 s, peak RSS 117.61 MiB, verified source fingerprints, no encoder import. Cache across all eight recordings: 6,120,656 bytes including metadata and index.
- Five paired alternating CPU repetitions (12 successive query workloads): median repeated extraction 1.72764 s, first ingest plus catalog reopen and queries 0.27509 s; median paired reduction 84.403%, paired bootstrap interval 79.244–84.875%. Single extraction with every query already known 0.14899 s. No speed or accuracy improvement claimed for a one-off extraction.
- Source-domain, pre-recording-end and out-of-range queries rejected. No additional learned parameters or synthetic data. No raw or derived private data is distributed.

Publisher: [PTDB-TUG pitch tracking database](https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html). Original database is subject to its publisher's ODbL/DbCL terms; Praat/Parselmouth are separate dependencies. The ACWA source remains Apache-2.0. No third-party weights or data have been added to the repository.

Compatibility regression: the previously audited TUM RGB-D archive was retrieved again in byte ranges and matched its independent prior full-archive SHA-256. Two real calibrated RGB-D observations were admitted with the existing spatial code. The previous 0.3.3 Catalog created a spatial-only snapshot; the new Catalog opened it with identical inspection, time selection, and native arrays. A mixed catalog (eight acoustic sources and one spatial source) passed 26 native bundle and 52 availability checks. This checks the existing spatial path, not a new 3D accuracy result; no new AV encoder benchmark was run.


### 0.4.0 — integrated source preview

All three model-specific research weights were recovered byte-identically, including deterministic rebuild of the original 1,182,976-parameter video bridge on the 120 previously audited real training observations (24 epochs). Audio bridge 259,648 and spatial bridge 75,008 parameters, frozen SmolLM2-135M base 134,515,008, base state hash unchanged. Neither trained private weights nor real source arrays are published here.

I01 actual repeated source verification: 18 original Perception Test/ESC-50 files, 51,094,995 bytes, 5 video + 12 waveform single raw inputs and one separate full AV recording. All 17 single encoder pooled arrays exactly reproduced previously audited arrays; actual PCM and original physical frame selections verified. Single video 4/5 prefix, audio 7/12, both wrong-input and text-only controls 0. Model output at the full AV timeline is exploratory only.

I02 separate measured spatial scene: original TUM Freiburg3 structure_texture_near archive 567,005,874 bytes twice through independent exact range downloads, identical SHA-256. Eight fixed calibrated RGB-D observations, two fixed region pairs, both camera axes and polarities =64 requests. Forty-eight supported (75%); raw scalar bridge free18/48, restricted34/48; fixed training-derived sign-preserving bound free48/48 and restricted48/48. Ordinary direct geometric sign also48/48. Sixteen insufficient/ambiguous remain unknown. All 96 raw/bounded actual output hashes and results identical after cache-only verification with both archive copies and original PNGs detached. Fixed learned readout does not improve geometric accuracy. No standalone monocular pose or general object reasoning claim.

I02 AV end-of-recording coverage: 3 previously exposed real recordings, 1,431 decoded frames and 2,242,544 actual audio samples per-channel summed. Original 22 complete windows and all corresponding scores/native hashes bitwise unchanged. Three added terminal windows (.828, 1.023, 1.812 s) contain actual 24 distinct selected frames. 25 windows, 100 native streams, 450 arrays. All physical frame timestamps, selected pixels, waveform and index checked from actual inputs; six terminal modality/time checks passed, premature queries unknown. All supported common-duration tail now represented, no claim every physical frame gets an encoder token. User-independent full-video QA remains weak.

Unified session verified across 17 prior standalone AV queries, 9 previous physical queries, 12 complete/partial AV window queries, 64 new measured physical region queries (102 total). 86 supported, 16 unknown; all 8 prior and 48 new covered spatial host answers consistent with authoritative geometry. No private data, source identities, or weights are published.

### 0.4.1 — dependency-light native readout

The same source-scoped immutable cache, exact typed tensor storage, hash checks and numerical readout are retained; heavyweight encoder/host imports are deferred until needed. No new trained parameters or altered weights.

| Paired fresh-process CPU workload (5 alternating pairs) | Prior median wall | 0.4.1 median wall | Prior peak RSS median | 0.4.1 peak RSS median | Exact outputs |
|---|---:|---:|---:|---:|---:|
| Seven previously used real recordings: 3 AV + 4 direct acoustic | 5.535 s | 1.551 s | 498.30 MiB | 65.60 MiB | 213/213 each run |
| Independent calibrated RGB-D + 2 speech recordings | 4.350 s | 2.474 s | 565.16 MiB | 367.06 MiB | 105/105 each run |

Both source-detached workloads include opening/verifying the local catalog/world and executing the same recorded queries. The reductions are 71.98% wall / 86.84% RSS and 43.12% wall / 35.05% RSS, respectively. Across the five independent-workload paired repeats, bootstrapped median relative wall reduction interval was [41.00%, 53.80%] and RSS reduction interval [35.02%, 35.84%]. These small-repeat intervals describe measured runtime variability, not general accuracy. The isolated NumPy/Pillow-only environment returned the same independent outputs with 2.569 s wall and 366.54 MiB peak RSS; Torch, Transformers and PyAV were absent.

The independent spatial source is the recorded TUM RGB-D Freiburg3 planar, untextured trajectory `nostructure_notexture_far` (two exact publisher archive downloads, original RGB/depth and separate motion-capture pose verification). Ten observed RGB-D records (2,711,240 measured nonzero depth points) and ten subsequent target-pose queries were chosen by a fixed chronological schedule. All 40 historical projection arrays matched exactly, with 80 original native array hash checks; the ordinary five-view median reprojected 91.52% of valid target pixels at 1.81 cm covered MAE. The latest observation alone covered 87.94% at 1.50 cm covered MAE (different support, not a fair accuracy win). The geometry uses supplied calibration and camera pose, not inference from arbitrary monocular video. Two real original LibriSpeech dev-other speech excerpts (642,400 native 16 kHz PCM samples, exact FLAC/PCM decode parity) supported numerical pitch/relative-energy queries, including ten independently recomputed energy summaries. Independent sources were never synchronized with each other. No media, native arrays or private checkpoints are distributed.

The previous AV regression retained all 15 semantic query results (234 ranked entries) exactly when sensory encoders were loaded and source media detached; measured encoder-on query wall time was essentially unchanged (2.365 s in both versions). The optional host API was import-checked, but host inference was not rerun in these engineering tests. No new independent AV semantic quality test was conducted. The patch does not establish better recognition, real-time ingest, 3D reasoning or AGI.

### 0.4.2 — calibrated horizontal acoustic bearing integration

The adapter uses measured impulse responses and recorded orientation, fixed spectral phase correlation and ordinary score-map EMA (no trained parameters). On two previously unopened real recordings from one room (120 seconds total, 2,398 complete past-support windows; 729 conservative singleton external-voice evaluation windows), equal-recording mean circular horizontal error was 30.29° for the strongest ordinary geometry baseline using the same frequency bins, and 22.48° with measured four-channel calibration (25.78% reduction). Individual recordings improved 44.24% and 0.81%. Equal-recording median error increased from 6.02° to 8.69°; within 15° changed from 64.96% to 65.95%, within 30° from 76.05% to 79.58%. An earlier full-band geometry baseline had 30.94° mean error and 67.32% within 15°. A six-channel measured variant and adaptive score memory did not improve on the four-channel ordinary baseline. This is conventional physical observation improvement, not new learned reasoning. Calibration and benchmark material are not distributed. The benchmark is conditional on annotated singleton activity for scoring only; those labels are not input to the estimator.

The generic source-only adapter and catalog/world integration were verified on eight already-exposed 60-second real recordings (480 seconds, 9,592 native causal windows). All 19,184 raw and smoothed angle predictions matched the frozen private reference exactly; full score maps differ by at most 2.78e-16 due to floating-point reduction order. The 552,960,000 raw PCM bytes match the native six-channel recordings; the four mapped channels alone are used for bearing. All 690,624 nearest measured directions match; no resampling or compression substitutes for waveform. In the actual source/calibration/pose-detached world readout, 9,592 valid predictions, 9,592 not-yet-available requests and 9,592 mismatched-domain queries behaved as expected, as did 9,592 catalog results and 80 window-scoped native waveform/map checks. The offline readout imported no Torch, SciPy or HDF5. Verification on the CPU container: ingest plus verification of eight independent caches 7.59 seconds (peak RSS 373.59 MiB); opening the detached world 1.44 seconds, subsequent audit queries 0.90 seconds (peak RSS 48.67 MiB). This is offline recorded replay, not live sensor or semantic-model latency; no cross-room or overlapping-talker generalization claim.

A real mono LibriSpeech excerpt was also decoded losslessly and used to verify backward compatibility against the original 0.4.1 implementation: 215/215 legacy world query outputs matched when the new implementation reopened the old manifest, and 215/215 also matched in a mixed catalog with a bearing source. The new bearing source remained accessible in that mixed catalog. The pinned NumPy 2.2.6 offline environment independently replayed all eight bearing sources without SciPy, Torch or HDF5. Model-backed AV and RGB-D inference were not rerun in this integration pass.


## Directional world memory (0.4.3, I54–I56)

A fixed, ordinary geometric baseline was evaluated on recordings from the public EasyCom dataset (publisher revision pinned for private reproducibility; dataset license remains separate from Apache-2.0 source code). It uses anonymous calibrated observation rays and measured sensor rotation. No identities or ground-truth target labels are accepted by the inference component.

In the prospective I55 evaluation on four previously unopened 20 fps, 60-second clips, comparing world-frame stationary direction with local-frame stationary direction on naturally missed observations, the pooled common angular MAE decreased from 3.5146° to 2.1406° (39.09%); predictions within 10° increased from 130/141 to 141/141. Unsupported in-view stale predictions decreased from 202 to 167 (17.33%; missing annotation support does not prove absence). There were 35 natural reappearance events. This is bearing accuracy on a constrained measured-pose task, not metric 3-D accuracy, identity tracking or semantic understanding. All of these clips are now exposed; no independent reserve remains in this dataset.

I56 integrated exactly the fixed successful algorithm. Across eight previously evaluated recordings (I54 and I55, 9,600 frames at 20 fps, 19,661 calibrated observations, 20,367 track-state rows), replay of the original source-hashed detector output and independently reobtained measured calibration/pose files reproduced all eight frozen state-file hashes. Local/world ray components matched exactly (maximum absolute difference 0), as did anonymous track indices, age, observation status and measured field support. All 24 causal-prefix checks passed. This is a retrospective engineering regression, not a second independent accuracy result.

| CPU measurement | Result |
|---|---:|
| Exact frame/boundary World queries | 9,640 / 9,640 |
| Original bearing compatibility (one actual 60-second source, 1,199 windows) | 3,597 / 3,597 queries |
| Original acoustic compatibility (one actual LibriSpeech utterance) | 215 / 215 queries |
| Mixed catalog (direction, old bearing, old acoustic; separate source clocks) | 5,017 / 5,017 queries |
| Total post-detector direction ingest, eight recordings | 0.619 s |
| Total cached direct frame-state reads | 0.267 s |
| Direction stores (including exact caller observation arrays and state) | 4,054,559 bytes |
| Added learned parameters | 0 |

Source-detached replay through a fresh NumPy-only Python 3.12 environment preserved the query results without SciPy, Torch, detectors, model weights or input packages. Twelve additional API boundary checks used transformed copies of genuine inputs (invalid pose, gaps, delayed availability, missing timestamps, read-only native results and corruption rejection); these are software correctness probes, not additional accuracy examples. Native ray caches are not raw video and omit detector cost; the measured I55 video decode + detector time was 49.67 s for 240 s of source footage, separate from the post-detector runtime. AV semantics, RGB-D projection accuracy and generalization were not rerun in this integration.

The direction_session.py source includes no detector or private data. The user supplies calibration/poses/rays; the implementation is not an independent claim of learned novelty. No dataset images, waveform recordings, source-derived individual records, calibration samples or learned weights are bundled. See [DIRECTION.md](DIRECTION.md).


## 0.4.4 — optional model-native classifier evidence

On three actual EPIC-SOUNDS validation recordings, an existing pretrained Auditory SlowFast checkpoint (26,068,628 parameters; publisher repository, no ACWA training) produced native 44-class scores and 2,304-dimensional latent features on 98 complete two-second AV windows. A pilot group and two separate recordings fixed before evaluation were used. The published benchmark annotations specify audio, not visual events. Windows without a labeled event are unknown, never forced negatives. On the two new recordings (40 labeled windows), existing generic CLAP audio retrieval reached top-1 4/40 (10%), top-5 9/40 (22.5%); the specialist reached top-1 13/40 (32.5%), top-3 21/40 and top-5 27/40 (67.5%). A simple rank-mean combination with generic visual scores reduced top-1 to 2/40. The specialist is pretrained for this dataset; these results are a small recording-level diagnostic, not an official benchmark or evidence of ACWA improving a model's intelligence. Unseen participant and cross-domain generalization are not established.

The optional source-only interface retained 230,104 original native score/feature values exactly and returned 392 classifier queries plus 18 negative-domain/support checks with the source and model absent. 404 existing AV queries matched the preceding release independently; 9,640 direction and 5,017 mixed prior queries passed source-detached regression. Changing source identity, duplicating readouts, misaligning the AV interval or corrupting native score bytes was rejected. No model parameters were added by the interface. These are integrity and interoperability tests, not new semantic scores. Model weights, source recordings and derived feature arrays are not distributed.
