# ACWA Perception Memory Core — 0.4.4 integrated source preview

ACWA is an experimental, local perception and memory component. This release extends the existing typed memory and Direct AV encoders with a shared, relocatable audiovisual session. Existing single-file commands remain available. It does not replace the older RC16 or Sense releases.

## What is included

- **Native input:** XCLIP video encoder (8 distinct real frames in an explicitly selected time window) and CLAP2-XXS waveform encoder (no speech-to-text). Exact encoder outputs, intermediate final hidden states, physical frame timestamps or PCM samples, and source hashes are retained. The language bridge uses the encoder's native pooled vector; ACWA does not additionally quantize or compress it.
- **Typed memory:** local verified records, strict modality checks, exact tensor types/shapes/checksums and explicit unknown state.
- **AV session:** reuse the established Direct AV 2-second synchronized native cache, with multiple source recordings in one typed memory. A single shared encoder load supports new text queries across all sources; the source media need not be reopened. The causal time lookup refuses to return a window before its end.
- **Optional LLM bridge source:** three model-specific small adapters for one shared frozen SmolLM2-135M. The research checkpoints are **not distributed in this public source preview**. A compatible, verified private checkpoint directory is required for `ask`. The raw encoder and cache inspection work without any learned ACWA bridge weights.
- Not a general-purpose 3D model, an AGI, learned cross-modal semantic fusion, or a claim of real-time full-frame video understanding. Existing spatial bridge reads an explicitly typed metric relation from a calibrated geometry system; calibrated RGB-D input is now supported by the spatial memory CLI below, independently of the frozen LLM bridge.

- **Calibrated spatial memory (0.3):** exact decoded uint16 depth, RGB, supplied calibrated pose and full valid world points share the existing native evidence index format. Historical projection uses observed surfaces only and returns unknown where unsupported. The current spatial CLI is separate from AV session ingestion: clock/coordinate domains must not be conflated.

- **Source-scoped perception catalog (0.3.1):** one API and CLI reference existing AV and spatial cache directories, expose exact numeric observations, and delegate query and projection to the verified engines. Independent recordings retain distinct clocks and coordinate frames. No learned fusion, additional sensor encoding, or duplicated native cache is introduced.

- **Same-recording Aria native observation (0.3.2):** synchronized actual RGB, direct eight-channel PCM and calibrated stereo estimates under one source identity and integer device clock. The new adapter reads a local VRS and supplied publisher open-loop estimated poses. It does not infer speech, video semantics or sound direction, and the estimated depth is not measured ground truth.

- **Same-source model representations (0.3.3):** optional linked XCLIP and CLAP feature cache over causal windows of actual Aria RGB and waveform. Native tensors and exact geometric observations share a verified source and query time. This is an interface for a downstream model, not evidence an LLM already combines all three modalities.

## Optional classifier evidence (0.4.4)

An independent encoder can supply its original class scores and latent tensors as a typed readout over an existing AV session. The new [classifier interface](CLASSIFIER.md) preserves the model identity, class order, observed time support and causal availability. Several encoders may coexist without automatic fusion. Scores are uncalibrated evidence, not verified facts. No new learned weights or classifier are included.

## Anonymous directional memory (0.4.3 source preview)

A new optional component accepts caller-supplied calibrated unit rays, measured camera rotations, exact frame timestamps and availability; associates nearby directions at a fixed 15° gate and retains world-frame bearing for at most 0.5 s. It is integrated with the existing native store, catalog and World API. Its typed state distinguishes observations from predictions and reports unknown for missing poses or unsupported query times. No detector, new learned weights, range or identity inference is included.

See [input contract and commands](DIRECTION.md) and the [evaluation record](EVALUATION.md). Source-detached queries require only NumPy; input processing needs SciPy. No private dataset, calibration or learned checkpoint is distributed.

## Calibrated acoustic bearing (0.4.2 source preview)

An optional four-microphone, measured-calibration bearing session accepts native 48 kHz PCM32 and supplied recorded sensor rotations. It exposes a typed horizontal bearing estimate and exact window-scoped numeric evidence through the existing catalog and world APIs. It does not detect speaker activity, infer range or identity, or translate sound into text. No calibration data or weights are bundled. See [input contract and commands](BEARING.md).

## Lightweight offline readout (0.4.1)

If a verified AV session, physical acoustic memory, or calibrated RGB-D catalog/world session already exists, numerical cache inspection and querying do not require Torch, Transformers, video decoders, sensory encoder parameters or host adapter weights. For these offline operations, install just NumPy and Pillow into a fresh Python 3.12 environment:

```sh
cd perception-core
python -m venv .venv-offline
. .venv-offline/bin/activate
pip install -r requirements-offline.txt
python session.py inspect /path/to/existing-av-session
python catalog.py inspect /path/to/existing-catalog
python world.py inspect /path/to/existing-world
python world.py query /path/to/existing-world /path/to/actual-queries.json
```

Use the existing recording identities and source-time metadata from inspection. Keep the complete repository and verified cache directories. A world query without `--weights` returns typed evidence, or direct physical/numerical readout; a semantic AV host answer is explicitly not loaded. AV ingest, semantic text search, the optional learned host, standalone raw-file commands and Aria-specific dependencies still use their respective full environments. Physical acoustic ingest also needs its optional audio dependencies. No cached tensor, source hash, timing gate, model weight or spatial estimate changed in this update.

Five alternating paired cold-process runs on seven previously used actual AV/acoustic sources returned the same 213 recorded query outputs in all runs, reducing median end-to-end wall time from 5.535 s to 1.551 s and peak RSS from 498.30 MiB to 65.60 MiB. A separate recorded RGB-D trajectory and two actual speech excerpts verified 105/105 exact query results, 40 exact historical projection arrays, and cold-process wall time 4.350 s to 2.474 s with peak RSS 565.16 to 367.06 MiB. These numbers include opening and verifying the existing cache. They do not represent faster sensory encoding or improved semantic reasoning. [Evaluation](EVALUATION.md) describes the scopes and limitations.

## Run locally

Python 3.12, CPU supported. Download official pinned encoder parameters. Model downloads are roughly 0.9 GB for both encoders; the optional text-only base is another 269 MB. No media is uploaded to an external service.

```sh
cd perception-core
python -m venv .venv
. .venv/bin/activate
# For an explicitly CPU-only installation:
pip install torch==2.7.1+cpu torchvision==0.22.1+cpu torchaudio==2.7.1+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python fetch_xclip.py
python fetch_clap.py
python cli.py ingest video /path/to/your-video.mp4 cache-video
python cli.py inspect cache-video
python cli.py ingest audio /path/to/your-recording.wav cache-audio
python cli.py inspect cache-audio
```

On Windows, activate with `.venv\Scripts\activate`. Use a fresh cache directory for each source. Video defaults to one window over the complete file; use `--start 3.0 --end 5.0` to specify a window. The verified audio path accepts PCM16 audio and refuses to silently quantize other formats. Both commands operate on local files. Use your own or appropriately licensed media.

If you have the matching private ACWA bridge checkpoints (not available in this public repository):

```sh
python fetch_text_model.py
python cli.py ask video cache-video --weights /path/to/private-weights
python cli.py ask audio cache-audio --weights /path/to/private-weights
```

`inspect` verifies all native tensor hashes without loading the encoder. For the optional LLM path, the code checks the exact checkpoint hashes and frozen base parameters. Three learned adapters are model-specific; the evidence interface is model-independent, but transfer of weights to other LLMs is not automatic.

## Unified AV session (0.2)

From the same `perception-core` directory and Python environment (keep the sibling `direct-av` directory from this repository):

```sh
# Both files are local recordings with actual video and audio streams.
python session.py ingest my-session /path/to/recording1.mp4 /path/to/recording2.mp4
python session.py inspect my-session
python session.py search my-session "hands clapping" "water being poured"
# Replace SOURCE_SHA with the actual 64-character source hash in my-session/session.json.
# Times are microseconds, relative to the common source origin.
python session.py at my-session SOURCE_SHA 3000000 --as-of-us 4000000
```

You can also use `python session.py build my-session my-session/existing-index1 my-session/existing-index2` to join already verified Direct AV caches located inside the session directory. The directory must not already contain a typed memory. Avoid Python's optimized `-O` mode; integrity checks use assertions, and these checks are not an authentication or untrusted-code sandbox.

- The session keeps the complete existing Direct AV native cache, including source timestamps, decoded PCM and uncompressed native arrays. It adds typed pooled tensors for existing model adapters, not another sensory model. Use `inspect` or `at` offline with encoder weights absent. If the original byte copy is moved away after verified admission, inspection reports it absent and verifies the retained cache rather than claiming a new source-media audit.
- Search supports arbitrary new text queries using the established unconditioned visual readout and direct audio embeddings. An original query-conditioned visual score is available only for a seed query used during indexing. Search still loads the pretrained encoders for their text-side readout; it does not re-decode or re-encode the original recordings.
- Relative retrieval scores do not establish event presence, sound-source identity, or general understanding. Unsupported and not-yet-observed time intervals return `unknown`. Keep the entire session directory together, and store it locally; the caches can contain private sensory data.

## Optional light query mode (0.2.1)

For an already indexed session, prepare the pinned text-side weights locally once:

```sh
python session.py prepare-readout readout
python session.py search my-session "hands clapping" "water being poured" --readout-dir readout
```

The extractor reads the exact official original XCLIP and CLAP2 checkpoints and preserves only the native, unquantized text-side tensors and required projections in local files. Both subset checksums, expected tensor identities, and tokenizer/config files are verified. No new training or additional sensory compression is involved. The initial extraction requires the original encoders; subsequent light queries can run with their full checkpoint directories absent. Keep the original encoders if you want to index more recordings. The normal shared-model query remains the default.

The light path instantiates the text architecture without allocating initialized full-size parameter copies, then assigns the verified native tensors. It loads approximately 82.86 million parameters rather than 223.88 million for a query. The two locally generated subset tensor files total about 331 MB; keeping both full and subset weights increases disk use. On the tested CPU, 5 alternating paired fresh-process runs on the same real session reduced median load-plus-query wall time by 43.0%; entire fresh-process time (including imports) by 18.6%; peak RSS by 10.7%. All returned window rankings matched, with maximum floating-point score difference below 0.000001. This is a query engineering optimization, not an improvement in recognition accuracy or video ingest speed.

## Verified experimental status

See [Evaluation](EVALUATION.md) for the actual evidence and limitations. The direct file-to-feature and cache replay paths passed regression on original media; understanding complex full videos remains unreliable.

## License

Original ACWA source code: Apache-2.0. The upstream models and datasets retain their own licenses. This release contains **source only**, public model metadata and aggregate metrics, not any raw research media, derived feature caches or trained ACWA weights. CLAP-derived audio bridge research used noncommercial ESC-50 data and its checkpoint is not distributed.


## Calibrated RGB-D spatial memory (0.3)

No model download or learned ACWA weights are needed for this path. From the full repository, install NumPy and Pillow. The camera must supply registered RGB and 16-bit depth PNGs, known metric depth factor, calibrated intrinsics, and a supplied rigid world-to-camera transformation (R, T), where camera coordinates = R @ world + T. Each admitted frame retains the original decoded native arrays and image hashes. The source SHA is the caller's recording identity; the CLI checks individual image bytes, not the entirety of a caller-supplied recording archive.

For each actual pose/depth/RGB observation, prepare metadata JSON with keys `depth_s`, `rgb_s`, `pose_s`, `K` (fx, fy, cx, cy), `pose` (R, T), `depth_factor`, `clock`, `frame`. Use physical timestamps in seconds and explicitly name the recording's time and world-coordinate domain. Supply the actual recording's SHA-256 as SOURCE_SHA. Repeat admission with different actual observations into the same cache:

```sh
cd perception-core
pip install numpy pillow
python spatial_session.py admit rgbd-cache SOURCE_SHA /path/depth.png /path/rgb.png observation.json
python spatial_session.py inspect rgbd-cache SOURCE_SHA
python spatial_session.py project rgbd-cache SOURCE_SHA query.json projection.npz
```

The query JSON has keys `start_s`, `asof_s`, `K`, `pose`, `shape` (height, width), `clock`, `frame`; optional `history` is 1–5. Supply a real camera pose at the query instant. The output contains the latest single-frame projection, union z-buffer, ordinary lower median and preserve-latest fill, plus per-pixel support count. The best ordinary multi-view baseline in the documented test was `median`; no adaptive accuracy improvement was established. Points within 0.1 m of the query camera are excluded by the existing projection routine. Zero depth means unsupported, not free space. Geometric readout is **estimated**, not measured at the query camera. It cannot reconstruct unobserved surfaces, infer absolute scale from uncalibrated RGB, or guarantee physical consistency with moving objects. RGB and depth timestamps are preserved separately rather than assuming perfect simultaneity.

The actual TUM benchmark can be reproduced using `evaluate_spatial.py`; install SciPy and OpenCV headless in addition to NumPy/Pillow. Download the original publisher archive and standalone groundtruth twice to different local filenames using the links in [EVALUATION.md](EVALUATION.md). Run:

```sh
python evaluate_spatial.py evaluation-output archive-a.tgz archive-b.tgz groundtruth-a.txt groundtruth-b.txt
```

The new output directory contains the verified source extraction, exact native cache, held projections, audit and per-query metrics. This evaluator uses measured poses and a fixed timestamp selection, not guessed geometry or synthetic data. Keep these source-derived data local; the release contains code and aggregate results only.


## One entry point for AV and spatial memory (0.3.1)

Build your AV session and calibrated spatial cache using the existing commands above, inside the same parent directory. The files stay in their original cache directories. For example, if you have an AV cache under `my-memory/av` and a spatial cache under `my-memory/spatial`:

```sh
python catalog.py build my-memory --av av --spatial spatial
python catalog.py inspect my-memory
python catalog.py search my-memory "water being poured"
python catalog.py project my-memory SPATIAL_SOURCE_SHA query.json depth-output.npz
python verify_catalog.py my-memory --spatial-request SPATIAL_SOURCE_SHA query.json --query "water being poured"
```

Use actual source SHA values reported by `inspect`; no fabricated timestamps or transforms. AV times are integer microseconds relative to their own source, not wall time. To query a source at a time with an explicit availability cutoff use `catalog.py at ROOT SOURCE_SHA AT ASOF --clock "source-relative microseconds"` for AV. Spatial takes seconds in its declared source clock and requires its declared coordinate frame (add `--frame`); a spatial `at` lookup only returns an exact measured depth instant, while `project` uses prior surfaces for an estimated view. Missing, future, or wrong-domain evidence returns unknown. Search is per-source AV ranking, not an assertion that an action occurred; timestamps from unrelated sources are not compared or fused.

For direct integration into another model, use the Python API from this directory:

```python
from catalog import Catalog
catalog = Catalog("my-memory")
# Use actual source identity and time values from the catalog:
# result = catalog.native(source_sha, modality, at, asof, clock=clock, frame=frame)
# If result["status"] == "observed", result["arrays"] exposes the read-only
# native encoder tensors or calibrated spatial arrays, with metadata and hashes.
```

The catalog takes a verified immutable snapshot of local cache paths and their source/manifest identities. Relative paths keep it relocatable. Build refuses overlapping caches, duplicate recording identities, paths outside the parent, and symlinks. Reopen the catalog after moving it or modifying underlying caches; do not mutate files while a snapshot is in use. A changed source or manifest invalidates the original catalog instead of silently replacing observations. Verification protects integrity under a trusted filesystem, not against an attacker who can rewrite all local files or race a running process. Do not run with `python -O` (existing lower-level integrity assertions must remain active).

Scope: this is a common evidence interface for separately recorded sources, not synchronized three-sensor reconstruction. No additional parameters, semantic accuracy improvement, or speed-up is claimed. See the evaluation report for exact same-cache replay, cross-run floating-point reproducibility limits and measured overhead.


## Same-device native Aria memory (0.3.2)

For an actual research-authorized Aria Gen2 VRS recording and its matching publisher open-loop MPS ZIP, install the optional native SDK and geometry dependencies in a separate Python 3.12 environment:

```sh
pip install projectaria-tools==2.4.1 opencv-python-headless==4.13.0.92 numpy==2.3.5 scipy pillow
```

The [official pinned Meta stereo tutorial](https://github.com/facebookresearch/projectaria_gen2_depth_from_stereo/tree/1d9e472adccd587dd75a821a01a997eeb9bbc315) links the sample recording and pose archive used in the evaluation. Follow the [dataset provider's terms](https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/dataset/pilot/download) and use authorized local files. The ACWA repository does not redistribute the source data, extracted sensor arrays or provider pose files.

```sh
mkdir my-memory
python aria_session.py ingest my-memory/aria /path/actual.vrs /path/mps.zip
python verify_aria.py my-memory/aria /path/actual.vrs /path/mps.zip
python catalog.py build my-memory --aria aria
python catalog.py inspect my-memory
python verify_catalog.py my-memory
```

The ingest command defaults to the first 24 positions at RGB index stride 5. Optional `--vrs-sha` and `--mps-sha` verify caller-provided archive identities. Only the RGB, synchronized front stereo and microphone streams are decoded. The latest preceding actual stereo pair and preceding publisher open-loop pose must satisfy timing limits; missing evidence stays unknown. The default geometry is the existing left/right-consistent SGBM rectified stereo estimator, with supplied calibrated transforms. All valid estimated depth points and original selected decoded RGB/stereo and original 8-channel 16 kHz PCM windows are retained exactly. The source clock is **integer device nanoseconds**, and each source image, microphone window, stereo pair and estimated pose retains its actual timestamp; auxiliary relative seconds in the index are not authoritative. The results are not full-frame-rate video perception. The pose is publisher-provided offline estimated odometry, not motion-capture truth or proof of online tracking; stereo points are estimates, not measured depth.

Read the source SHA and actual query timestamps from `aria-session.json` or `catalog.py inspect`. The Python API returns native read-only arrays:

```python
from catalog import Catalog
cat = Catalog("my-memory")
# Use a real query time in integer device nanoseconds and the source SHA:
# result = cat.native(source_sha, "audio", query_ns, asof_ns,
#                     clock="Aria device nanoseconds",
#                     frame="estimated MPS odometry world metres")
# For an available record, result["arrays"]["pcm_s16"] is actual native PCM.
# Other modalities: "video" -> rgb_u8; "spatial" -> estimated_depth_m,
# estimated_world_points_m, native stereo frames and calibrated transforms.
```

For CLI metadata lookup use `catalog.py at my-memory SOURCE_SHA QUERY_NS ASOF_NS --clock "Aria device nanoseconds" --frame "estimated MPS odometry world metres"`. The query instant must be a selected RGB timestamp, the availability cutoff must reach that query, and the domain must match. This conservative selection does not return a future sample or silently substitute another frame. Existing AV and RGB-D cache directories can be listed with `--av` and `--spatial` alongside `--aria` in one catalog; different source identities are never implicitly synchronized. Semantic AV search continues to apply only to encoded AV sessions, and the calibrated RGB-D projection command remains separate from Aria estimated stereo. No new learned weights are needed for this Aria adapter.


## Same-recording model-native AV representations (0.3.3)

This optional layer links frozen audio and visual encoder outputs to the calibrated stereo estimate at the same actual Aria query instant. The original native Aria catalog remains immutable. The linked feature directory is a separate verified child of the catalog root, pinned to the exact parent source and manifest. It is not another unrelated source added under the same identity.

Use the Aria SDK environment from 0.3.2 for planning and native extraction, and the pinned model environment from the installation instructions for encoding/readout. They are separate environments because the current Aria package's MoviePy/Pillow requirement conflicts with the pinned model Pillow version. Do not alter the original recording, make synthetic frames, or supply unverified poses.

Example with already-ingested actual Aria source under `my-memory/aria`:

```sh
# Aria SDK environment (actual VRS and matching pose cache already verified)
python aria_features.py plan my-memory /path/actual.vrs   --indices 20 30 40 50 60 70 80 90 100 110   --seed-query "a person moving through a room"   --seed-query "objects in a room"   --seed-query "environmental sound"   --new-query "a person walking"   --new-query "a voice speaking" > selected-windows.json
python aria_features.py prepare my-memory features /path/actual.vrs selected-windows.json
python aria_features.py verify-source my-memory features /path/actual.vrs

# Pinned model environment, original official checkpoint files already fetched
python aria_features.py encode my-memory features
python aria_features.py inspect my-memory features
python verify_aria_features.py my-memory features --reencode
```

The selection uses exactly eight actual timestamp-nearest RGB frames in a two-second interval, up to 125 ms from each 250 ms bin centre, and 32,000 actual native 16 kHz samples per channel ending no later than the query. The native microphone source has eight channels; CLAP's intrinsic representation may downmix them, but the original multichannel PCM and integer timestamps are retained. Exact selected RGB arrays are saved once per source frame index; the original continuous PCM segment is saved once for the overlapping windows. This is not full-native-frame-rate video encoding. Spatial depth follows the existing Aria stereo estimate; no unseen surfaces, audio direction, speech transcription, or new semantic recognition is inferred.

Use actual device-clock nanoseconds from the plan. The read-only native bundle API is:

```python
from catalog import Catalog
catalog = Catalog("my-memory")
linked = catalog.model_features("features")
# actual query_ns and asof_ns are integer device time from selected-windows.json.
# result = linked.native("video", query_ns, asof_ns,
#                        clock="Aria device nanoseconds",
#                        frame="estimated MPS odometry world metres")
# result["arrays"] holds original XCLIP model tensors, including
# vision_last_hidden, mit_last_hidden, mit_pool, video_embeds.
# "audio" returns CLAP's direct waveform embedding; "spatial" returns
# the existing exact matched estimated spatial native bundle.
```

For the CLI use `aria_features.py at ROOT features QUERY_NS ASOF_NS --clock "Aria device nanoseconds" --frame "estimated MPS odometry world metres"` to inspect the linked records. Provide a real cutoff `aria_features.py search ROOT features ASOF_NS "a person walking"` for new query retrieval. No future windows can be returned; the scores rank candidate intervals rather than verify an event occurred. The ordinary native readout is preserved. No new ACWA model parameters are trained, and the linked feature cache is not a final language-model bridge.


## Physical acoustic memory (0.3.4)

Read original mono PCM16 recordings locally without a speech-to-text model. The optional acoustic path uses Praat autocorrelation (60–600 Hz) and centered 20 ms waveform RMS relative to digital full scale, sampled on a 10 ms grid. The original PCM and exact Praat time/frequency arrays are retained in the existing native evidence store. It adds no learned weights; does not infer emotion, calibrated sound pressure, semantic meaning, or source location. It is offline: queries before the recording ends explicitly return unknown.

```sh
cd perception-core
pip install numpy==2.2.6 soundfile==0.14.0 praat-parselmouth==0.4.6
python acoustic_session.py ingest /path/to/mono-pcm16.wav catalog-root/acoustic
python acoustic_session.py inspect catalog-root/acoustic
# All query times are integer microseconds; use the actual recording duration for as-of.
python acoustic_session.py query catalog-root/acoustic 0 200000 RECORDING_DURATION_US
python catalog.py build catalog-root --acoustic acoustic
python catalog.py inspect catalog-root
python verify_catalog.py catalog-root
```

The same Catalog API can hold independent acoustic, AV, calibrated spatial and Aria sources, without equating their clocks. Use `Catalog.native(source_sha, 'audio', at_us, asof_us, clock='source-relative microseconds')` to access the exact numerical bundle. Use `Catalog.acoustic[source_sha].query(start_us, end_us, asof_us)` for physical interval summaries; unvoiced pitch is unknown. Query-time loading needs NumPy only and does not reopen media or import Praat. The full private cache contains original waveform samples: keep it locally.

On eight real held recordings (59.4 s), 384 interval queries were exactly reproduced from the source-detached cache in 47.6 ms including verified catalog loading. Five paired CPU runs reduced median elapsed time for twelve successive query workloads from 1.728 s with repeated direct extraction to 0.275 s including the first ingest and verified reopening (median paired reduction 84.4%, bootstrap interval 79.2–84.9%). Extracting once with all queries known in advance was faster (0.149 s): cache reuse is for persistent new queries, not faster one-off processing. See [Evaluation](EVALUATION.md).


## Unified world session (0.4.0)

`world.py` binds existing standalone raw video/audio evidence and a verified Catalog into one immutable, source-scoped world session. It loads a single frozen SmolLM2-135M host and the three matching optional learned ACWA adapters when supplied. Physical acoustic and calibrated RGB-D evidence remain independently queryable. No ASR, no caption intermediary and no implicit synchronization of independent recordings. The original perception encoders keep their own native semantics and sampling; the host receives numeric adapter tokens, not arbitrary source pixels.

Setup follows the existing CPU instructions above; install the optional acoustic dependency if needed. Use actual native media and calibrated RGB-D inputs:

```sh
python cli.py ingest video /path/to/video.mp4 my-world/video
python cli.py ingest audio /path/to/mono-pcm16.wav my-world/audio
python acoustic_session.py ingest /path/to/mono-pcm16.wav my-world/catalog/acoustic
# For a distinct source with both video and audio:
python session.py ingest my-world/catalog/av /path/to/other-video.mp4
# Optional measured RGB-D frames, see spatial_session.py metadata requirements above.
python spatial_session.py admit my-world/catalog/spatial SOURCE_SHA depth.png rgb.png metadata.json
python catalog.py build my-world/catalog --acoustic acoustic --av av --spatial spatial
python world.py bind my-world --single video --single audio --catalog catalog
python world.py inspect my-world
python world.py query my-world queries.json --weights /path/to/private-weights
```

Omit unavailable sources and flags, and keep source IDs distinct across standalone semantic caches and AV sessions. For a standalone audio file and an acoustic timeline from the same bytes, the same source hash explicitly connects the two readouts without equating other recordings.

A query file is a JSON list of objects which refer to **actual** source identifiers, times, clock and coordinate frame from inspect. Video/audio operations are `op`, `source_sha`, `clock="source-relative microseconds"`, integer `at` and `asof`; optional `prompt` defaults to an experimental recognition prompt, not a general question answering model. Acoustic operations have `op="acoustic"`, `start`, `end`, `asof` in source microseconds. A spatial operation requires `op="spatial"`, measured source/clock/frame, `at`, `asof`, two user-selected integer pixel rectangles `a` and `b` ([x0,y0,x1,y1]), `axis=0` for camera X or `axis=1` for camera Z, and `polarity=0` for smaller or `1` for larger. Pixels without valid depth are not fabricated. The direct geometry answer is authoritative; the learned spatial readout abstains if it disagrees or the measured difference is ambiguous. These are measured regions, not autonomously identified objects.

The spatial bridge uses a sign-preserving **adapter-only** bound of ±0.1824625 m (90th percentile of 1,076 earlier actual training relation magnitudes). The raw metric margin, depth, world points and all native outputs remain unchanged. The transform is specific to this trained spatial adapter, not a new physics model. On eight actual held calibrated RGB-D observations from a separate scene, 48/64 fixed queries were supported; raw host free-word agreement 18/48, bounded host 48/48, ordinary direct geometry 48/48. The 16 unsupported/ambiguous queries remain unknown. This is robust numerical readout, not new 3D perception.

The Direct AV index now includes a terminal partial window when it supports eight physically distinct actual frames and at least 160 ms of aligned audio. No repeated or invented frames. Unsupported short/gapped remainder is reported. A second video decode can be necessary for the partial window. Complete windows preserve the old encoding batch. In three actual previously seen videos, all 22 old complete windows matched exactly and all three supported tails were included (3.663 s total), 25 windows overall. This is whole-duration window coverage, NOT full-frame semantic encoding.

**Status:** source-only integrated preview, not AGI. Three learned weights (1,517,632 parameters total) are experimental and specific to the frozen host (134,515,008 parameters). They are not distributed in this public repository. The base and sensory encoders can be fetched from the pinned official sources; omit `--weights` for direct numerical/observational readouts. Private weights require separate authorized access, and the audio adapter is restricted to research/noncommercial use due to its training-source terms. Video and audio recognition are limited: on actual previously seen regression inputs, 4/5 video and 7/12 audio free-prefix matches vs 0/5 and 0/12 wrong-input/text-only controls. General arbitrary video QA is not established. See [Evaluation](EVALUATION.md).
