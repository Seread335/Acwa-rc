# ACWA Perception Memory Core — 0.2.1 source preview

ACWA is an experimental, local perception and memory component. This release extends the existing typed memory and Direct AV encoders with a shared, relocatable audiovisual session. Existing single-file commands remain available. It does not replace the older RC16 or Sense releases.

## What is included

- **Native input:** XCLIP video encoder (8 distinct real frames in an explicitly selected time window) and CLAP2-XXS waveform encoder (no speech-to-text). Exact encoder outputs, intermediate final hidden states, physical frame timestamps or PCM samples, and source hashes are retained. The language bridge uses the encoder's native pooled vector; ACWA does not additionally quantize or compress it.
- **Typed memory:** local verified records, strict modality checks, exact tensor types/shapes/checksums and explicit unknown state.
- **AV session:** reuse the established Direct AV 2-second synchronized native cache, with multiple source recordings in one typed memory. A single shared encoder load supports new text queries across all sources; the source media need not be reopened. The causal time lookup refuses to return a window before its end.
- **Optional LLM bridge source:** three model-specific small adapters for one shared frozen SmolLM2-135M. The research checkpoints are **not distributed in this public source preview**. A compatible, verified private checkpoint directory is required for `ask`. The raw encoder and cache inspection work without any learned ACWA bridge weights.
- Not a general-purpose 3D model, an AGI, learned cross-modal semantic fusion, or a claim of real-time full-frame video understanding. Existing spatial bridge reads an explicitly typed metric relation from a calibrated geometry system; raw 3D input is not included in this CLI.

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
