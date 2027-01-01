# ACWA Direct AV 0.4

Local waveform and video evidence indexing for research. See the [project overview](../README.md) and [evaluation report](EVALUATION.md).

## Inputs and outputs

- `fast_av_timeline.py ingest INPUT OUTPUT "QUERY"`: synchronized audio/video, at least two seconds and sufficient distinct source frames. The output directory must be new. Complete two-second windows only; a short tail may be omitted. Discontinuous or invalid observations are rejected rather than fabricated.
- `fast_search.py OUTPUT "QUERY"`: new English semantic queries against cached native visual and acoustic evidence. The visual score conditioned on an ingest query is only available for those original queries. New queries use stored unconditioned frame/MIT representations and CLAP embeddings.
- `audio_timeline.py ingest INPUT OUTPUT`: standalone real WAV or audio-bearing media. The whole recording, half-second windows and approximately two-second groups are indexed.
- `audio_timeline.py query OUTPUT "QUERY"`: similarity rankings by granularity. Scores are not calibrated probabilities; the event presence field remains unknown.
- `verify_fast.py OUTPUT`: re-decodes the actual source and checks PCM, source frame indices, PTS, pixel hashes and native index integrity.

Each index retains the original source file, timestamps, decoded PCM, hashes and exact native tensors. Storage grows with input length. RMS and peak dBFS report digital signal level, not sound pressure level or perceptual loudness.

## Environment

Linux x86-64, Python 3.12, curl and a network connection for initial weights. `setup-fast-linux.sh` installs CPU dependencies and both default encoders. `setup-linux.sh` installs the audio-only environment; `--gemma` optionally downloads EmbeddingGemma2 (experimental older pathway, roughly 1.49 GB). Windows, Android, GPU and real-time streaming have not been validated. Use the commands in the [root README](../README.md). The prior private package was re-extracted and replayed successfully with previously installed verified dependencies and model files; this is not a claim of independent cross-platform installation testing.

The default AV model pair is frozen; ACWA handles time-indexed evidence, exact native storage and readout. The optional older semantic timeline is retained for experimentation, not the default video route. The public runtime excludes historical unrelated V-JEPA/readout experiments and their weights.

## Source layout

- `single_decode.py`, `fast_av_timeline.py`: one-pass observation decoding and ingestion
- `fast_search.py`, `verify_fast.py`: cached query and evidence audit
- `audio_timeline.py`, `audio/audio_memory.py`: native acoustic processing
- `visual_specialist.py`: pretrained XCLIP
- `native/acwa_native`: reusable evidence store, time index, model adapters and world-state interfaces
- `models/`, `audio/models/`: official pinned model metadata, not weight copies

All code assumes trusted local inputs and model files. Do not share indexes if their source recordings contain private information.

## License

Original ACWA source code is released under [Apache 2.0](../LICENSE). Pretrained models and datasets retain their independent terms; see [licensing scope](../LICENSING.md) and [sources and attribution](DATA-AND-LICENSES.md).

### Terminal partial window support

The Fast AV timeline now includes a terminal partial window only if it contains at least eight distinct actual selected video frames and 160 ms of aligned audio. Unsupported remainder is explicitly recorded. No duplication or interpolation. Complete 2-second window embeddings are evaluated in the original batch; the partial window runs separately and may require an extra video decode. See the integrated Core evaluation for the three-recording compatibility check.
