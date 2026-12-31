# ACWA Perception Memory Core — 0.1 source preview

ACWA is an experimental, local perception and memory component. This release adds a typed, checksummed memory interface and direct raw-file video/audio encoders on top of the earlier Direct AV work. It does not replace the older RC16 or Sense releases.

## What is included

- **Native input:** XCLIP video encoder (8 distinct real frames in an explicitly selected time window) and CLAP2-XXS waveform encoder (no speech-to-text). Exact encoder outputs, intermediate final hidden states, physical frame timestamps or PCM samples, and source hashes are retained. The language bridge uses the encoder's native pooled vector; ACWA does not additionally quantize or compress it.
- **Typed memory:** local verified records, strict modality checks, exact tensor types/shapes/checksums and explicit unknown state.
- **Optional LLM bridge source:** three model-specific small adapters for one shared frozen SmolLM2-135M. The research checkpoints are **not distributed in this public source preview**. A compatible, verified private checkpoint directory is required for `ask`. The raw encoder and cache inspection work without any learned ACWA bridge weights.
- Not a general-purpose 3D model, an AGI, synchronized multimodal fusion, or a claim of real-time full-frame video understanding. Existing spatial bridge reads an explicitly typed metric relation from a calibrated geometry system; raw 3D input is not included in this CLI.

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

## Verified experimental status

See [Evaluation](EVALUATION.md) for the actual evidence and limitations. The direct file-to-feature and cache replay paths passed regression on original media; understanding complex full videos remains unreliable.

## License

Original ACWA source code: Apache-2.0. The upstream models and datasets retain their own licenses. This release contains **source only**, public model metadata and aggregate metrics, not any raw research media, derived feature caches or trained ACWA weights. CLAP-derived audio bridge research used noncommercial ESC-50 data and its checkpoint is not distributed.
