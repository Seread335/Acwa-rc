# ACWA-World — RC16 Research Preview
**Public code and checkpoints | 0.1.0rc16 | 30 December 2026**

## What is ACWA?

ACWA-World is an experimental continuous sensory-state and memory system. It evolved from the Adaptive Class Weight Adjustment (ACWA) project: instead of adjusting class weights alone, the research now investigates how to allocate trust to current observations, historical observations and different sensory streams. The original classification loss is not a direct component of RC16 and its contribution to RC16 accuracy has not been established.

ACWA links calibrated physical observations across time, keeps current evidence separate from historical estimates, and exposes numeric spatial and acoustic tokens. It uses classical geometry and signal processing plus small, real-data-trained neural heads; it is **not** a unified multimodal foundation model or AGI.

| Release component | Contents |
|---|---|
| Algorithm | Causal world state, stereo and LiDAR geometry, memory, native audio descriptors and evidence reader |
| Models | Three 13→32→1 reliability families; two audio onset/activity heads |
| Checkpoints | Four original NPZ files containing 10,339 learned scalars across independent heads |

The research reference 1.21.8 remains unchanged. RC16 is a runnable implementation preview, not a claim of superior general accuracy. It does not infer metric 3D from an arbitrary monocular MP4, transcribe speech, identify arbitrary acoustic sources or understand video semantics.

## Install and verify
Use Python 3.12 x64 (fresh Linux installation was tested; Windows/Android device installation was not). From the repository directory:
```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -e .
python tools/verify_release.py
python -m acwa_world --help
```
For calibrated stereo: `python -m pip install -e ".[stereo]"`.
For native Aria with matching VRS/pose: `python -m pip install -e ".[aria]"`.
The downloadable public repository does **not** bundle raw or derived third-party recording samples or private viewer data. Supply compatible, authorized, genuinely recorded inputs. No synthetic data are claimed.

## Run inference on real audio
Provide your own authorized actual recording as 24 kHz, stereo, signed 16-bit PCM WAV:
```sh
python -m acwa_world audio-events --wav your-recording.wav --out audio_result --mode temporal --stream
```
This returns experimental annotation-onset and activity probabilities from waveform features, not transcription or audio classes. It is domain-sensitive. For an optional exact *noncommercial research* public source recording, install FFmpeg/ffprobe and run:
```sh
python tools/refetch_audio_example.py audio_original
python -m acwa_world audio-events --wav audio_original/P15_01-actual-24k.wav --out audio_result --mode temporal --stream
```
The downloader verifies the original publisher bytes and the converted PCM hashes. This sample was seen in development, not independent evaluation.

## Other genuine inputs

- `python -m acwa_world stereo --help`: rectified, calibrated, synchronized stereo pairs with measured/estimated pose and timestamps. Manifest fields: inspect `acwa_world/stereo.py`; do not invent calibration or pose. Default fixed mode is ordinary geometry/memory, learned forest/multisite modes experimental.
- `python tools/refetch_arkit.py --help` and `python -m acwa_world arkit --help`: native ARKitScenes with matching depth, confidence, calibration and pose, or your compatible real dataset.
- `python -m acwa_world aria --help`: native synchronized VRS and compatible estimated device poses; `--stream --tokens` creates chronological spatial/acoustic evidence, not semantic embeddings. Pose is an input; not live pose estimation.
- `python -m acwa_world replay-evidence --help`: inspect/replay already computed sensor tokens; it is not new inference.

See [MODEL-CARD.md](MODEL-CARD.md), [HUONG-DAN.md](HUONG-DAN.md), [DATA-AND-LICENSES.md](DATA-AND-LICENSES.md) and [evidence/RC16-validation.md](evidence/RC16-validation.md). The original ACWA source code is licensed under [Apache 2.0](LICENSE); the bundled RC16 checkpoints and dataset use remain subject to separate noncommercial research terms (see [licensing scope](LICENSING.md)). This research preview is not suitable for safety-critical decisions.
