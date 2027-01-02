# Calibrated acoustic bearing evidence

This optional local, model-neutral sensor adapter provides time-scoped horizontal acoustic bearing estimates from recorded multi-microphone PCM and physically measured directional impulse responses. It is a conventional calibrated phase-matching method with a fixed causal score-map EMA, not learned ACWA weights or a speech activity detector. It does not transcribe, identify a person, infer words, calculate range or 3D position, or establish that a speaker is present. A margin is a diagnostic separation between raw direction scores, not a calibrated probability. Noise, overlapping sources, microphone placement, calibration coverage and pose errors can all make a bearing wrong.

## Inputs

Use recordings and genuine measured calibration/pose data for which you have permission. No recording, calibration data, pretrained model, or learned weight is included.

The tested configuration is intentionally constrained: native 48,000 Hz signed PCM32 multichannel WAV; four distinct microphones with known correspondence to the measured response; 100 ms complete windows, 50 ms cadence, 54 spectral bins from 300 to 3480 Hz. No source waveform resampling or quantization. Other sample rates and layouts require separate validation.

Supply two local NPZ files (no object arrays):

| Calibration array | Required content |
|---|---|
| `ir` | Real measured impulse responses, floating point [samples, directions, channels], 2–4800 samples |
| `directions` | [directions, 3] actual local unit vectors, same order as IR |
| `mic_channels` | Four distinct zero-based recording channel indices |
| `calibration_channels` | Four corresponding zero-based IR channel indices in the same order |
| `sample_rate` | Scalar 48000 |
| `origin_sha256` | String scalar identifying the original measured calibration file |

| Pose array | Required content |
|---|---|
| `center_sample` | Strictly increasing integer native sample indices; first complete window centers at 2400 and subsequent grid steps of 2400 |
| `world_from_local` | [centers, 3, 3] proper measured rotations mapping local column vectors to the declared world frame |
| `pose_available_sample` | Integer native source sample clock when each rotation is available, not before its center |
| `origin_sha256` | String scalar identifying the original pose file |

Directions and rotations must use the same right-handed coordinate convention. The horizontal grid is `(sin(azimuth), 0, cos(azimuth))`: zero along +Z, positive toward +X, +Y vertical. A pose gap is not interpolated; the EMA resets on the next available window. Only complete windows with supplied rotation are processed. The package hashes are checked at ingest; the original calibration and pose identities are declared by the caller, not independently authenticated by the adapter. Ensure that calibration channel correspondence, coordinate axes and source-time alignment are physically correct.

## Use

Use the small CPU-only ingest environment (SciPy for WAV/FFT); offline reading requires only the existing NumPy/Pillow environment. On Python 3.12 install with `pip install -r requirements-bearing.txt` in a separate virtual environment; other model-backed operations retain their existing requirements.

```sh
cd perception-core
python bearing_session.py ingest /path/to/native.wav /path/to/measured-calibration.npz /path/to/recorded-pose.npz /path/to/catalog-root/bearing-cache --frame my-calibrated-world
python bearing_session.py inspect /path/to/catalog-root/bearing-cache
python bearing_session.py query /path/to/catalog-root/bearing-cache 50000 100000 --frame my-calibrated-world
python catalog.py build /path/to/catalog-root --bearing bearing-cache
python catalog.py inspect /path/to/catalog-root
```

The query shown selects the first 50 ms center, only available at 100 ms or later if the recorded pose is also available. Use actual source identity and frame from inspection. Times are integer source-relative microseconds, not measured live system latency. If an observation has no support, is not yet available, has a mismatched clock/frame, or has no directional score variation, the response is explicit unknown. The EMA's history support is distinct from the latest raw 100 ms evidence. If earlier poses arrive late, later EMA availability cannot precede that history.

The existing catalog supports `--bearing` alongside other cache types with distinct recording identities. To use the world CLI, create the catalog inside a dedicated world root, then bind with `--catalog` and query using requests with `op="bearing"`, `source_sha`, `clock="source-relative microseconds"`, `frame`, `at`, and `asof`. This operation returns physical estimate evidence, not a language-model answer. The same recording cannot be registered twice or silently synchronized with a different clock/frame. Existing pitch-only acoustic queries and AV/spatial behavior are unchanged. See the existing world CLI usage in README.

For model integration, `Catalog.native(source, "audio", at, asof, clock=..., frame=...)` returns only that window's exact PCM samples, raw score map, measured-direction indices and recorded rotation, with verified source/calibration/pose provenance. The native PCM is retained losslessly in the cache; the correlation map is derived evidence, not a replacement for the waveform. A snapshot does not expose future raw PCM through this API. Keep the cache private if the recordings themselves are private.

## Evaluation and limits

The fixed four-mic calibration matching method was checked privately on genuine recorded conversational audio. It improved mean circular horizontal bearing error on two previously unopened official test recordings from 30.29° (ordinary geometry phase baseline with the same sparse spectral bins and score EMA) to 22.48°; the median error increased, from 6.02° to 8.69°. The comparison is conditional on known singleton external speech for evaluation only; no activity labels are used at inference. The recordings are from one room and were captured with measured wearable pose. This is not a generalization claim across rooms, hardware or overlapping talkers. No private benchmark media, measured calibration, annotations, or derived weights are distributed.

The public integration reuses this frozen ordinary algorithm. It does not establish a new learned ACWA method or AGI. See EVALUATION.md for integration verification.
