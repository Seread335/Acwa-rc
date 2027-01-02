# ACWA-World

**Direct audiovisual perception and temporal evidence memory**

ACWA-World explores how an AI system can retain, retrieve and associate sensory observations over time. Originally developed as Adaptive Class Weight Adjustment, the research now investigates adaptive trust in observations, temporal memory and efficient reuse of sensory representations.

The runnable baseline release, **Direct AV 0.4**, processes genuine audio waveforms and video frames with pretrained encoders. It stores native representations alongside their timestamps and original observations, allowing later queries without decoding the source again.

The newest source preview, **[Perception Memory Core 0.4.4](perception-core/)**, extends direct file-to-native evidence and frozen LLM bridge interfaces with a unified, locally stored audiovisual session: ingest multiple recordings once, query shared memory and retrieve synchronized typed observations by time. An optional locally extracted readout mode avoids loading the full sensory encoders for cached queries. The same native evidence storage now also accepts calibrated RGB-D spatial observations with supplied camera poses and can reproject historical measured surfaces into a later view. No model training or target depth is needed for that readout. The source release does not include private learned bridge checkpoints. Its independent raw-input cache inspection works without them. A relocatable perception catalog provides a single API for source-scoped audio/video and calibrated spatial memory, including the original numeric bundles, without copying those caches. Independent recordings are not synchronized. A new Aria input adapter keeps actual native RGB, eight-channel microphone audio and estimated stereo geometry from one device clock in the same source-scoped catalog, without additional encoding; an optional linked feature cache also produces frozen XCLIP video and CLAP waveform representations with exactly the same source-time and geometry identities.

Optional measured-rotation [directional memory](perception-core/DIRECTION.md) persists anonymous calibrated rays across short detector misses. The integrated component retains native numeric observations and measured coordinate frames, not inferred identities or metric 3-D locations. See the [evaluation](perception-core/EVALUATION.md) for retrospective integration checks and limits.

Optional [classifier evidence](perception-core/CLASSIFIER.md) accepts native model scores and features with explicit source, model, time support and ordered class identities. It does not alter the host, infer facts or automatically fuse branches.

## Releases

| Version | Scope | Status |
|---|---|---|
| [Perception Memory Core 0.4.4](perception-core/) | Unified AV/spatial catalog, same-device Aria native evidence, linked model-native AV, physical acoustic memory, calibrated acoustic bearing, anonymous directional memory and optional classifier readouts | New source preview |
| [Direct AV 0.4](direct-av/) | Audio recognition, video event retrieval, time-indexed native evidence | Runnable baseline |
| [Sense 0.4](https://github.com/Seread335/Acwa-rc/tree/sense-0.4) | Experimental Omni integration | Earlier release |
| [World RC16](README-RC16.md) | Calibrated spatial and acoustic state, small learned heads | Earlier release, retained |

## Direct AV 0.4

```mermaid
flowchart LR
    A[Recorded video / audio] --> B[Local decoder]
    B --> C[XCLIP visual encoder]
    B --> D[CLAP2 audio encoder]
    B --> E[Original media and timestamps]
    C --> F[ACWA native evidence index]
    D --> F
    E --> F
    F --> G[Query and candidate time spans]
```

- **Audio:** reads waveforms directly; no speech-to-text stage.
- **Video:** encodes eight actual frames per two-second window with XCLIP. It does not process every frame at the source frame rate.
- **ACWA:** maintains original media, decoded PCM, time alignment and native encoder tensors; enables verified retrieval and reuse without an additional lossy compression step.
- **Model-agnostic interface:** the evidence store is separate from the encoders. Changing encoders requires a suitable adapter; interoperability does not imply transferable model weights.

### Quick start

Tested on Linux x86-64 CPU, Python 3.12. Install `curl` and allow internet access for the initial checkpoint download. Recommended: at least 4 GiB free RAM and several GB of disk space. Default encoders require approximately 896 MB of checkpoint downloads.

```bash
git clone https://github.com/Seread335/Acwa-rc.git
cd Acwa-rc/direct-av
sh setup-fast-linux.sh

# Index your own recorded audiovisual input
.venv/bin/python fast_av_timeline.py ingest video.mp4 video_index "A person clapping their hands."

# Search stored observations with a new query (no media re-decode)
.venv/bin/python fast_search.py video_index "Water being poured into a cup."

# Verify original media, timestamps and evidence index
.venv/bin/python verify_fast.py video_index
```

For independent audio-only use (downloads only the audio model):

```bash
sh setup-linux.sh
.venv/bin/python audio_timeline.py ingest recording.wav audio_index
.venv/bin/python audio_timeline.py query audio_index "A dog barking." "Rain falling."
```

The output ranks candidate intervals and similarity scores; it does not establish that an event exists. Use genuine, authorized recordings; English query descriptions are recommended. See [technical usage and limitations](direct-av/README.md).

## Empirical results

Results below use real published recordings, not synthetic examples. All counts are reported on their actual evaluation scope.

| Evaluation | Result |
|---|---:|
| ESC-10, 40 recordings, 8 candidate classes | 38/40 (95%) top-1; 40/40 top-3 |
| ESC-50, 80 additional recordings, 16 new candidate classes | **72/80 (90%)** top-1; 80/80 top-3 |
| Same 80 recordings, expanded to 24 candidate classes | 68/80 (85%) top-1; 78/80 top-3 |
| Perception Test, 16 labelled events in 8 videos: audio localization | 12/16 top-1; 15/16 top-3 |
| Same clips: visual frame-max localization | 9/16 top-1; 12/16 top-3 |
| Separate 8-video temporal-order test | 7/8 correct order; both event intervals correct in 2/8 |
| 19.33 s real video replay | 6.72 s ingestion + 1.50 s model initialization (CPU) |
| Three cached queries on replay | 0.094 s search + 0.136 s verification + 1.25 s model loading (CPU) |

The 80-recording audio test covered 400 seconds and 17,640,000 actual PCM samples. Source-byte and independent PCM audits passed on all 80 recordings. The mean full five-second audio encoding time was 35.3 ms on the tested CPU (preparation + forward only; not end-to-end streaming latency). Peak RAM for the video replay was about 1.9 GiB.

These measurements characterize frozen encoders and ACWA's evidence pipeline; they **do not establish an accuracy improvement over the pretrained models**. Video grounding is still limited, and no open-set recognition, general video comprehension or AGI claim is made.

[Full evaluation report, methodology, baselines and limitations](direct-av/EVALUATION.md)

## Models and weights

| Component | Parameters |
|---|---:|
| XCLIP base-patch32 (frozen) | 196,585,729 |
| CLAP2-XXS (frozen) | 27,293,041 |
| Total default pretrained parameters | 223,878,770 |
| Newly trained ACWA parameters in Direct AV 0.4 | 0 |

Checkpoints are downloaded from official pinned revisions and verified against publisher checksums. Ordinary model preprocessing can resize or resample the input; ACWA preserves the source observations and native outputs separately. The default public runtime does not ship unrelated historical experimental weights.

## Research boundaries

This is an experimental perception and evidence-memory system, not a standalone foundation model. It is not suitable for safety-critical decisions. Third-party datasets and model weights retain their original terms; the repository contains no third-party raw recordings or cached native media representations. See [data and model attribution](direct-av/DATA-AND-LICENSES.md).

Feedback through GitHub issues is welcome, especially reproducible failure cases with authorized real input.

## License

Original ACWA source code is licensed under [Apache 2.0](LICENSE). See [licensing scope](LICENSING.md) and [NOTICE](NOTICE). Third-party components, datasets and model checkpoints retain their separate terms; the RC16 learned checkpoints remain noncommercial research artifacts.


**0.3.4:** Optional offline physical acoustic memory for direct PCM16, pitch and relative waveform energy. No ASR, no added learned weights. Verified source-detached query and typed Catalog integration; see [Perception Memory Core](perception-core/README.md).


**Integrated Core 0.4.0** adds a unified world-session CLI, model-neutral native memory, optional one-host typed video/audio/spatial adapters, bounded physical spatial readout and supported terminal partial AV windows. This is a tested source-only research preview; the private learned checkpoints are not published. See [the usage and real-data evaluation](perception-core/README.md).

**0.4.1:** Dependency-light, offline native memory readout. Existing AV-session, catalog and world-session evidence queries can run without a language model, sensory encoders or PyTorch. On the otherwise identical CPU workflow, five paired cold-process runs on seven previously used AV/acoustic recordings reduced median end-to-end readout time by 71.98% and peak RSS by 86.84%; independent calibrated RGB-D and acoustic validation reduced these by 43.12% and 35.05%, respectively, with exact outputs. These are engineering improvements to cache readout, not recognition accuracy, ingestion speed or AGI. See [Perception Memory Core](perception-core/README.md).
