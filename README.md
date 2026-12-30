# ACWA-Sense 0.4 — independent research review candidate

ACWA = Adaptive Class Weight Adjustment, a research project evolving from adaptive class weighting into learned reliability and audiovisual memory. This version is a small learned joint memory on a frozen Qwen2.5-Omni-3B Thinker. The included code and ACWA weights are real, and were trained and evaluated on real recordings. This is not a stand-alone foundation model or AGI. The Qwen base has 4,703,464,448 original Thinker parameters; ACWA's joint learned readout contains 40,771 parameters per seed (three-seed ensemble). Qwen weights were not trained by ACWA and are not distributed here.

## What you can do

- Ingest a local 7–23 second video with audio: native visual/audio encoders consume the actual pixels and waveform, with no speech transcription. The visual stream is sampled at ~1 Hz using source timestamps; this is offline clip processing, not real-time continuous video or metric 3D reconstruction.
- Search the stored memory for one of 45 learned action/sound labels and rank candidate 2-second time intervals. Results are not calibrated event detections and must not be interpreted as proof an event exists or is absent.
- Compare three-choice answers from ACWA's trained joint memory, a learned question-only control, and the same native Omni model. These results are not guaranteed correct; the readout is trained on three-choice questions, not general language generation.
- Inspect ordinary native Omni code and optional earlier chunk-based native-memory example. This is distinct from the learned whole-clip readout used in evaluation.

## Setup

Tested environment: Linux x86-64, Python 3.12, CPU Torch 2.7.1, FFmpeg and FFprobe, curl, approximately 10 GB of model files, peak process memory around 7–8 GiB. Allow 12 GB RAM and at least 18 GB available disk for setup/cache overhead. Windows native is untested; WSL2 with Ubuntu may work but has not been verified. CPU-only inference depends on bitsandbytes support and CPU capabilities. Input clips must contain aligned audio/video streams (start-time offset below 75 ms).

Use a dedicated directory on your own computer; install FFmpeg, curl, Python 3 and venv from your OS package manager. In the project folder:

```sh
sh SETUP-LINUX.sh
. .venv/bin/activate
python reviewer_cli.py list-events
python reviewer_cli.py ingest --video /path/to/your-actual-video.mp4 --cache my-memory
python reviewer_cli.py search --cache my-memory --event "action: Indicating a region with the hand"
python reviewer_cli.py compare --cache my-memory --question "Write your own question about the clip" --choices "First answer" "Second answer" "Third answer"
```

The last command is a usage template, not data or a benchmark result. Use a real video and your own real observations. Ingest and compare load the pinned Qwen model locally; search does not need to load Qwen again. Inference does not upload the clip or call an API. Cache files contain numerical features derived from your input and should be kept private.

If setup fails, share the error message along with OS, CPU and Python version, not private media or caches. Reviewers should record the source/time where an event actually occurred, evaluate all relevant results including mistakes, and compare with conventional approaches. See RESULTS.md for verified evaluation and limitations.

## Licensing and data

Qwen2.5-Omni-3B, official revision `f75b40e3da2003cdd6e1829b1f420ca70797c34e`, is subject to the Qwen Research License Agreement (non-commercial research use). See LICENSE-QWEN.txt and NOTICE.txt. The setup script downloads the two original official model shards, verifies publisher hashes, and creates a local Thinker-only index; no Qwen weights are distributed here. See https://huggingface.co/Qwen/Qwen2.5-Omni-3B.

Data: Google DeepMind Perception Test (CC BY 4.0), https://github.com/google-deepmind/perception_test. Actual publisher recordings and human annotations were used for training/evaluation; no synthetic data. No raw recording, question/answer annotations, or derived individual clip cache is included. The proposed review package is not yet publicly licensed or authorized for redistribution; publication terms must be approved by the ACWA project owner.

This is a private candidate for review, not an approved public release.
