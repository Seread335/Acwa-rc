#!/bin/sh
set -eu
command -v ffmpeg >/dev/null
command -v ffprobe >/dev/null
command -v curl >/dev/null
python3 -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
pip install -r requirements-native.txt
mkdir -p model sources
python fetch_omni.py
python make_thinker_view.py
