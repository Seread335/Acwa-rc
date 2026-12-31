#!/bin/sh
set -eu
cd "$(dirname "$0")"
python3.12 -m venv .venv
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1
.venv/bin/pip install numpy==2.2.6 timm==1.0.32 av==19.1.0 requests pillow soundfile transformers==5.23.0 sentence-transformers==6.3.0 accelerate open_clip_torch==4.2.1
.venv/bin/pip check
.venv/bin/python audio/fetch_model.py
if [ "${1:-}" = "--gemma" ]; then .venv/bin/python fetch_model.py; fi
