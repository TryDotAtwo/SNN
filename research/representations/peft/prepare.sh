#!/usr/bin/env bash
# Run on a disposable CUDA worker with the official PyTorch 2.6 runtime.
set -euo pipefail
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export PIP_DISABLE_PIP_VERSION_CHECK=1
# bitsandbytes imports a Triton runtime that builds a C helper on this image.
if ! command -v gcc >/dev/null && ! command -v cc >/dev/null; then
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev
fi
python -m pip install --no-cache-dir 'transformers==4.53.3' 'huggingface_hub==0.34.4' 'accelerate==1.9.0' 'pyarrow==19.0.1' 'bitsandbytes==0.46.1' 'peft==0.16.0' 'nvidia-ml-py'
python -m pip freeze > versions.txt
python -u corpus.py fp "$@" | tee fp.log
python -u corpus.py nf4 "$@" --nf4 | tee nf4.log
