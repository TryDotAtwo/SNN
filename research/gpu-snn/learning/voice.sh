#!/usr/bin/env bash
# From work after concurrent.sh. See voice_plan.md for third-party terms.
set -euo pipefail
L=$(cd -- "$(dirname -- "$0")" && pwd)
R="$L/../recall"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
umask 077
mkdir -p voice/encoders
(cd voice/encoders && python3 "$L/voice_models.py")
(cd voice && python3 "$R/vidtimit.py" private && python3 "$R/panels.py" .)
python3 "$L/voice.py" voice queries/0 build voice-results
python3 "$L/voice_summary.py" voice-results
