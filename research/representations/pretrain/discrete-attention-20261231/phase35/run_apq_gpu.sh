#!/usr/bin/env bash
# Reproducible CUDA first verification on the prior frozen APQ1 checkpoint.
# Uses public-domain PG2600 FIT only. Run on a real NVIDIA GPU, not a laptop
# unless separately authorized. No rental/purchase or network credentials.
set -euo pipefail
cd "$(dirname "$0")"
NVCC="${NVCC:-nvcc}"
python - <<'PY'
from pathlib import Path
import struct,hashlib
base=bytes.fromhex(Path('warpeace_scale_base_model.bin.hex').read_text())
mod=bytes.fromhex(Path('warpeace_scale_program_mix_q8.bin.hex').read_text())
assert hashlib.sha256(base).hexdigest()=='a0a93b1faf099a426b61bad36d9050b3a92dbd97b98813a8550846ba7ca496d5'
assert hashlib.sha256(mod).hexdigest()=='925d92af3ff3521d23b8ff99bb7651edfc2290d7d3814d104d5d04c249821ca2'
Path('frozen_apq.bin').write_bytes(b'IAC1'+struct.pack('<I',len(base))+base+mod)
PY
python aex_native_abi.py frozen_apq.bin frozen_apq.abi > abi_compile.json
if [[ ! -f pg2600_source.txt ]]; then
 curl -fLsS --max-time 120 https://www.gutenberg.org/cache/epub/2600/pg2600.txt -o pg2600_source.txt
fi
python - <<'PY'
from pathlib import Path
import hashlib
raw=Path('pg2600_source.txt').read_bytes()
assert hashlib.sha256(raw).hexdigest()=='2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b', 'source version mismatch (do not silently use different data)'
a=raw.index(b'\n',raw.index(b'*** START OF'))+1
fit=raw[a+1703936:a+2752512];assert len(fit)==1048576
Path('frozen_fit.raw').write_bytes(fit)
PY
# Query actual device, not a guessed hardware model; choose largest supported
# virtual architecture no newer than visible GPU, and native cubin if offered.
CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.[:space:]')"
[[ "$CAP" =~ ^[0-9]+$ ]]
VIRTUAL="$("$NVCC" --list-gpu-arch | sed -nE 's/^compute_([0-9]+)$/\1/p' | awk -v c="$CAP" '$1<=c' | sort -n | tail -1)"
[[ -n "$VIRTUAL" ]] || { echo 'No compatible virtual CUDA architecture'; exit 2; }
CODES=(-gencode "arch=compute_${VIRTUAL},code=compute_${VIRTUAL}")
if "$NVCC" --list-gpu-code | grep -qx "sm_${CAP}"; then CODES+=(-gencode "arch=compute_${CAP},code=sm_${CAP}"); fi
"$NVCC" -std=c++20 --prec-div=true --ftz=false --fmad=false -O3 "${CODES[@]}" -Xptxas=-v apq_device_driver.cu -lgmpxx -lgmp -o apq_device_driver
# First verified single stream; only then admitted occupancy-sized independent
# batch; physical batch may be chunked automatically on allocation failure.
./apq_device_driver frozen_apq.bin frozen_apq.abi frozen_fit.raw 256 1024 1 float verify | tee gpu_single.jsonl
./apq_device_driver frozen_apq.bin frozen_apq.abi frozen_fit.raw 256 1024 0 float verify | tee gpu_batch.jsonl
