#!/usr/bin/env bash
set -euo pipefail

cd /root/shd-hotpath
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
mkdir -p data source variants results
source_dir=$PWD/source
base=$PWD/variants/compact
builder=$source_dir/training/shd/build_full.sh
export SHD_INFERENCE_SCHEDULE=${SHD_INFERENCE_SCHEDULE:-compact}

bench() {
    local variant=$1 name=$2 samples=${3:-2264}
    local binary="$PWD/variants/$variant"
    LD_LIBRARY_PATH="$binary:${LD_LIBRARY_PATH:-}" "$binary/shd_train_full" \
        --model full-adaptive-stream-lattice --seed 1 --test data/test.bin \
        --benchmark-checkpoint inputs/weights.f32le --benchmark-warmup 32 \
        --benchmark-samples "$samples" --out "results/$name" >"results/$name.log" 2>&1
}

case ${1:?expected setup, base, reuse, compile, bench, profile or package} in
    setup)
        if ! command -v h5c++ >/dev/null; then
            (apt-get -o DPkg::Lock::Timeout=60 update
             DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=60 install --no-install-recommends -y libhdf5-dev) \
                >results/apt.log 2>&1 &
            apt_pid=$!
        fi
        if ! command -v rustc >/dev/null; then
            curl --proto '=https' --tlsv1.2 -fsS https://sh.rustup.rs |
                timeout 240 sh -s -- -y --profile minimal --default-toolchain 1.91.1
        fi
        rustc --version >results/rust-version.txt
        if [[ -n ${apt_pid:-} ]]; then wait "$apt_pid"; fi
        touch setup.ready
        ;;
    base)
        sha256sum -c inputs/identity.sha256 >results/inputs.log
        tar -xzf inputs/source.tar.gz -C "$source_dir"
        cp inputs/build_full.sh "$builder"
        gzip -dc inputs/shd_test.h5.gz >data/test.h5
        for delay in {1..90}; do
            if [[ -f setup.ready ]]; then break; fi
            sleep 3
        done
        [[ -f setup.ready ]]
        bash "$builder" "$base" prepare >results/build-compact.log 2>&1
        bash "$builder" "$base" >results/link-compact.log 2>&1
        "$base/prepare_shd" test data/test.h5 data/test.bin 140 >results/data.log
        printf '%s\n' '1fdf7a2777ceb82b0b6e00b36cd757fd3a3681dae94eaf1d7eeebe38070f5739  data/test.bin' |
            sha256sum -c - >>results/inputs.log
        nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
        nvcc --version >results/nvcc-version.txt
        bench compact compact
        touch base.ready
        ;;
    reuse)
        previous=/root/snn-shd-lattice
        [[ -f $previous/all-schedules.ready ]]
        tar -xzf "$previous/inputs/source.tar.gz" -C "$source_dir"
        ln -s "$previous/build-compact" "$base"
        ln -s "$previous/results/lattice/weights.f32le" inputs/weights.f32le
        ln -s /root/snn-shd-adaptive/data/test.bin data/test.bin
        {
            cat "$previous/inputs/source.SHA256" "$previous/results/checkpoint.SHA256"
            printf '%s\n' 'Reused official test.bin from the same previously verified container.'
        } >results/inputs.log
        nvidia-smi --query-gpu=uuid,name,memory.total,power.limit,driver_version --format=csv >results/device.csv
        nvcc --version >results/nvcc-version.txt
        bench compact compact
        touch base.ready
        ;;
    compile)
        name=${2:?variant name}
        dir=$PWD/variants/$name
        mkdir -p "$dir"
        bash "$builder" "$dir" inference >"results/build-$name.log" 2>&1
        for object in full_forward native_plan native_relay; do
            ln -sf "$base/$object.o" "$dir/$object.o"
        done
        bash "$builder" "$dir" >"results/link-$name.log" 2>&1
        ;;
    bench)
        bench "${2:?variant name}" "${3:-$2}" "${4:-2264}"
        ;;
    profile)
        name=${2:-compact}
        file=$PWD/variants/$name/shd_train_full
        export LD_LIBRARY_PATH="${file%/*}:${LD_LIBRARY_PATH:-}"
        if ! command -v ncu >/dev/null; then printf 'ncu is unavailable\n' >"results/ncu-$name.log"; exit 127; fi
        timeout 240 ncu --target-processes all --section LaunchStats --section WarpStateStats \
            --section SpeedOfLight --kernel-name 'regex:^kernel$' --launch-skip 1 \
            --launch-count 1 --force-overwrite -o "results/ncu-$name" "$file" \
            --model full-adaptive-stream-lattice --seed 1 --test data/test.bin \
            --benchmark-checkpoint inputs/weights.f32le --benchmark-warmup 32 --benchmark-samples 128 \
            --out "results/profile-$name" >"results/ncu-$name.log" 2>&1
        ;;
    package)
        tar -czf shd-hotpath-results.tar.gz results
        sha256sum shd-hotpath-results.tar.gz >shd-hotpath-results.SHA256
        ;;
    *) exit 2 ;;
esac
