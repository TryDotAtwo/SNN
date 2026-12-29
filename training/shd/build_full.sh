#!/usr/bin/env bash
set -euo pipefail

repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source_dir="$repository/training/shd"
native_dir="$repository/.vast-next/inside_fold_schedule"
build=${1:?usage: bash build_full.sh BUILD [prepare|inference]}
mkdir -p "$build"
build=$(cd -- "$build" && pwd)
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

(
    cd "$repository/.vast-next"
    sed -n '/  inside_fold_schedule\/region_.*$/p' inside_combo.SHA256 | sha256sum -c
)

flags=(-O3 -std=c++17 "-arch=${SHD_CUDA_ARCH:-sm_86}" -Xcompiler=-fPIC --maxrregcount=128
       "-DSNN_OUTPUT_CLASSES=${SNN_OUTPUT_CLASSES:-20}"
       "-DSHD_ROUTE_SCALE=${SHD_ROUTE_SCALE:-1}"
       -DHYBRID_REGION_RESIDENT_CTAS=46 -DHYBRID_REGION_COMPUTE_WARPS=12
       -DHYBRID_REGION_CAPACITY_GROUPS=12 -DHYBRID_REGION_MAILBOX_STRIDE_WORDS=1
       -DHYBRID_REGION_SHARED_TENSOR_WORDS=4 -DHYBRID_REGION_SHARED_EDGE_WORDS=12
       -DHYBRID_REGION_SHARED_TENSOR_BIAS=0 -DHYBRID_REGION_RELAY_FORWARD_OUTPUT=1
       -DHYBRID_REGION_RELAY_FINISH_PERIOD=4 -DHYBRID_REGION_FUSE_CUDA_PAIRS=1
       -DHYBRID_REGION_SCHEDULER_LAYOUT=1 -DHYBRID_REGION_LDMATRIX_WEIGHTS=0
       -DHYBRID_REGION_PACK_CURRENT=2 -DHYBRID_REGION_TICK_UNROLL=5
       -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3 -DHYBRID_REGION_CUDA_WEIGHT_VECTOR=1
       -DHYBRID_REGION_RELAY_IDLE_NS=64 -DHYBRID_REGION_RELAY_IDLE_PERIOD=1
       -DHYBRID_REGION_LATTICE_RETURN_PAIRS=0 -DHYBRID_REGION_TILE_ROTATION=0
       -DHYBRID_REGION_CUDA_EPILOGUE=2 -I"$native_dir" -I"$repository" -I"$build")

if [[ ${SHD_INFERENCE_EXTERNAL:-} == pair ]]; then
    if [[ -n ${SHD_INFERENCE_LINK_BASE:-} ]]; then
        printf 'pair layout requires its matching CUDA host object\n' >&2
        exit 2
    fi
    flags+=(-DSHD_AUDITORY_PAIR_STREAM=1)
fi
if [[ ${SHD_CUBE_PATH:-0} == 1 ]]; then
    flags+=(-DSHD_CUBE_PATH=1)
fi
if [[ ${SHD_CUBE_EVENT_CELLS:-0} == 1 && ${SHD_CUBE_COUNTS:-0} == 1 ]]; then
    [[ ${SHD_CUBE_PACKED_CARRY:-0} == 1 && ${SHD_CUBE_FAST_INFER:-0} == 1 ]] || exit 2
    flags+=(-DSHD_CUBE_EVENT_CELLS=1)
fi
if [[ ${SHD_CUBE_HALF_SLAB:-0} == 1 || ${SHD_CUBE_LOCK25:-0} != 0 ]]; then
    [[ ${SHD_CUBE_LOCK25:-0} =~ ^[012]$ ]] || exit 2
    [[ ${SHD_CUBE_COUNTS:-0} == 1 && ${SHD_CUBE_EVENT_CELLS:-0} == 1 && ${SHD_CUBE_SHIFT:-0} == 0 ]] || exit 2
    if [[ ${SHD_CUBE_HALF_SLAB:-0} == 1 ]]; then flags+=(-DSHD_CUBE_HALF_SLAB=1); fi
fi
if [[ ${SHD_CUBE_PACKED_CARRY:-0} == 1 ]]; then
    [[ ${SHD_CUBE_PATH:-0} == 1 && ${SHD_CUBE_COUNTS:-0} == 1 && ${SHD_CUBE_FAST_INFER:-0} == 1 ]] || exit 2
    flags+=(-DSHD_CUBE_PACKED_CARRY=1)
fi
if [[ ${SHD_CUBE_SHIFT:-0} == 1 && ( ${SHD_CUBE_TRAIN:-0} == 1 || ${SHD_CUBE_COUNTS:-0} == 1 ) ]]; then
    flags+=(-DSHD_CUBE_SHIFT=1)
    if [[ ${SHD_CUBE_COUNTS:-0} == 1 && ${SHD_CUBE_SWAP_LATE:-0} == 1 ]]; then
        flags+=(-DSHD_CUBE_SWAP_LATE=1)
    fi
fi
if [[ ${SHD_CUBE_COUNTS:-0} == 1 ]]; then
    flags+=(-DSHD_CUBE_COUNTS=1)
    if [[ ${SHD_CUBE_FAST_INFER:-0} == 1 ]]; then
        flags+=(-DSHD_CUBE_FAST_INFER=1 "-DSHD_CUBE_PREFIX=${CUBE_PREFIX:-25}")
    fi
fi
if [[ ${SHD_CUBE_TRAIN:-0} == 1 ]]; then
    [[ ${SHD_CUBE_COUNTS:-0} != 1 ]] || exit 2
    if [[ ${SHD_CUBE_EVENT_TRAIN:-0} == 1 ]]; then flags+=(-DSHD_CUBE_EVENT_TRAIN=1); fi
    flags+=(-DSHD_CUBE_TRAIN=1 -DSHD_CUBE_FAST_BACKWARD=1)
    if [[ ${SHD_CUBE_SPECIALIZE:-0} == 1 ]]; then flags+=(-DSHD_CUBE_SPECIALIZE=1); fi
    if [[ ${SHD_CUBE_LOCAL_PARTIALS:-0} == 1 ]]; then flags+=(-DSHD_CUBE_SPECIALIZE=1 -DSHD_CUBE_LOCAL_PARTIALS=1); fi
fi
inference_flags=("${flags[@]}")
if [[ ${SHD_WIDTH_BENCH:-} == 1 ]]; then
    case ${SHD_STREAM_WARPS:-12} in
        10|11) flags+=(-UHYBRID_REGION_COMPUTE_WARPS "-DHYBRID_REGION_COMPUTE_WARPS=$SHD_STREAM_WARPS"
                       -UHYBRID_REGION_SCHEDULER_LAYOUT -DHYBRID_REGION_SCHEDULER_LAYOUT=0) ;;
        12) ;;
        *) exit 2 ;;
    esac
    inference_flags=("${flags[@]}")
    case ${SHD_STREAM_PLACEMENT:-base} in
        base) ;;
        cuda) inference_flags+=(-UHYBRID_REGION_SHARED_EDGE_WORDS -DHYBRID_REGION_SHARED_EDGE_WORDS=0) ;;
        tensor) inference_flags+=(-UHYBRID_REGION_SHARED_TENSOR_WORDS -DHYBRID_REGION_SHARED_TENSOR_WORDS=2) ;;
        *) exit 2 ;;
    esac
fi
if [[ -n ${SHD_SPIKE_IO:-} ]]; then
    case ${SHD_IO_REGISTERS:-128} in
        128|136|144|152) inference_flags=("${inference_flags[@]/--maxrregcount=128/--maxrregcount=${SHD_IO_REGISTERS:-128}}") ;;
        168) [[ ${SHD_WIDTH_BENCH:-} == 1 && ${SHD_STREAM_WARPS:-12} -lt 12 ]] || exit 2
             inference_flags=("${inference_flags[@]/--maxrregcount=128/--maxrregcount=168}") ;;
        *) echo 'invalid register limit' >&2; exit 2 ;;
    esac
fi
inference_mode=()
schedule=${SHD_INFERENCE_SCHEDULE:-production}
case $schedule in
    production) ;;
    packed|compact|compact-overlap)
        inference_flags+=(-UHYBRID_REGION_TICK_UNROLL -DHYBRID_REGION_TICK_UNROLL=1
                          -UHYBRID_REGION_MMA_BEFORE_RECEIVE -DHYBRID_REGION_MMA_BEFORE_RECEIVE=0
                          -UHYBRID_REGION_CUDA_EPILOGUE -DHYBRID_REGION_CUDA_EPILOGUE=0)
        if [[ $schedule != packed ]]; then
            inference_flags+=(-UHYBRID_REGION_LATTICE_RETURN_PAIRS -DHYBRID_REGION_LATTICE_RETURN_PAIRS=4)
        fi
        if [[ $schedule == compact-overlap ]]; then
            inference_flags+=(-UHYBRID_REGION_MMA_BEFORE_RECEIVE -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3)
        fi
        inference_mode=(packed-mod)
        ;;
    folded)
        # Match inside_cross_sched_p4r023's recurrent schedule and bounded
        # four-return fold, retaining the SHD spike counts.
        inference_flags+=(-UHYBRID_REGION_LATTICE_RETURN_PAIRS -DHYBRID_REGION_LATTICE_RETURN_PAIRS=4)
        inference_mode=(packed-mod)
        ;;
    *) printf 'unrecognized SHD_INFERENCE_SCHEDULE\n' >&2; exit 2 ;;
esac
if [[ ${SHD_ARCH_STREAM:-} == 1 && ${SHD_STREAM_EARLY:-0} == 3 ]]; then
    inference_flags+=(-UHYBRID_REGION_MMA_BEFORE_RECEIVE -DHYBRID_REGION_MMA_BEFORE_RECEIVE=3)
fi
if [[ -n ${SHD_INFERENCE_COUNT:-} ]]; then
    inference_mode=("$SHD_INFERENCE_COUNT")
fi
for field in JOINT_PARAMETERS HARD_RESET_ABLATION PARAMETER_ABLATION ADAPTATION_ABLATION; do
    name="SHD_INFERENCE_$field"
    if [[ -n ${!name:-} ]]; then
        inference_flags+=("-D$name=${!name}")
    fi
done
case ${SHD_INFERENCE_PTXAS_OPT:-3} in
    3) ;;
    1|2) inference_flags+=("-Xptxas=-O$SHD_INFERENCE_PTXAS_OPT") ;;
    *) printf 'invalid ptxas optimization level\n' >&2; exit 2 ;;
esac
case ${SHD_INFERENCE_REG_USAGE:-5} in
    5) ;;
    0|1|2|3|4) inference_flags+=("-Xptxas=-regUsageLevel=$SHD_INFERENCE_REG_USAGE") ;;
    *) printf 'invalid inference register usage level\n' >&2; exit 2 ;;
esac
if [[ ${SHD_INFERENCE_LDMATRIX:-0} == 1 ]]; then
    inference_flags+=(-UHYBRID_REGION_LDMATRIX_WEIGHTS -DHYBRID_REGION_LDMATRIX_WEIGHTS=1)
fi
if [[ ${SHD_INFERENCE_CUDA_WEIGHT_VECTOR:-1} == 2 ]]; then
    inference_flags+=(-UHYBRID_REGION_CUDA_WEIGHT_VECTOR -DHYBRID_REGION_CUDA_WEIGHT_VECTOR=2)
fi

prepare_inference() {
    rustc --edition 2021 "$source_dir/instrument_inference.rs" -o "$build/instrument_inference"
    "$build/instrument_inference" "$native_dir/region_snn_device.cuh" "$build/region_inference_device.cuh" "${inference_mode[@]}"
    if [[ -n ${SHD_INFERENCE_EXTERNAL:-} ]]; then
        rustc --edition 2021 "$repository/.vast-next/shd-hotpath-external.rs" -o "$build/instrument_external"
        "$build/instrument_external" "$build/region_inference_device.cuh" "$build/region_inference_device.new.cuh" "$SHD_INFERENCE_EXTERNAL"
        mv "$build/region_inference_device.new.cuh" "$build/region_inference_device.cuh"
    fi
    if [[ -n ${SHD_INFERENCE_STATE:-} ]]; then
        state_mode=()
        case $SHD_INFERENCE_STATE in
            packed-prefetch)
                [[ ${SHD_INFERENCE_EXTERNAL:-} == prefetch ]]
                ;;
            reload-dynamics|outline|activity|bias-cache) state_mode=("$SHD_INFERENCE_STATE") ;;
            *) printf 'invalid regional state mode\n' >&2; exit 2 ;;
        esac
        rustc --edition 2021 "$repository/.vast-next/shd-hotpath-packstate.rs" -o "$build/instrument_packstate"
        "$build/instrument_packstate" "$build/region_inference_device.cuh" "$build/region_inference_device.new.cuh" "${state_mode[@]}"
        mv "$build/region_inference_device.new.cuh" "$build/region_inference_device.cuh"
    fi
}

compile_inference() {
    nvcc "${inference_flags[@]}" -Xptxas=-v -c "$source_dir/full_inference.cu" -o "$build/full_inference.o"
}

if [[ ${2:-} == inference ]]; then
    prepare_inference
    compile_inference
    exit
fi

support=(shd_full_cuda full_backward full_transport)
cube_forward() {
    local overrides=()
    if [[ ${SHD_CUBE_LOCK25:-0} != 0 ]]; then overrides+=("-DSHD_CUBE_LOCK25=$SHD_CUBE_LOCK25"); fi
    if [[ ${SHD_CUBE_COUNTS:-0} == 1 && ( ${SHD_CUBE_FAST_INFER:-0} == 1 || ${SHD_CUBE_PATH:-0} == 1 ) ]]; then
        overrides+=(-UHYBRID_REGION_TICK_UNROLL "-DHYBRID_REGION_TICK_UNROLL=${CUBE_UNROLL:-1}"
                    -UHYBRID_REGION_MMA_BEFORE_RECEIVE "-DHYBRID_REGION_MMA_BEFORE_RECEIVE=${CUBE_EARLY:-0}")
    fi
    nvcc "${flags[@]}" "${overrides[@]}" -Xptxas=-v -c "$source_dir/full_forward.cu" -o "$build/full_forward.o"
}
if [[ ${2:-} == mast-forward ]]; then
    rustc --edition 2021 "$source_dir/instrument_native.rs" -o "$build/instrument_native"
    "$build/instrument_native" "$native_dir/region_snn_device.cuh" "$build/region_training_device.cuh"
    cube_forward
    exit
fi
if [[ ${2:-} == cube-forward ]]; then
    [[ ${SHD_CUBE_COUNTS:-0} == 1 && ${SHD_CUBE_FAST_INFER:-0} == 1 ]] || exit 2
    cube_forward
    exit
fi
if [[ ${2:-} == support-model ]]; then
    nvcc "${flags[@]}" -c "$source_dir/shd_full_cuda.cu" -o "$build/shd_full_cuda.o"
    exit
fi
if [[ ${2:-} == support ]]; then
    for object in "${support[@]}"; do
        nvcc "${flags[@]}" -c "$source_dir/$object.cu" -o "$build/$object.o"
    done
    exit
fi

if [[ ${2:-} == prepare || ${2:-} == beam-prepare ]]; then
    rustc --edition 2021 "$source_dir/instrument_native.rs" -o "$build/instrument_native"
    "$build/instrument_native" "$native_dir/region_snn_device.cuh" "$build/region_training_device.cuh"
    prepare_inference
    jobs=()
    if [[ $2 == prepare ]]; then
        (cd "$build" && h5c++ -std=c++17 -O3 "$source_dir/prepare_shd.cpp" -o prepare_shd) &
        jobs+=("$!")
    fi
    cube_forward &
    jobs+=("$!")
    compile_inference &
    jobs+=("$!")
    nvcc "${flags[@]}" -c "$native_dir/region_snn.cu" -o "$build/native_plan.o" &
    jobs+=("$!")
    nvcc "${flags[@]}" -c "$native_dir/region_relay.cu" -o "$build/native_relay.o" &
    jobs+=("$!")
    code=0
    for job in "${jobs[@]}"; do
        wait "$job" || code=1
    done
    exit "$code"
fi

if [[ ${2:-} == chaos || ${2:-} == chaos-objects ]]; then
    nvcc "${flags[@]}" -DSHD_STREAM_FINE -DSHD_CHAOS -c "$source_dir/chaos.cu" -o "$build/chaos.o"
    for unit in full_backward full_transport; do
        if [[ ! -s "$build/$unit.o" || "$source_dir/$unit.cu" -nt "$build/$unit.o" ||
              ( $unit == full_backward && ${SHD_REBUILD_BACKWARD:-0} == 1 ) ]];then
            nvcc "${flags[@]}" -c "$source_dir/$unit.cu" -o "$build/$unit.o"
        fi
    done
    if [[ $2 == chaos-objects ]]; then exit 0; fi
    nvcc -arch=sm_86 "$build"/{chaos,full_backward,full_transport,full_forward,full_inference,native_plan,native_relay}.o -lcublas -o "$build/chaos"
    exit
fi
support_inputs=()
for object in "${support[@]}"; do
    if [[ -n ${SHD_INFERENCE_LINK_BASE:-} ]]; then
        support_inputs+=("$SHD_INFERENCE_LINK_BASE/$object.o")
    else
        support_inputs+=("$source_dir/$object.cu")
    fi
done
beam_sources=()
beam_libraries=()
if [[ ${2:-} == beam-link ]]; then
    beam_sources+=("$source_dir/beam_readout_fit.cu" "$source_dir/beam_topk_fit.cu")
    beam_libraries+=(-lcusolver)
fi
nvcc "${flags[@]}" -shared "${support_inputs[@]}" \
    "$build/full_forward.o" "$build/full_inference.o" "$build/native_plan.o" "$build/native_relay.o" \
    "${beam_sources[@]}" -lcublas "${beam_libraries[@]}" -o "$build/libshd_cuda.so"
if [[ ${2:-} == beam-link ]]; then
    rustc --edition 2021 -O "$repository/training/beam/beam_train.rs" \
        -L "native=$build" -l dylib=shd_cuda '-C' 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/beam_train"
    exit
fi
rustc --edition 2021 -O -D warnings --cfg shd_native_inference "$source_dir/shd_train.rs" \
    -L "native=$build" -l dylib=shd_cuda '-C' 'link-arg=-Wl,-rpath,$ORIGIN' -o "$build/shd_train_full"
