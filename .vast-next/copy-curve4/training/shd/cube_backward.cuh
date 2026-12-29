// Included inside full_backward.cu's private namespace. Between the two
// transport-credit passes each ROI is an independent recurrence. Keep both
// time slices of its rounded adjoints on-chip for the entire reverse sweep.
constexpr int cube_steps = 25;
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
constexpr int cube_max_steps = 8 * cube_steps;
#else
constexpr int cube_max_steps = cube_steps;
#endif
// A path build shares one kernel across all walk lengths. In the original
// single-board build the loop bound stays a compile-time constant.
__device__ __forceinline__ int cube_tick_count(int ticks) {
    return cube_max_steps == cube_steps ? cube_steps : ticks;
}
#if defined(SHD_CUBE_SPECIALIZE)
// All three ROI sizes contain an exact multiple of 320 cells.
constexpr int cube_threads = 320;
#else
constexpr int cube_threads = 384;
#endif
static_assert(tile_cells == 128 && pair_cells == 64 && lanes == 32);
static_assert(tiles_per_warp == 12 && pairs_per_warp == 6);

template<bool Train>
__global__ __launch_bounds__(cube_threads, 2)
void cube_backward(BackwardLayout layout, const half* voltage, const float* regional_error,
                   const float* weights, half* delta, float scale, Thresholds thresholds,
                   float* threshold_partials, Leaks leaks, float* leak_partials,
                   RegionalAdjoints regional, int ticks) {
    __shared__ float tensor_w[tiles_per_warp * weights_per_tile];
    __shared__ float input_w[2 * cuda_cells], return_w[cuda_cells];
    __shared__ float cut[thresholds_per_warp], retention[thresholds_per_warp];
    __shared__ float adj[2][cells_per_warp];
    __shared__ float above[Train ? cells_per_warp : 1];
    __shared__ float current_sums[4], reset_sums[4], next_activity;
    const int roi = blockIdx.x;
    const int tid = threadIdx.x;
    const int steps = cube_tick_count(ticks);
    const Region region = regional.regions[roi];
    auto sweep = [&](auto tiles_tag) {
    Region r = region;
    constexpr int tiles = decltype(tiles_tag)::value;
    if constexpr (tiles > 0) {
        r.tiles = tiles;
        r.pairs = tiles/2;
        r.cells = tiles*tile_cells + tiles/2*pair_cells;
    }
    const int nt = r.tiles * tile_cells;
    const int nc = r.pairs * pair_cells;
#ifdef SHD_CUBE_LOCAL_PARTIALS
    static_assert(tiles > 0 && tiles*160 % cube_threads == 0);
    constexpr int chunks = tiles*160 / cube_threads;
    float theta_sum[chunks] = {}, leak_sum[chunks] = {};
#endif
    const TensorTile tensor = layout.tensors[r.first_tile];
    const CudaPair pair = layout.pairs[r.first_pair];
    const int module_base = r.warp * thresholds_per_warp;
    const int tensor_module = r.first_tile % tiles_per_warp;
    const int cuda_module = tiles_per_warp + 2 * (r.first_pair % pairs_per_warp);
    const half mix = __float2half_rn(regional.dynamics.reset_mix[roi]);
    const half decay = __float2half_rn(regional.dynamics.adapt_decay[roi]);
    const float portal_factor = __half2float(__hsub(__float2half_rn(1.f), decay)) / float(portal_lanes);
    const float inv_scale = 1.f / scale;

    for (int i = tid; i < r.tiles * weights_per_tile; i += cube_threads)
        tensor_w[i] = rounded_weight(weights, tensor.first_weight + i);
    for (int i = tid; i < 2 * nc; i += cube_threads)
        input_w[i] = rounded_weight(weights, pair.first_weight + i);
    for (int i=tid;i<nc;i+=cube_threads) return_w[i] = rounded_weight(weights, pair.first_return + i);
    if (tid < thresholds_per_warp) {
        cut[tid] = threshold_float(thresholds, module_base + tid);
        retention[tid] = leak_float(leaks, module_base + tid);
    }
    if (tid == 0) next_activity = 0.f;
    __syncthreads();

    #pragma unroll 1
    for (int t = steps - 1; t >= 0; --t) {
        const int index = t * regions_count + roi;
        const bool later = t + 1 < steps;
        const size_t offset = size_t(t) * neurons;
        const half* raw = voltage + offset;
        const half* previous = Train && leak_partials && t ? raw - neurons : nullptr;
        const float* initial = t == 0 ? regional.initial.voltage : nullptr;
        const float* next = adj[(t + 1) & 1];
        float* now = adj[t & 1];
        const float base_error = regional_error[index] * scale;
#if defined(SHD_CUBE_SPECIALIZE)
        #pragma unroll
#endif
#ifdef SHD_CUBE_LOCAL_PARTIALS
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int i=tid + chunk*cube_threads;
#else
        for (int i = tid; i < r.cells; i += cube_threads) {
#endif
            const bool is_tensor = i < nt;
            const int neuron = is_tensor ? tensor.first_cell + i : pair.first_cell + i - nt;
            const int mod = is_tensor ? tensor_module + i / tile_cells : cuda_module + (i - nt) / lanes;
            const int slot = is_tensor ? (i / lanes) % 4 : ((i - nt) / lanes) % 2;
            const float theta = cut[mod];
            const float a = retention[mod];
            float error = base_error;
            if (is_tensor && later) {
                // Tile u receives from u+1, so the one outgoing tile is u-1.
                // Index next[] in the native C-fragment order of that tile.
                const int cell = i % tile_cells;
                const int tile = i / tile_cells;
                const int dest = tile == 0 ? r.tiles - 1 : tile - 1;
                const int row = row_of(cell);
                const int k = (row / 8) * 8 + column_of(cell);
                const int col = row % 8;
                const int dst = dest * tile_cells + (col & 1) * lanes + col / 2;
                const int wk = dest * weights_per_tile + k;
                #pragma unroll
                for (int j = 0; j < matrix_rows; ++j) {
                    const int c = dst + (j / 8) * pair_cells + (j % 8) * 4;
                    error = fmaf(next[c], tensor_w[wk + j * matrix_rows], error);
                }
                // make_graph assigns each CUDA pair a contiguous 64-cell
                // fragment. Tap 0 reads this tile and tap 1 its successor.
                #pragma unroll
                for (int tap = 0; tap < 2; ++tap) {
                    const int out = tap ? dest * tile_cells + cell : i;
                    if (out < nc) {
                        const int w = 2 * (out / lanes) * lanes + tap * lanes + out % lanes;
                        error = fmaf(next[nt + out], input_w[w], error);
                    }
                }
            } else if (!is_tensor) {
                const int cuda = i - nt;
                if (later) error = fmaf(next[cuda], return_w[cuda], error);
                if (cuda < portal_lanes) {
                    if (regional.remote) error += scale * regional.remote[index];
                    if (later) error += next_activity * portal_factor;
                }
            }
            const half pre = raw[neuron];
            const float v = __half2float(pre);
#ifdef SHD_CUBE_LOCAL_PARTIALS
            const half d = surrogate_delta<Train, Train, true, true>(v, theta, a, later ? next[i] : 0.f,
                error, previous, neuron, &theta_sum[chunk], &leak_sum[chunk], module_base + mod,
                inv_scale, mix, initial, slot);
#else
            const half d = surrogate_delta<Train, Train, true>(v, theta, a, later ? next[i] : 0.f,
                error, previous, neuron, threshold_partials, leak_partials, module_base + mod,
                inv_scale, mix, initial, slot);
#endif
            delta[offset + neuron] = d;
            now[i] = __half2float(d);
            if constexpr (Train) {
                if (later && regional.gradient)
                    above[i] = v >= theta ? __half2float(__hsub(pre, __float2half_rn(theta))) : -1.f;
            }
        }
        __syncthreads();

        // Preserve backward_region_tick's summation order, including the four
        // warp sums. These values drive the next portal adjoints.
        if (tid < tile_cells) {
            float current = 0.f, reset = 0.f;
            for (int i = tid; i < r.cells; i += tile_cells) {
                current += now[i];
                if constexpr (Train) {
                    if (later && regional.gradient && above[i] >= 0.f) {
                        const int mod = i < nt ? tensor_module + i / tile_cells : cuda_module + (i - nt) / lanes;
                        reset += retention[mod] * next[i] * above[i];
                    }
                }
            }
            current = warp_sum(current);
            reset = warp_sum(reset);
            if (tid % lanes == 0) {
                current_sums[tid / lanes] = current;
                reset_sums[tid / lanes] = reset;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float current = 0.f, reset = 0.f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                current += current_sums[w];
                reset += reset_sums[w];
            }
            next_activity = finish_region_tick(regional, roi, t, inv_scale, current, reset, next_activity);
        }
        __syncthreads();
    }
#ifdef SHD_CUBE_LOCAL_PARTIALS
    if constexpr (Train) {
        #pragma unroll
        for (int k=0;k<chunks;++k) {
            const int i=tid + k*cube_threads;
            const int mod=i<nt ? tensor_module + i/tile_cells : cuda_module + (i-nt)/lanes;
            const int slot=i<nt ? (i/lanes)%4 : ((i-nt)/lanes)%2;
            if (threshold_partials) accumulate_partial(threshold_partials,module_base+mod,theta_sum[k],inv_scale,slot);
            if (leak_partials) accumulate_partial(leak_partials,module_base+mod,leak_sum[k],inv_scale,slot);
        }
    }
#endif
    };
#if defined(SHD_CUBE_SPECIALIZE)
    if (region.tiles==6 && region.pairs==3) sweep(std::integral_constant<int,6>{});
    else if (region.tiles==4 && region.pairs==2) sweep(std::integral_constant<int,4>{});
    else if (region.tiles==12 && region.pairs==6) sweep(std::integral_constant<int,12>{});
    else asm volatile("trap;");
#else
    sweep(std::integral_constant<int,0>{});
#endif
}

// One warp computes dW[16,16] = sum_t delta[t,16,8] * spike[t-1,8,16].
// Two time steps fill each K=16 fragment. Only t=0 is a fresh start,
// including when a walk spans several consecutive boards.
constexpr int cube_grad_warps = 4;
static_assert(cube_steps == 25 && tile_count % cube_grad_warps == 0);

__device__ __forceinline__ unsigned cube_mma_pair(half a, half b) {
    return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b)) << 16);
}

__global__ void cube_gradient_tensor(const TensorTile* tiles, const half* raw, const half* delta,
                                     float* gradient, float inv_scale, Thresholds thresholds, int ticks) {
    const int steps = cube_tick_count(ticks);
    const int lane = threadIdx.x % lanes;
    const TensorTile tile = tiles[blockIdx.x * cube_grad_warps + threadIdx.x / lanes];
    const half2 cutoff = __half2half2(threshold_half(thresholds, threshold_module(tile.source_cell)));
    float sums[2][4] = {};
    #pragma unroll 2
    for (int t = 1; t < steps; t += 2) {
        unsigned a[4], b[2][2];
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            if constexpr (cube_max_steps > cube_steps) {
                // An even tick count leaves one unpaired transition.
                // Zero the unused half before reading either input.
                if (dt == 1 && t + 1 == steps) {
                    a[2 * dt] = a[2 * dt + 1] = 0;
                    b[0][dt] = b[1][dt] = 0;
                    continue;
                }
            }
            const half* d = delta + (t + dt) * neurons + tile.first_cell + lane;
            const half* v = raw + (t + dt - 1) * neurons + tile.source_cell + lane;
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int p = side * pair_cells;
                a[2 * dt + side] = cube_mma_pair(d[p], d[p + lanes]);
                // Spikes start as pairs of adjacent columns at a fixed row.
                // B.col needs adjacent rows at a fixed output column.
                const unsigned fired = __hge2_mask(__halves2half2(v[p], v[p + lanes]), cutoff);
                const unsigned spike = fired & 0x3c003c00u;
                asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;"
                    : "=r"(b[side][dt]) : "r"(spike));
            }
        }
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            auto& c = sums[side];
            asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[side][0]), "r"(b[side][1]));
        }
    }
    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int row = lane / 4 + 8 * (e / 2);
            const int col = 8 * side + 2 * (lane % 4) + (e % 2);
            gradient[tile.first_weight + 16 * row + col] += sums[side][e] * inv_scale;
        }
    }
}

// Defer synchronization until the last sample so timing does not serialize
// the per-parent learning loop. Reference comparisons use a scratch gradient.
struct CubeGradProfile {
    static constexpr int samples = 256;
    cudaEvent_t events[samples][4]{};
    int done = 0;
    bool enabled = false;
    CubeGradProfile() {
        const char* flag = std::getenv("CUBE_TRAIN_PROFILE");
        enabled = flag && std::strcmp(flag, "1") == 0;
    }
    ~CubeGradProfile() {
        if (enabled)
            for (auto& row : events)
                for (auto event : row) if (event) cudaEventDestroy(event);
    }
    cudaError_t mark(int point, cudaStream_t stream) {
        if (done == 0 && point == 0) {
            for (auto& row : events)
                for (auto& event : row) {
                    const auto status = cudaEventCreate(&event);
                    if (status != cudaSuccess) return status;
                }
        }
        auto status = cudaEventRecord(events[done][point], stream);
        if (status != cudaSuccess || point != 3 || ++done != samples) return status;
        status = cudaEventSynchronize(events[samples - 1][3]);
        if (status != cudaSuccess) return status;
        double totals[3]{};
        for (auto& row : events) {
            for (int i = 0; i < 3; ++i) {
                float ms;
                status = cudaEventElapsedTime(&ms, row[i], row[i + 1]);
                if (status != cudaSuccess) return status;
                totals[i] += ms * 1000.;
            }
        }
        const char* labels[3] = {"second_reverse", "gradient_non_tensor", "gradient_tensor"};
        for (int i = 0; i < 3; ++i)
            std::fprintf(stderr, "train_profile,%s,%.4f\n", labels[i], totals[i] / samples);
        return cudaSuccess;
    }
};

// Opt-in only. Compare the same tape and incoming credit, without ever
// accumulating the reference pass into the caller's gradient buffers.
struct CubeDiff {
    unsigned mismatch, nonfinite, max_bits;
};

template<class T>
__global__ void cube_diff(const T* original, const T* fused, int count, CubeDiff* diff) {
    unsigned mismatch = 0, nonfinite = 0, maximum = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const float a = float(original[i]), b = float(fused[i]);
        if (!isfinite(a) || !isfinite(b)) {
            ++nonfinite;
            ++mismatch;
            maximum = 0x7f800000u;
        } else if (a != b) {
            ++mismatch;
            maximum = max(maximum, __float_as_uint(fabsf(a - b)));
        }
    }
    if (mismatch) {
        atomicAdd(&diff->mismatch, mismatch);
        atomicMax(&diff->max_bits, maximum);
        if (nonfinite) atomicAdd(&diff->nonfinite, nonfinite);
    }
}

template<class Run>
cudaError_t compare_cube_pass(const Run& run, unsigned pass, int ticks, half* delta, float* gradient,
                              float* threshold_partials, float* leak_partials, RegionalAdjoints view,
                              cudaStream_t stream) {
    const int nd = ticks * neurons, nr = ticks * regions_count;
    constexpr int ng = regional_dynamics_fields * regions_count;
    constexpr int np = threshold_partials_count;
    constexpr int fields = 7;
    const char* names[fields] = {"delta", "current", "activity", "weights_bias", "dynamics",
                                 "threshold_partials", "leak_partials"};
    const int counts[fields] = {nd, nr, nr, parameters, ng, np, np};
    float* actual[fields] = {nullptr, view.current, view.activity, gradient, view.gradient,
                             threshold_partials, leak_partials};
    size_t bytes = sizeof(half) * nd + fields * sizeof(CubeDiff);
    for (int i = 1; i < fields; ++i) if (actual[i]) bytes += sizeof(float) * counts[i];
    struct Scratch {
        void* ptr = nullptr;
        ~Scratch() { if (ptr) cudaFree(ptr); }
    } storage;
    auto status = cudaMalloc(&storage.ptr, bytes);
    if (status != cudaSuccess) return status;
    half* reference_delta = static_cast<half*>(storage.ptr);
    float* cursor = reinterpret_cast<float*>(reference_delta + nd);
    float* reference[fields]{};
    for (int i = 1; i < fields; ++i) {
        if (!actual[i]) continue;
        reference[i] = cursor;
        cursor += counts[i];
        // Adjoint buffers are fully overwritten. Accumulators can already
        // contain contributions from preceding parents in the batch.
        if (i >= 3) {
            status = cudaMemcpyAsync(reference[i], actual[i], sizeof(float) * counts[i],
                                     cudaMemcpyDeviceToDevice, stream);
            if (status != cudaSuccess) return status;
        }
    }
    RegionalAdjoints ref = view;
    ref.current = reference[1];
    ref.activity = reference[2];
    ref.gradient = reference[4];
    status = run(false, reference_delta, reference[3], reference[5], reference[6], ref);
    if (status != cudaSuccess) return status;
    status = run(true, delta, gradient, threshold_partials, leak_partials, view);
    if (status != cudaSuccess) return status;
    CubeDiff results[fields];
    auto* diff = reinterpret_cast<CubeDiff*>(cursor);
    status = cudaMemsetAsync(diff, 0, sizeof(results), stream);
    if (status != cudaSuccess) return status;
    cube_diff<<<512, 256, 0, stream>>>(reference_delta, delta, nd, diff);
    for (int i = 1; i < fields; ++i) {
        if (actual[i]) cube_diff<<<512, 256, 0, stream>>>(reference[i], actual[i], counts[i], diff + i);
    }
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = cudaMemcpyAsync(results, diff, sizeof(results), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return status;
    for (int i = 0; i < fields; ++i) {
        if (i && !actual[i]) continue;
        float maximum;
        std::memcpy(&maximum, &results[i].max_bits, sizeof(maximum));
        std::fprintf(stderr, "cube_compare_grad pass=%u field=%s n=%d mismatch=%u max_abs=%.9g nonfinite=%u\n",
                     pass, names[i], counts[i], results[i].mismatch, maximum, results[i].nonfinite);
    }
    return cudaSuccess;
}
