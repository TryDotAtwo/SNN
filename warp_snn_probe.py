"""Compare register-only 32-neuron LIF modules and their exact BFS distances.

The sparse bridges keep four 8-neuron modules connected inside one warp.
Comparing them with full bridges tests whether pruning buys speed or only
changes reachability. The linked benchmark adds a hypercube of 4096 warps.
"""

from pathlib import Path
import statistics
import ctypes
import os
import shutil
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

VARIANTS = {
    "q5": [(mask, None) for mask in (1, 2, 4, 8, 16)],
    "sparse_bridges": [(1, None), (2, None), (4, None), (8, 0), (16, 1)],
    "q5_plus3": [(mask, None) for mask in (1, 2, 4, 8, 16, 3, 12, 24)],
}


def kernel_source(name, edges):
    weights = []
    accumulation = []
    for index, (mask, port) in enumerate(edges):
        weight = f"weights[{index} * 32 + lane]"
        if port is not None:
            weight = f"((lane & 3) == {port} ? {weight} : 0.0f)"
        weights.append(f"const float w{index} = {weight};")
        accumulation.append(
            f"current = fmaf(w{index}, __shfl_xor_sync(0xffffffffu, spike, {mask}), current);"
        )
    return f"""
extern "C" __global__ void {name}(
    const float* input, const float* weights, float* output, int steps
) {{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    {' '.join(weights)}
    const float drive = input[index];
    float voltage = drive;
    float spike = drive >= 0.55f;
    for (int step = 0; step < steps; ++step) {{
        float current = drive;
        {' '.join(accumulation)}
        voltage = fmaf(0.75f, voltage, current);
        spike = voltage >= 1.0f;
        voltage -= spike;
    }}
    output[index] = voltage;
}}

extern "C" __global__ void linked_{name}(
    const float* input, const float* weights, const float* previous_voltage,
    const unsigned* previous_spikes, float* next_voltage, unsigned* next_spikes
) {{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = index >> 5;
    {' '.join(weights)}
    const float spike = (previous_spikes[warp] >> lane) & 1u;
    float current = input[index];
    {' '.join(accumulation)}
    if (lane < 12) {{
        const unsigned remote = previous_spikes[warp ^ (1 << lane)];
        current = fmaf(0.1f, float((remote >> lane) & 1u), current);
    }}
    const float voltage = fmaf(0.75f, previous_voltage[index], current);
    const bool fired = voltage >= 1.0f;
    const unsigned packed = __ballot_sync(0xffffffffu, fired);
    next_voltage[index] = voltage - fired;
    if (lane == 0) next_spikes[warp] = packed;
}}
"""


def distances(edges):
    result = []
    for start in range(32):
        visited = {start}
        frontier = visited.copy()
        depth = 0
        while frontier:
            frontier = {
                lane ^ mask for lane in frontier for mask, port in edges
                if (port is None or lane & 3 == port) and lane ^ mask not in visited
            }
            depth += 1
            result.extend([depth] * len(frontier))
            visited.update(frontier)
        assert len(visited) == 32
    return max(result), statistics.mean(result)


def reference(drive, weights, edges, steps, linked=False):
    lanes = np.arange(32)
    voltage = drive.copy()
    spike = (drive >= np.float32(0.55)).astype(np.float32)
    for _ in range(steps):
        current = drive.copy()
        for index, (mask, port) in enumerate(edges):
            weight = weights[index]
            if port is not None:
                weight = np.where(lanes & 3 == port, weight, np.float32(0))
            current = (weight.astype(np.float64) * spike[:, lanes ^ mask] +
                       current).astype(np.float32)
        if linked:
            warps = np.arange(len(drive))[:, None]
            ports = lanes[:12]
            remote = spike[warps ^ (1 << ports), ports]
            current[:, :12] = (np.float64(np.float32(0.1)) * remote.astype(np.float64)
                               + current[:, :12]).astype(np.float32)
        voltage = (0.75 * voltage.astype(np.float64) + current).astype(np.float32)
        spike = (voltage >= 1).astype(np.float32)
        voltage -= spike
    return voltage


def linked_diameter(edges, warps):
    """Module XOR translations reduce all source vertices to module zero."""
    diameter = 0
    for lane in range(32):
        seen = np.zeros(warps * 32, dtype=bool)
        frontier = np.array([lane], dtype=np.int32)
        seen[frontier] = True
        depth = 0
        while True:
            local = [frontier ^ mask if port is None
                     else frontier[frontier & 3 == port] ^ mask
                     for mask, port in edges]
            ports = frontier[frontier & 31 < 12]
            remote = ports ^ (1 << ((ports & 31) + 5))
            candidates = np.concatenate((*local, remote))
            frontier = np.unique(candidates[~seen[candidates]])
            if not frontier.size:
                break
            seen[frontier] = True
            depth += 1
        assert seen.all()
        diameter = max(diameter, depth)
    return diameter


def compile_cuda(source, binary):
    cuda_bin = Path(shutil.which("nvcc")).parent
    with os.add_dll_directory(str(cuda_bin)):
        nvrtc = ctypes.CDLL(str(cuda_bin / "nvrtc64_120_0.dll"))
        program = ctypes.c_void_p()

        def check(status):
            if status != 0:
                raise RuntimeError(f"NVRTC error {status}")

        check(nvrtc.nvrtcCreateProgram(
            ctypes.byref(program), source.encode(), b"warp_snn.cu", 0, None, None
        ))
        try:
            options = (ctypes.c_char_p * 1)(b"--gpu-architecture=sm_86")
            status = nvrtc.nvrtcCompileProgram(program, len(options), options)
            size = ctypes.c_size_t()
            if status != 0:
                check(nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size)))
                log = ctypes.create_string_buffer(size.value)
                check(nvrtc.nvrtcGetProgramLog(program, log))
                raise RuntimeError(log.value.decode())
            check(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
            data = ctypes.create_string_buffer(size.value)
            check(nvrtc.nvrtcGetCUBIN(program, data))
            binary.write_bytes(data.raw)
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


def benchmark_linked(module, name, edges, drive, gpu_drive, weights, gpu_weights, steps):
    warps = len(drive)
    initial = ((drive >= np.float32(0.55)).astype(np.uint32)
               << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
    initial_spikes = cp.asarray(initial)
    voltages = (cp.empty_like(gpu_drive), cp.empty_like(gpu_drive))
    spikes = (cp.empty_like(initial_spikes), cp.empty_like(initial_spikes))
    kernel = module.get_function(f"linked_{name}")
    stream = cp.cuda.Stream()
    cp.cuda.get_current_stream().synchronize()
    with stream:
        stream.begin_capture()
        voltage, packed = gpu_drive, initial_spikes
        for step in range(steps):
            slot = step & 1
            kernel((warps // 4,), (128,), (gpu_drive, gpu_weights, voltage, packed,
                                          voltages[slot], spikes[slot]))
            voltage, packed = voltages[slot], spikes[slot]
        graph = stream.end_capture()
        graph.launch(stream)
        stream.synchronize()
        np.testing.assert_allclose(
            voltage.get(), reference(drive, weights, edges, steps, linked=True),
            atol=2e-5, rtol=0,
        )
        timings = []
        start, end = cp.cuda.Event(), cp.cuda.Event()
        for _ in range(15):
            start.record(stream)
            graph.launch(stream)
            end.record(stream)
            end.synchronize()
            timings.append(cp.cuda.get_elapsed_time(start, end))
    print(f"linked_{name}: {statistics.median(timings):.3f} ms, "
          f"diameter={linked_diameter(edges, warps)}")


def main():
    rng = np.random.default_rng(41)
    steps = 64
    warps = 4096
    drive = rng.uniform(0.05, 0.85, (warps, 32)).astype(np.float32)
    gpu_drive, output = cp.asarray(drive), cp.empty_like(drive)
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        binary = folder / "warp_snn.cubin"
        compile_cuda("".join(kernel_source(*item) for item in VARIANTS.items()), binary)
        module = cp.cuda.function.Module()
        module.load(binary.read_bytes())
        for name, edges in VARIANTS.items():
            weights = rng.uniform(-0.12, 0.12, (len(edges), 32)).astype(np.float32)
            gpu_weights = cp.asarray(weights)
            kernel = module.get_function(name)
            args = (gpu_drive, gpu_weights, output, np.int32(steps))
            for _ in range(5):
                kernel((warps // 4,), (128,), args)
            np.testing.assert_allclose(
                output.get(), reference(drive, weights, edges, steps), atol=2e-5, rtol=0
            )
            timings = []
            start, end = cp.cuda.Event(), cp.cuda.Event()
            for _ in range(15):
                start.record()
                kernel((warps // 4,), (128,), args)
                end.record()
                end.synchronize()
                timings.append(cp.cuda.get_elapsed_time(start, end))
            median_ms = statistics.median(timings)
            diameter, mean = distances(edges)
            directed_edges = sum(32 if port is None else 8 for _, port in edges)
            updates = warps * 32 * steps / (median_ms * 1e6)
            print(f"{name}: arcs={directed_edges}, diameter={diameter}, mean={mean:.3f}, "
                  f"median={median_ms:.3f} ms, {updates:.2f} Gupdates/s")
            benchmark_linked(module, name, edges, drive, gpu_drive,
                             weights, gpu_weights, steps)


if __name__ == "__main__":
    main()
