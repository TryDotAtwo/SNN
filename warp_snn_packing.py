"""Compare CUDA placement of recurrent networks with sparse intermodule bridges.

Holding the graph fixed for the global-memory comparison isolates placement.
Varying the number of modules in a warp tests the register footprint against
the size of the connected network. BFS checks the resulting reachability.
"""

import argparse
from collections import deque
import csv
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory

import cupy as cp
import numpy as np

from warp_snn_probe import VARIANTS, compile_cuda


def permutation_edges(start, moves):
    states = [start]
    address = {start: 0}
    for state in states:
        for move in moves:
            neighbor = tuple(state[i] for i in move)
            if neighbor not in address:
                address[neighbor] = len(states)
                states.append(neighbor)
    assert len(states) <= 32
    columns = []
    for move in moves:
        neighbors = [address[tuple(state[i] for i in move)] for state in states]
        assert len(set(neighbors)) == len(states)
        columns.append((tuple(neighbors + list(range(len(states), 32))), None))
    return columns, len(states)


def topspin(n, flip, start):
    order = tuple(range(n))
    return permutation_edges(start, (
        order[1:] + order[:1], order[-1:] + order[:-1],
        order[:flip][::-1] + order[flip:],
    ))


def rapaport(n, repeated):
    moves = []
    for positions in ((0,), range(0, n - 1, 2), range(1, n - 1, 2)):
        move = list(range(n))
        for left in positions:
            move[left], move[left + 1] = move[left + 1], move[left]
        moves.append(move)
    start = tuple(range(n - repeated)) + (n - repeated,) * repeated
    return permutation_edges(start, moves)


def lane_edges(*offsets, width=32):
    return [(tuple((lane // width) * width + (lane + offset) % width
                   for lane in range(32)), None) for offset in offsets]


EXTRA_GRAPHS = {
    "mobius_ladder": (lane_edges(-1, 1, 16), 32),
    "circulant4": (lane_edges(-5, -1, 1, 5), 32),
    "circulant6": (lane_edges(-8, -3, -1, 1, 3, 8), 32),
    "torus4x8": (lane_edges(-1, 1, width=8) + lane_edges(-8, 8), 32),
    "topspin_6_4": topspin(6, 4, (0, 0, 0, 0, 1, 2)),
    "topspin_8_3": topspin(8, 3, (0, 0, 0, 0, 0, 0, 1, 2)),
    "rapaport_6_4": rapaport(6, 4),
}


def local_edges(local):
    return EXTRA_GRAPHS[local][0] if local in EXTRA_GRAPHS else VARIANTS[local]


def active_lanes(local):
    return EXTRA_GRAPHS[local][1] if local in EXTRA_GRAPHS else 32


def neighbor_lane(lanes, move):
    if isinstance(move, tuple):
        return np.asarray(move)[lanes]
    return lanes ^ move


def gpu_source(name, modules, local, ports, packed):
    edges = local_edges(local)
    axes = modules.bit_length() - 1
    slots = modules if packed else 1
    declarations = []
    tables = []
    for direction, (move, _) in enumerate(edges):
        if isinstance(move, tuple):
            entries = ", ".join(map(str, move))
            tables.append(f"__device__ __constant__ int neighbors{direction}[32] = {{ {entries} }};")
            declarations.append(f"const int source{direction} = neighbors{direction}[lane];")
    updates = []
    commits = []
    outputs = []
    for slot in range(slots):
        ix = f"i{slot}"
        declarations.append(f"const int {ix} = unit * {slots} * 32 + {slot} * 32 + lane;")
        declarations.append(f"const float d{slot} = input[{ix}];")
        previous = f"d{slot}" if packed else f"previous[{ix}]"
        spike = f"d{slot} >= 0.55f" if packed else "(previous_bits[unit] >> lane) & 1u"
        declarations.append(f"float v{slot} = {previous}; float s{slot} = {spike};")
        updates.append(f"float c{slot} = d{slot};")
        for direction, (mask, port) in enumerate(edges):
            value = f"weights[{direction} * count + {ix}]"
            if port is not None:
                value = f"((lane & 3) == {port} ? {value} : 0.0f)"
            declarations.append(f"const float w{slot}_{direction} = {value};")
            shuffle = (f"__shfl_sync(0xffffffffu, s{slot}, source{direction})"
                       if isinstance(mask, tuple)
                       else f"__shfl_xor_sync(0xffffffffu, s{slot}, {mask})")
            updates.append(f"c{slot} = fmaf(w{slot}_{direction}, {shuffle}, c{slot});")
        if axes:
            declarations.append(
                f"const float b{slot} = weights[{len(edges)} * count + {ix}];"
            )
            cases = []
            for axis in range(axes):
                partner = 1 << axis
                remote = (f"s{slot ^ partner}" if packed
                          else f"float((previous_bits[unit ^ {partner}] >> lane) & 1u)")
                cases.append(f"case {axis}: c{slot} = fmaf(b{slot}, {remote}, c{slot}); break;")
            updates.append(f"switch (lane & {31 // ports}) {{ {' '.join(cases)} }}")
        updates.append(f"const float u{slot} = fmaf(0.75f, v{slot}, c{slot});")
        commits.append(f"s{slot} = u{slot} >= 1.0f; v{slot} = u{slot} - s{slot};")
        outputs.append(f"output[{ix}] = v{slot};")
    if packed:
        parameters = "float* output, int count, int steps"
        body = f"for (int step = 0; step < steps; ++step) {{ {' '.join(updates + commits)} }}"
    else:
        parameters = ("const float* previous, const unsigned* previous_bits, "
                      "float* output, unsigned* next_bits, int count")
        body = " ".join(updates + commits)
        outputs.extend(["const unsigned bits = __ballot_sync(0xffffffffu, s0 != 0);",
                        "if (lane == 0) next_bits[unit] = bits;"])
    return f"""
{' '.join(tables)}
extern "C" __global__ void {name}(const float* input, const float* weights, {parameters}) {{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int unit = tid >> 5;
    const int lane = tid & 31;
    {' '.join(declarations)}
    {body}
    {' '.join(outputs)}
}}
"""


def bfs(modules, local, ports):
    axes = modules.bit_length() - 1
    edges = local_edges(local)
    adjacency = []
    active = active_lanes(local)
    for module in range(modules):
        for lane in range(32):
            neighbors = [(module << 5) | int(neighbor_lane(lane, mask))
                         for mask, port in edges if port is None or lane & 3 == port]
            axis = lane & (31 // ports)
            if axis < axes:
                neighbors.append(((module ^ (1 << axis)) << 5) | lane)
            adjacency.append(neighbors)
    diameter = 0
    cross = []
    # XOR translations of module IDs preserve the graph.
    for root in range(active):
        distance = [-1] * (modules * 32)
        distance[root] = 0
        queue = deque([root])
        while queue:
            node = queue.popleft()
            for neighbor in adjacency[node]:
                if distance[neighbor] == -1:
                    distance[neighbor] = distance[node] + 1
                    queue.append(neighbor)
        assert sum(value >= 0 for value in distance) == modules * active
        diameter = max(diameter, max(distance))
        cross.extend(value for value in distance[32:] if value >= 0)
    return diameter, float(np.percentile(cross, 95)) if cross else 0.0


def fma(a, b, c):
    return (np.asarray(a, dtype=np.float64) * b + c).astype(np.float32)


def reference(drive, weights, modules, local, ports, steps):
    edges = local_edges(local)
    axes = modules.bit_length() - 1
    lanes = np.arange(32)
    group_ids = np.arange(len(drive))
    voltage = drive.copy()
    spike = (drive >= np.float32(0.55)).astype(np.float32)
    for _ in range(steps):
        current = drive.copy()
        for direction, (mask, port) in enumerate(edges):
            weight = weights[direction]
            if port is not None:
                weight = np.where(lanes & 3 == port, weight, np.float32(0))
            current = fma(weight, spike[:, neighbor_lane(lanes, mask)], current)
        for axis in range(axes):
            bridge_lanes = lanes[lanes & (31 // ports) == axis]
            current[:, bridge_lanes] = fma(
                weights[len(edges), :, bridge_lanes].T,
                spike[(group_ids ^ (1 << axis))[:, None], bridge_lanes],
                current[:, bridge_lanes],
            )
        voltage = fma(0.75, voltage, current)
        spike = (voltage >= 1).astype(np.float32)
        voltage -= spike
    return voltage


def global_runner(kernel, drive, initial, weights, steps, threads):
    stream = cp.cuda.Stream()
    voltage = [cp.empty_like(drive) for _ in range(2)]
    bits = [cp.empty_like(initial) for _ in range(2)]
    count = np.int32(drive.size)
    cp.cuda.get_current_stream().synchronize()
    with stream:
        stream.begin_capture()
        previous, previous_bits = drive, initial
        for step in range(steps):
            slot = step & 1
            kernel((drive.size // threads,), (threads,),
                   (drive, weights, previous, previous_bits, voltage[slot], bits[slot], count))
            previous, previous_bits = voltage[slot], bits[slot]
        graph = stream.end_capture()
    return lambda: graph.launch(stream), stream, previous


def measure(run, stream):
    for _ in range(8):
        run()
    start, end = cp.cuda.Event(), cp.cuda.Event()
    samples = []
    for _ in range(25):
        start.record(stream)
        for _ in range(4):
            run()
        end.record(stream)
        end.synchronize()
        samples.append(cp.cuda.get_elapsed_time(start, end) / 4)
    return statistics.median(samples), float(np.percentile(samples, 95))


def resource_usage(binary, name):
    output = subprocess.check_output(
        [str(Path(shutil.which("nvcc")).with_name("cuobjdump.exe")),
         "--dump-resource-usage", binary.name], text=True, cwd=binary.parent,
    )
    match = re.search(rf"Function\s+{name}\s*:\s*REG:(\d+).*?STACK:(\d+).*?LOCAL:(\d+)",
                      output, re.DOTALL)
    if match is None:
        raise RuntimeError(f"Missing resource usage for {name}")
    return tuple(map(int, match.groups()))


def main(output, alternate=False):
    total_modules = 4096
    steps = 64
    rng = np.random.default_rng(422)
    drive = rng.uniform(0.05, 0.85, (total_modules, 32)).astype(np.float32)
    initial = ((drive >= np.float32(0.55)).astype(np.uint32)
               << np.arange(32, dtype=np.uint32)).sum(axis=1, dtype=np.uint32)
    weights = rng.uniform(-0.12, 0.12, (9, total_modules, 32)).astype(np.float32)
    gpu_weights = cp.asarray(weights)
    rows = []
    cases = [("q5", count, 1) for count in (1, 2, 4, 8, 16, 32)]
    cases += [("q5", count, 4) for count in (4, 8, 16, 32)]
    cases += [("sparse_bridges", count, 4) for count in (4, 8, 16, 32)]
    cases += [("q5_plus3", count, 4) for count in (4, 8, 16)]
    if alternate:
        cases = [(local, count, 4) for local in ("q5", *EXTRA_GRAPHS)
                 for count in (4, 8, 16)]
    for local, modules, ports in cases:
        active = active_lanes(local)
        stimulus = drive.copy()
        stimulus[:, active:] = 0
        gpu_drive = cp.asarray(stimulus)
        gpu_initial = cp.asarray(initial & np.uint32((1 << active) - 1))
        expected = reference(stimulus[:modules * 2], weights[:, :modules * 2],
                             modules, local, ports, steps)
        diameter, cross_p95 = bfs(modules, local, ports)
        modes = (True, False) if not alternate and (local, modules, ports) in {
            ("q5", 4, 4), ("q5", 8, 4), ("q5", 16, 4), ("sparse_bridges", 8, 4)
        } else (True,)
        for packed in modes:
            with TemporaryDirectory() as temporary:
                binary = Path(temporary) / "packing.cubin"
                compile_cuda(gpu_source("run_snn", modules, local, ports, packed), binary)
                registers, stack, local_mem = resource_usage(binary, "run_snn")
                cuda_module = cp.cuda.function.Module()
                cuda_module.load(binary.read_bytes())
                kernel = cuda_module.get_function("run_snn")
                for threads in ((64, 128, 256) if packed else (128,)):
                    if threads * registers > 65536:
                        continue
                    if packed:
                        result = cp.empty_like(gpu_drive)
                        grid = (drive.size // (threads * modules),)
                        args = (gpu_drive, gpu_weights, result,
                                np.int32(drive.size), np.int32(steps))

                        def run():
                            kernel(grid, (threads,), args)

                        stream = cp.cuda.get_current_stream()
                    else:
                        run, stream, result = global_runner(
                            kernel, gpu_drive, gpu_initial, gpu_weights, steps, threads
                        )
                    run()
                    stream.synchronize()
                    np.testing.assert_allclose(result[:len(expected)].get(), expected,
                                               atol=2e-5, rtol=0)
                    median, p95 = measure(run, stream)
                    row = {
                        "local": local, "modules": modules, "neurons": modules * active,
                        "neurons_per_module": active,
                        "ports_per_axis": ports, "mode": "warp" if packed else "global",
                        "block_threads": threads, "registers_per_thread": registers,
                        "stack_bytes": stack, "local_bytes": local_mem, "diameter": diameter,
                        "cross_p95_hops": cross_p95, "median_ms": round(median, 5),
                        "p95_ms": round(p95, 5),
                        "G_updates_s": round(total_modules * active * steps / (median * 1e6), 2),
                    }
                    print(row, flush=True)
                    rows.append(row)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("warp_snn_packing.csv"))
    parser.add_argument("--alternate", action="store_true")
    args = parser.parse_args()
    main(args.output, args.alternate)
