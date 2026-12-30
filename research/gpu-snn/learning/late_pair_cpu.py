"""Compile and measure a physical-channel bit memory for two late addresses."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np


CPP = r'''
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using Byte = std::uint8_t;
using Clock = std::chrono::steady_clock;
#include "protocol.hpp"

using State = std::array<Byte, (slots + 7) / 8>;
static_assert(sizeof(State) == (slots + 7) / 8);

static inline void write_x(const Byte* frame, State& state) {
    for (auto port : bank_a)
        state[port / 8] |= Byte(unsigned(frame[port] == high) << (port % 8));
}

static inline void write_y(const Byte* frame, State& state) {
    for (auto port : bank_b)
        state[port / 8] |= Byte(unsigned(frame[port] == high) << (port % 8));
}

static inline int answer(const State& state, const Byte* ask, const Byte* middle) {
    for (auto src : bank_a) {
        if (ask[src] != probe) continue;
        const int x = (state[src / 8] >> (src % 8)) & 1;
        for (std::size_t j = 0; j < std::size(bank_b); ++j) {
            const auto dst = bank_b[j];
            if (middle[dst] != half_probe) continue;
            const int y = (state[dst / 8] >> (dst % 8)) & 1;
            return x ^ y ^ ((negative[j / 8] >> (j % 8)) & 1);
        }
    }
    throw std::runtime_error("missing address");
}

static inline int predict(const Byte* packet) {
    State state{};
    write_x(packet + offsets[0], state);
    asm volatile("" : : "m"(state) : "memory");
    write_y(packet + offsets[1], state);
    asm volatile("" : : "m"(state) : "memory");
    return answer(state, packet + offsets[2], packet + offsets[3]);
}

struct Row { int value; std::int64_t ns; };

int main(int argc, char** argv) {
    if (argc != 3) throw std::runtime_error("expected packet and result paths");
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    const std::streamoff size = in.tellg();
    if (size <= 0 || size % packet_bytes) throw std::runtime_error("invalid packets");
    std::vector<Byte> ram(static_cast<std::size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(ram.data()), size))
        throw std::runtime_error("short packet file");
    const auto n = ram.size() / packet_bytes;
    std::vector<Row> out(n);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), std::size_t(0));
    std::mt19937 rng(1);
    std::shuffle(order.begin(), order.end(), rng);
    for (auto j : order) {
        const Byte* packet = ram.data() + j * packet_bytes;
        const auto start = Clock::now();
        asm volatile("" : : "r"(packet) : "memory");
        out[j].value = predict(packet);
        asm volatile("" : : "m"(out[j].value) : "memory");
        const auto end = Clock::now();
        out[j].ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }
    std::ofstream csv(argv[2]);
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv << "row,pred,time_ns\n";
    for (std::size_t j = 0; j < n; ++j)
        csv << j << ',' << out[j].value << ',' << out[j].ns << '\n';
    csv.close();
    // Count LUTs, frame offsets and levels. Exclude shape, code and registers.
    std::cout << sizeof(State) << ' ' << sizeof(bank_a) + sizeof(bank_b)
              << ' ' << sizeof(negative) << ' ' << sizeof(offsets)
              << ' ' << sizeof(high) + sizeof(probe) + sizeof(half_probe) << '\n';
}
'''


def indices(name, values):
    bits = next(b for b in (8, 16, 32, 64) if max(values) < 1 << b)
    return (f'constexpr std::uint{bits}_t {name}[] = {{'
            + ','.join(map(str, values)) + '};\n')


def protocol(p):
    n, ticks = p['bands'], p['ticks']
    a, b, signs = p['a'], p['b'], p['signs']
    if not (a and b and sorted(a + b) == list(range(n))
            and len(signs) == len(b) and all(s in (-1, 1) for s in signs)):
        raise ValueError('Invalid port layout')
    frames = [p[k] for k in ('first', 'second', 'ask', 'middle')]
    if not (0 <= frames[0] < frames[1] < frames[2] < frames[3] < p['last'] < ticks
            and 0 < p['low'] < p['high'] <= 255
            and 0 < p['probe'] <= 255 and 0 < p['half_probe'] <= 255):
        raise ValueError('Invalid timing or levels')
    negative = [0] * ((len(b) + 7) // 8)
    for j, sign in enumerate(signs):
        negative[j // 8] |= int(sign < 0) << (j % 8)
    return (f'constexpr std::size_t slots={n}, packet_bytes={ticks * n};\n'
            f'constexpr Byte high={p["high"]}, probe={p["probe"]}, '
            f'half_probe={p["half_probe"]};\n'
            + indices('bank_a', a) + indices('bank_b', b)
            + indices('negative', negative) + indices('offsets', [t * n for t in frames]))


def run(d):
    p = json.loads((d / 'format.json').read_text())
    result = d / 'cpu.csv'
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'protocol.hpp').write_text(protocol(p))
        src, exe = root / 'late_pair.cpp', root / 'late_pair'
        src.write_text(CPP)
        start = time.perf_counter()
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-march=native',
                        str(src), '-o', str(exe)], check=True)
        compile_s = time.perf_counter() - start
        sizes = subprocess.check_output([exe, d / 'test.u8', result], text=True)
    state, ports, signs, offsets, level = map(int, sizes.split())

    # The inference executable has exited before any target is read.
    times, hits = [], []

    with (d / 'test.csv').open(newline='') as f, result.open(newline='') as g:
        for i, (truth, row) in enumerate(zip(csv.DictReader(f), csv.DictReader(g), strict=True)):
            if int(truth['row']) != i or int(row['row']) != i:
                raise ValueError('Row alignment')
            hits.append(int(truth['target']) == int(row['pred']))

            times.append(int(row['time_ns']))
    p50, p95 = np.percentile(times, [50, 95]) / 1000
    report = dict(n=len(hits), correct=sum(hits),
                  full=int(np.asarray(hits).reshape(-1, 4).all(axis=1).sum()),
                  answer_frame=p["middle"], state_bytes=state,
                  parameter_bytes=ports + signs + offsets + level,
                  port_bytes=ports, offset_bytes=offsets, orientation_bytes=signs,
                  level_bytes=level, p50_us=float(p50), p95_us=float(p95), compile_s=compile_s)
    (d / 'cpu.json').write_text(json.dumps(report, indent=2) + '\n')
    print(d, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    for directory in parser.parse_args().directories:
        run(directory)
