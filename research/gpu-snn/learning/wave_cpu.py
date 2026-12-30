"""Compile and measure a prefix-only packed memory plus suffix-only vote."""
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
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using Byte = std::uint8_t;
using Clock = std::chrono::steady_clock;
#include "protocol.hpp"

using State = std::array<Byte, (slots + 7) / 8>;
static_assert(sizeof(State) == (slots + 7) / 8);

static inline void remember(const Byte* prefix, State& state) {
    for (std::size_t group = 0; group < state.size(); ++group) {
        unsigned packed = 0;
        for (unsigned k = 0; k < 8; ++k) {
            const auto j = 8 * group + k;
            if (j < slots) packed |= unsigned(prefix[early[j]] == high) << k;
        }
        state[group] = Byte(packed);
    }
}

struct Answer { int pred, sum; };

static inline Answer answer(const Byte* suffix, const State& state) {
    int sum = 0;
    for (std::size_t j = 0; j < slots; ++j) {
        const Byte v = suffix[late[j]];
        if (!v) continue;
        const int m = (state[j / 8] >> (j % 8)) & 1;
        const int b = int(v == high);
        const int sign = 1 - 2 * ((negative[j / 8] >> (j % 8)) & 1);
        sum += sign * (2 * (m ^ b) - 1);
    }
    return {int(sum > 0), sum};
}

static inline Answer predict(const Byte* packet) {
    State state;
    remember(packet, state);
    asm volatile("" : : "m"(state) : "memory");
    return answer(packet + onset_bytes, state);
}

struct Row { Answer value; std::int64_t ns; };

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
    csv << "row,pred,time_ns,signed_sum\n";
    for (std::size_t j = 0; j < n; ++j)
        csv << j << ',' << out[j].value.pred << ',' << out[j].ns
            << ',' << out[j].value.sum << '\n';
    csv.close();
    // Payload sizes exclude format dimensions, executable and temporary registers.
    std::cout << sizeof(State) << ' ' << sizeof(early) << ' ' << sizeof(late)
              << ' ' << sizeof(negative) << ' ' << sizeof(high) << '\n';
}
'''


def indices(name, values):
    bits = next(b for b in (8, 16, 32, 64) if max(values) < 1 << b)
    return (f'constexpr std::uint{bits}_t {name}[] = {{'
            + ','.join(map(str, values)) + '};\n')


def protocol(path):
    p = json.loads(path.read_text())
    ticks, bands, onset = p['ticks'], p['bands'], p['onset']
    slots = p['slots']
    n = len(slots)
    if not n or not (0 < onset < p['switch'] < ticks and 0 < p['low'] < p['high'] <= 255):
        raise ValueError('Invalid dimensions')
    early, late = [], []
    negative = [0] * ((n + 7) // 8)
    for j, slot in enumerate(slots):
        if not (0 <= slot['position'] < onset and onset <= slot['first'] < p['switch']
                and 0 <= slot['write'] < bands and 0 <= slot['query'] < bands
                and slot['sign'] in (-1, 1)):
            raise ValueError('Invalid slot')
        early.append(slot['position'] * bands + slot['write'])
        late.append((slot['first'] - onset) * bands + slot['query'])
        negative[j // 8] |= int(slot['sign'] < 0) << (j % 8)
    if len(set(early)) != n or len(set(late)) != n:
        raise ValueError('Duplicate protocol slot')
    return (f'constexpr std::size_t slots={n}, packet_bytes={ticks * bands}, '
            f'onset_bytes={onset * bands};\n'
            f'constexpr Byte high={p["high"]};\n'
            + indices('early', early) + indices('late', late) + indices('negative', negative))


def run(d):
    result = d / 'cpu.csv'
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / 'protocol.hpp').write_text(protocol(d / 'ports.json'))
        src, exe = root / 'wave.cpp', root / 'wave'
        src.write_text(CPP)
        start = time.perf_counter()
        subprocess.run([os.environ.get('CXX', 'g++'), '-std=c++17', '-O3', '-march=native',
                        str(src), '-o', str(exe)], check=True)
        compile_s = time.perf_counter() - start
        sizes = subprocess.check_output([exe, d / 'test.u8', result], text=True)
    state, early, late, signs, level = map(int, sizes.split())

    # The inference executable has exited before any target is read.
    times, hits = [], []
    incorrect_sum = 0
    with (d / 'test.csv').open(newline='') as f, result.open(newline='') as g:
        for i, (truth, row) in enumerate(zip(csv.DictReader(f), csv.DictReader(g), strict=True)):
            if int(truth['row']) != i or int(row['row']) != i:
                raise ValueError('Row alignment')
            hits.append(int(truth['target']) == int(row['pred']))
            incorrect_sum += int(truth['signed_sum']) != int(row['signed_sum'])
            times.append(int(row['time_ns']))
    p50, p95 = np.percentile(times, [50, 95]) / 1000
    report = dict(n=len(hits), correct=sum(hits),
                  full=int(np.asarray(hits).reshape(-1, 4).all(axis=1).sum()),
                  incorrect_sum=incorrect_sum, state_bytes=state,
                  parameter_bytes=early + late + signs + level,
                  early_bytes=early, late_bytes=late, orientation_bytes=signs,
                  level_bytes=level, p50_us=float(p50), p95_us=float(p95), compile_s=compile_s)
    (d / 'cpu.json').write_text(json.dumps(report, indent=2) + '\n')
    print(d, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', nargs='+', type=Path)
    for directory in parser.parse_args().directories:
        run(directory)
