//! From the repository root, rustc --edition=2021 -O training/beam/cube_route_catalog.rs
//! Run cube_route_catalog [checkpoint.io] [output.cuh]. No training or test boards are read.
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{moves, State, MOVES};
use std::{collections::HashMap, fmt::Write, fs};

const BLOCKS: usize = 46;
const ROI: usize = 998;
const FACES: usize = 6;
const POS: usize = 48;
const ALL: u64 = (1 << POS) - 1;
type Energy = [[f64; POS]; BLOCKS];
type Assignment = [u8; BLOCKS]; // bit f means this block sleeps on face f
const CHECKPOINT: &str = "results/beam/cube3/segments25/mixed/out/mixed/final.io";
const HEADER: &str = "training/shd/cube_route_catalog.cuh";

// region_matched.hpp, matched_detail::repack_desktop assigns this interval
// to block b. The later warp scheduler permutes only within a physical CTA.
fn regions(b: usize) -> std::ops::Range<usize> {
    b * ROI / BLOCKS..(b + 1) * ROI / BLOCKS
}

fn energy(path: &str) -> Energy {
    let bytes = fs::read(path).unwrap();
    const INPUT: usize = (POS * 6 + 1) * ROI;
    assert_eq!(&bytes[..8], b"PUREC001");
    assert_eq!(bytes.len(), 8 + 4 * (INPUT + (MOVES + 1) * (2 * ROI + 1)));
    let w: Vec<_> = bytes[8..]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
        .collect();
    assert!(w.iter().all(|x| x.is_finite()));
    let mut e = [[0.; POS]; BLOCKS];
    for (b, row) in e.iter_mut().enumerate() {
        for r in regions(b) {
            // Readout layout [18 policies + value][2 windows][998].
            let gain = (0..2 * (MOVES + 1))
                .map(|j| w[INPUT + j * ROI + r].powi(2))
                .sum::<f64>()
                .sqrt();
            for (p, cost) in row.iter_mut().enumerate() {
                let color = |c: usize| w[(6 * p + c) * ROI + r];
                let mean = (0..6).map(color).sum::<f64>() / 6.;
                *cost += gain * (0..6).map(|c| (color(c) - mean).powi(2)).sum::<f64>() / 6.;
            }
        }
    }
    e
}

fn supports() -> [u64; FACES] {
    let labels: State = std::array::from_fn(|i| i as u8);
    let mut out = [0; FACES];
    for (a, perm) in moves(labels) {
        let mask = (0..POS).fold(0, |s, i| s | (u64::from(perm[i] != labels[i]) << i));
        let m = &mut out[usize::from(a / 3)];
        assert!(mask.count_ones() == 20 && (*m == 0 || *m == mask));
        *m = mask;
    }
    out
}

fn faces(mask: u8) -> impl Iterator<Item = usize> {
    (0..FACES).filter(move |i| mask & (1 << i) != 0)
}
fn allowed(sleep: u8, support: &[u64; FACES]) -> u64 {
    faces(sleep).fold(ALL, |mask, f| mask & !support[f])
}
fn lost(row: &[f64; POS], mask: u64) -> f64 {
    (0..POS)
        .filter(|p| mask & (1 << p) == 0)
        .map(|p| row[p])
        .sum()
}

// Dual prices are used ONLY to accelerate exact optimization. For any fixed
// prices every feasible plan pays the same sum of face prices. Subtracting
// per-block minima then leaves nonnegative costs, safe for prefix pruning.
fn solve(e: &Energy, support: &[u64; FACES], k: usize) -> Assignment {
    let quota = (BLOCKS - k) as u8;
    let options: Vec<u8> = (0..64u8)
        .filter(|m| m.count_ones() <= 2 && m & (m >> 1) & 0b010101 == 0)
        .collect();
    let scale = e.iter().flatten().sum::<f64>() / BLOCKS as f64;
    assert!(scale > 0.);
    let costs: Vec<Vec<(u8, f64)>> = e
        .iter()
        .map(|row| {
            options
                .iter()
                .map(|&m| (m, lost(row, allowed(m, support)) / scale))
                .collect()
        })
        .collect();
    let mut prices = [0.33; FACES];
    let mut best = (f64::NEG_INFINITY, prices);
    for iter in 0..4096 {
        let mut deficit = [i32::from(quota); FACES];
        let discount: [f64; 64] = std::array::from_fn(|m| faces(m as u8).map(|f| prices[f]).sum());
        let mut dual = prices.iter().sum::<f64>() * f64::from(quota);
        for row in &costs {
            let (m, x) = row
                .iter()
                .map(|&(m, c)| (m, c - discount[m as usize]))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            dual += x;
            for f in faces(m) {
                deficit[f] -= 1;
            }
        }
        if dual > best.0 {
            best = (dual, prices);
        }
        if deficit == [0; FACES] {
            break;
        }
        let rate = 0.001 * (1. - iter as f64 / 4096.).powi(3);
        for f in 0..FACES {
            prices[f] += rate * f64::from(deficit[f]);
        }
    }
    let mut rows = Vec::new();
    for (b, mut row) in costs.into_iter().enumerate() {
        for (m, x) in &mut row {
            *x -= faces(*m).map(|f| best.1[f]).sum::<f64>();
        }
        row.sort_by(|a, b| a.1.total_cmp(&b.1));
        let min = row[0].1;
        for (_, x) in &mut row {
            *x -= min;
        }
        rows.push((b, row));
    }
    rows.sort_by(|a, b| b.1[1].1.total_cmp(&a.1[1].1));
    // At each prefix, keep the cheapest plan for each six-face usage vector.
    // Once a plan fits the bound, every omitted plan costs strictly more.
    let mut bound = 1e-5;
    loop {
        let mut dp = HashMap::from([([0u8; FACES], (0., [0u8; BLOCKS]))]);
        for (i, (b, choices)) in rows.iter().enumerate() {
            let mut next = HashMap::new();
            let left = (BLOCKS - i - 1) as u8;
            for (counts, (cost, plan)) in dp {
                for &(m, add) in choices {
                    if cost + add > bound {
                        break;
                    }
                    let mut dst = counts;
                    for f in faces(m) {
                        dst[f] += 1;
                    }
                    if dst.iter().any(|&x| x > quota || x + left < quota) {
                        continue;
                    }
                    let entry = next.entry(dst).or_insert((f64::INFINITY, [0; BLOCKS]));
                    let mut candidate = plan;
                    candidate[*b] = m;
                    if (cost + add, candidate) < *entry {
                        *entry = (cost + add, candidate);
                    }
                }
            }
            dp = next;
            if dp.is_empty() {
                break;
            }
        }
        if let Some((_, plan)) = dp.get(&[quota; FACES]) {
            return *plan;
        }
        bound *= 4.;
    }
}

// One deterministic Fisher-Yates permutation shared by both K. Shuffle only
// equally sized blocks so the number of trainable input weights also matches.
fn permutation() -> [usize; BLOCKS] {
    let mut order = std::array::from_fn(|i| i);
    let mut seed = 0x37f2_a94d_b760_158bu64;
    for n in [21, 22] {
        let ids: Vec<_> = (0..BLOCKS).filter(|&b| regions(b).len() == n).collect();
        for i in (1..ids.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            order.swap(ids[i], ids[seed as usize % (i + 1)]);
        }
    }
    order
}

fn main() {
    let mut args = std::env::args().skip(1);
    let e = energy(&args.next().unwrap_or_else(|| CHECKPOINT.into()));
    let total = e.iter().flatten().sum::<f64>();
    let support = supports();
    let shuffle = permutation();
    let mut out = String::from("// Generated by training/beam/cube_route_catalog.rs. Bit p permits sticker p.\n#pragma once\n#include <stdint.h>\n__host__ __device__ inline uint64_t catalog_patch(int k, int block) {\n");
    for k in [32, 36] {
        let plan = solve(&e, &support, k);
        let masks = plan.map(|m| allowed(m, &support));
        let counts = support.map(|s| masks.iter().filter(|&&x| x & s != 0).count());
        assert_eq!(counts, [k; FACES]);
        let mut sizes = [0; POS + 1];
        let (mut optimized, mut control, mut weights) = (0., 0., 0);
        writeln!(out, "    if (k == {k}) switch (block) {{").unwrap();
        for (b, &mask) in masks.iter().enumerate() {
            let name: String = faces(plan[b]).map(|f| b"FBRLDU"[f] as char).collect();
            let n = mask.count_ones() as usize;
            sizes[n] += 1;
            weights += n * 6 * regions(b).len();
            optimized += lost(&e[b], mask);
            control += lost(&e[b], masks[shuffle[b]]);
            writeln!(
                out,
                "    case {b}: return 0x{mask:012x}ULL; // {n} allowed, sleep {name:?}"
            )
            .unwrap();
        }
        out.push_str("    }\n");
        let histogram: Vec<_> = sizes.iter().enumerate().filter(|(_, n)| **n > 0).collect();
        println!("K={k} active FBRLDU={counts:?} (allowed,blocks)={histogram:?} input_weights={weights} retained={:.4}% shuffled={:.4}%",
            100. * (1. - optimized / total), 100. * (1. - control / total));
    }
    out.push_str("    return 0;\n}\n__host__ __device__ inline uint64_t catalog_shuffled_patch(int k, int block) {\n    switch (block) {\n");
    for (b, src) in shuffle.into_iter().enumerate() {
        writeln!(out, "    case {b}: return catalog_patch(k, {src});").unwrap();
    }
    out.push_str("    default: return 0;\n    }\n}\n");
    fs::write(args.next().unwrap_or_else(|| HEADER.into()), out).unwrap();
}
