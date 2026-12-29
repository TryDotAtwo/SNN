//! Standalone CPU-only probes of a frozen cube SNN. No search or BFS.
//! Build with rustc -O --edition 2021 -C target-cpu=native cube_spike_probe.rs.
//! Input: 1024 fitting rows, 512 held-out rows, repeats of the first 64 held-out
//! rows. Each has 48 color bytes followed by LE f32 [walk length, 18 policy
//! targets, 998 input currents, 998 pooled 0..10, 998 pooled 10..25].
//! Stdout: CSV. Stderr: split composition and activity.
use std::collections::HashSet;
use std::fs;

const FIT: usize = 1024;
const TEST: usize = 512;
const REPEAT: usize = 64;
const N: usize = FIT + TEST + REPEAT;
const REGIONS: usize = 998;
const STICKERS: usize = 48;
const COLORS: usize = 6;
const MOVES: usize = 18;
const OUTPUTS: usize = 1 + MOVES + STICKERS * COLORS;
const ROW_BYTES: usize = STICKERS + 4 * (1 + MOVES + 3 * REGIONS);
// Fix ridge strength across views in units of mean centered kernel diagonal.
// Nothing, including the feature scaling, is fitted from evaluation rows.
const RIDGE: f64 = 0.25;

struct Record {
    board: [u8; STICKERS],
    y: Vec<f64>,
    x: Vec<f64>,
}

fn read(path: &str) -> Vec<Record> {
    let bytes = fs::read(path).expect("cannot read logged cube probes");
    assert_eq!(
        bytes.len(),
        N * ROW_BYTES,
        "unexpected record count or layout"
    );
    let mut rows = Vec::with_capacity(N);
    for buf in bytes.chunks_exact(ROW_BYTES) {
        let board: [u8; STICKERS] = buf[..STICKERS].try_into().unwrap();
        let mut floats = buf[STICKERS..]
            .chunks_exact(4)
            .map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap())));
        let mut y: Vec<_> = floats.by_ref().take(1 + MOVES).collect();
        assert!(
            y[1..].iter().all(|p| *p >= 0.0) && (y[1..].iter().sum::<f64>() - 1.0).abs() < 1e-5
        );
        y.resize(OUTPUTS, 0.);
        for (s, &c) in board.iter().enumerate() {
            assert!(usize::from(c) < COLORS);
            y[1 + MOVES + s * COLORS + usize::from(c)] = 1.;
        }
        let x: Vec<_> = floats.collect();
        assert!(x.iter().chain(&y).all(|v| v.is_finite()));
        rows.push(Record { board, y, x });
    }
    let split = |name: &str, set: &[Record]| {
        let distinct = set.iter().map(|r| r.board).collect::<HashSet<_>>();
        let mean_depth = set.iter().map(|r| r.y[0]).sum::<f64>() / set.len() as f64;
        let labels = set
            .iter()
            .flat_map(|r| &r.y[1..=MOVES])
            .filter(|&&p| p > 0.)
            .count();
        eprintln!(
            "{name}: n={} unique={} mean_witness={mean_depth:.3} mean_positive_actions={:.3}",
            set.len(),
            distinct.len(),
            labels as f64 / set.len() as f64
        );
        distinct
    };
    let train = split("fit", &rows[..FIT]);
    let test = split("unseen", &rows[FIT..FIT + TEST]);
    assert!(
        train.is_disjoint(&test),
        "boards overlap between probe fit and holdout"
    );
    for i in 0..REPEAT {
        assert_eq!(
            rows[FIT + i].board,
            rows[FIT + TEST + i].board,
            "repeat order"
        );
    }
    for (i, name) in ["ticks_0_10", "ticks_10_25"].iter().enumerate() {
        // CUDA pool_spikes returns readout_gain * count / (cells * ticks).
        let mut silent = vec![true; REGIONS];
        let mut mean = 0.;
        for row in &rows[FIT..FIT + TEST] {
            let chunk = &row.x[(1 + i) * REGIONS..(2 + i) * REGIONS];
            for (s, &v) in silent.iter_mut().zip(chunk) {
                *s &= v == 0.;
                mean += v / 8.;
            }
        }
        eprintln!(
            "{name}: mean_spikes_per_cell_tick_equal_ROI={:.6} always_silent_ROIs={}",
            mean / (REGIONS * TEST) as f64,
            silent.iter().filter(|&&x| x).count()
        );
    }
    rows
}

fn axpy(dst: &mut [f64], a: f64, src: &[f64]) {
    for (d, &x) in dst.iter_mut().zip(src) {
        *d += a * x;
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = [0.; 8];
    let chunks = a.len() / 8;
    for (left, right) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for j in 0..8 {
            sum[j] += left[j] * right[j];
        }
    }
    sum.iter().sum::<f64>()
        + a[8 * chunks..]
            .iter()
            .zip(&b[8 * chunks..])
            .map(|(x, y)| x * y)
            .sum::<f64>()
}

fn average(x: &[Vec<f64>]) -> Vec<f64> {
    let mut mean = vec![0.; x[0].len()];
    for row in x {
        axpy(&mut mean, 1. / x.len() as f64, row);
    }
    mean
}

// Dual ridge, unpenalized intercept. Factor only the lower triangle.
// Returns predictions for held-out rows and repeats, plus the participation
// ratio (tr K)^2 / tr(K^2) of the centered training features.
fn fit(mut x: Vec<Vec<f64>>, rows: &[Record]) -> (Vec<Vec<f64>>, f64) {
    let mean = average(&x[..FIT]);
    for row in &mut x {
        axpy(row, -1., &mean);
    }
    let mut gram = Vec::with_capacity(FIT);
    let (mut trace, mut frob) = (0., 0.);
    for i in 0..FIT {
        let row: Vec<_> = x[..=i].iter().map(|s| dot(&x[i], s)).collect();
        trace += row[i];
        frob += 2. * dot(&row, &row) - row[i].powi(2);
        gram.push(row);
    }
    let mut coeff: Vec<_> = rows[..FIT].iter().map(|r| r.y.clone()).collect();
    let intercept = average(&coeff);
    if trace == 0. {
        return (vec![intercept; TEST + REPEAT], 0.);
    }
    let lambda = RIDGE * trace / FIT as f64;
    for i in 0..FIT {
        let (prev, current) = gram.split_at_mut(i);
        let g = &mut current[0];
        let (old, present) = coeff.split_at_mut(i);
        let u = &mut present[0];
        axpy(u, -1., &intercept);
        for j in 0..i {
            g[j] = (g[j] - dot(&g[..j], &prev[j][..j])) / prev[j][j];
            axpy(u, -g[j], &old[j]);
        }
        g[i] = (g[i] + lambda - dot(&g[..i], &g[..i])).sqrt();
        assert!(g[i] > 0., "nonpositive Cholesky pivot");
        for v in u {
            *v /= g[i];
        }
    }
    for i in (0..FIT).rev() {
        let (old, present) = coeff.split_at_mut(i);
        let u = &mut present[0];
        for v in u.iter_mut() {
            *v /= gram[i][i];
        }
        for j in 0..i {
            axpy(&mut old[j], -gram[i][j], u);
        }
    }
    let pred = x[FIT..]
        .iter()
        .map(|query| {
            let mut y = intercept.clone();
            for (w, s) in coeff.iter().zip(&x) {
                axpy(&mut y, dot(query, s), w);
            }
            y
        })
        .collect();
    (pred, trace * trace / frob)
}

// RMS pair differences per feature. The first 64 unseen positions give
// both the same-board and different-board comparisons, avoiding depth drift.
fn variation(rows: &[Record], x: &[Vec<f64>]) -> (f64, f64, usize) {
    let (mut same, mut other, mut n) = (0., 0., 0usize);
    let distance = |a: usize, b: usize| {
        x[a].iter()
            .zip(&x[b])
            .map(|(u, v)| (u - v).powi(2))
            .sum::<f64>()
    };
    for i in FIT..FIT + REPEAT {
        same += distance(i, i + TEST);
        for j in FIT..i {
            if rows[i].board != rows[j].board {
                other += distance(i, j);
                n += 1;
            }
        }
    }
    let width = x[0].len();
    let constants = (0..width)
        .filter(|&j| x[FIT..FIT + TEST].iter().all(|r| r[j] == x[FIT][j]))
        .count();
    (
        (same / (REPEAT * width) as f64).sqrt(),
        (other / (n * width) as f64).sqrt(),
        constants,
    )
}

fn argmax(a: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best
}

fn report(name: &str, x: Vec<Vec<f64>>, rows: &[Record]) {
    let width = x[0].len();
    let (same, other, constants) = variation(rows, &x);
    let ratio = if other > 0. { same / other } else { f64::NAN };
    let (pred, rank) = fit(x, rows);
    let (mut top1, mut top8, mut stickers, mut boards, mut flips) = (0, 0, 0, 0, 0);
    let mut error = 0.;
    for (i, r) in rows[FIT..FIT + TEST].iter().enumerate() {
        let p = &pred[i];
        error += (p[0] - r.y[0]).powi(2);
        let mut order: [usize; MOVES] = std::array::from_fn(|j| j + 1);
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        top1 += usize::from(r.y[order[0]] > 0.);
        top8 += usize::from(order[..8].iter().any(|&a| r.y[a] > 0.));
        if i < REPEAT {
            flips += usize::from(1 + argmax(&pred[TEST + i][1..=MOVES]) != order[0]);
        }
        let hits = p[1 + MOVES..]
            .chunks_exact(COLORS)
            .zip(r.board)
            .filter(|(v, c)| argmax(v) == usize::from(*c))
            .count();
        stickers += hits;
        boards += usize::from(hits == STICKERS);
    }
    let rmse = (error / TEST as f64).sqrt();
    let sticker_pct = 100. * stickers as f64 / (TEST * STICKERS) as f64;
    println!("{name},{width},{TEST},{top1},{top8},{rmse:.5},{sticker_pct:.3},{boards},{rank:.3},{constants},{same:.7},{other:.7},{ratio:.6},{REPEAT},{flips}");
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: cube_spike_probe INPUT.bin > probes.csv");
    let rows = read(&path);
    println!("view,features,n,walk_top1_hits,walk_top8_hits,walk_rmse,sticker_pct,exact_boards,fit_effective_rank,unseen_constant_features,repeat_rms,different_board_rms,noise_ratio,n_repeat,repeat_top1_flips");
    // Zero features give the training means (no-information control).
    report("intercept", vec![vec![0.]; N], &rows);
    report(
        "board_one_hot",
        rows.iter().map(|r| r.y[1 + MOVES..].to_vec()).collect(),
        &rows,
    );
    for (name, begin, end) in [
        ("currents", 0, 1),
        ("spikes_0_10", 1, 2),
        ("spikes_10_25", 2, 3),
        ("spikes_both", 1, 3),
    ] {
        let x = rows
            .iter()
            .map(|r| r.x[REGIONS * begin..REGIONS * end].to_vec())
            .collect();
        report(name, x, &rows);
    }
}
