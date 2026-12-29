//! Incremental state only. Queries operate on copies, and never replay history.
use super::{cap24::Rng, source, B, F, G, GRU, H, N, O, R};
#[derive(Clone, Copy, Default)]
struct State {
    v: [f32; 8],
    spikes: u8,
}
fn step(w: &[f32], s: &mut State, x: usize, a: f32) {
    if GRU {
        let b = 3 * N * F;
        let r = b + 3 * N;
        let old = s.v;
        for j in 0..N {
            let mut z = [0f32; 3];
            for (i, &h) in old[..N].iter().enumerate() {
                for l in 0..3 {
                    z[l] += h * w[r + 3 * N * i + l * N + j];
                }
            }
            let p = |l: usize| w[b + l * N + j] + w[x * N * 3 + l * N + j] * a;
            let keep = 1. / (1. + (-p(0) - z[0]).exp());
            let reset = 1. / (1. + (-p(1) - z[1]).exp());
            s.v[j] = keep * old[j] + (1. - keep) * (p(2) + reset * z[2]).tanh();
        }
    } else {
        let mut bits = 0;
        for j in 0..N {
            let u = w[B + j] + w[x * N + j] * a + w[R + j] * ((s.spikes >> source(j)) & 1) as f32;
            let g = (u.abs() - w[G + j]).clamp(0., 1.);
            s.v[j] += g * (3f32.copysign(u) - s.v[j]);
            bits |= ((s.v[j] > w[H + j]) as u8) << j;
        }
        s.spikes = bits;
    }
}
fn query(w: &[f32], mut s: State, a: f32) -> u8 {
    step(w, &mut s, 4, a);
    let mut scores = [0f32; 4];
    let offset = if GRU { 3 * N * (F + 1 + N) } else { O };
    for c in 0..4 {
        for j in 0..N {
            scores[c] += w[offset + c * N + j]
                * if GRU {
                    s.v[j]
                } else {
                    ((s.spikes >> j) & 1) as f32
                };
        }
    }
    (0..4)
        .max_by(|&i, &j| scores[i].total_cmp(&scores[j]))
        .unwrap() as u8
}
pub(super) fn run() {
    assert!(N == 4 || N == 8);
    let model = if GRU { "gru" } else { "snn" };
    let bytes = std::fs::read(format!("cap24-{model}{N}-k1.f32le")).unwrap();
    let w: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    const K: usize = 131072;
    if std::env::args().any(|s| s == "--jitter") {
        println!("model,width,keys,writes,scale,correct,accuracy_pct,spikes");
        for scale in ["weak", "clip", "unit9", "native"] {
            let mut rng = Rng(240972);
            let mut states = vec![State::default(); K];
            let mut reference = vec![4u8; K];
            let mut order: Vec<_> = (0..K).collect();
            for i in (1..K).rev() {
                order.swap(i, rng.n(i + 1));
            }
            let amp = |raw: usize| match scale {
                "weak" => (3 + raw % 4) as f32,
                "clip" => (3 + raw % 4).clamp(7, 11) as f32,
                "unit9" => 9.,
                _ => (7 + raw % 5) as f32,
            };
            let mut spikes = 0u64;
            for i in 0..K * 8 {
                let key = if i < K { order[i] } else { rng.n(K) };
                let v = rng.n(4);
                step(&w, &mut states[key], v, amp(rng.n(20)));
                reference[key] = v as u8;
                spikes += states[key].spikes.count_ones() as u64;
            }
            let mut correct = 0;
            for i in (1..K).rev() {
                order.swap(i, rng.n(i + 1));
            }
            for key in order {
                correct += (query(&w, states[key], amp(rng.n(20))) == reference[key]) as usize;
            }
            println!(
                "{model},{N},{K},{},{scale},{correct},{:.6},{spikes}",
                K * 8,
                100. * correct as f64 / K as f64
            );
        }
        return;
    }
    println!(
        "model,width,keys,cells,amplitude_min,amplitude_max,writes,correct,accuracy_pct,spikes"
    );
    for (lo, range) in [(7, 5), (4, 11), (3, 4)] {
        let mut rng = Rng(241837);
        let mut states = vec![State::default(); K];
        let mut reference = vec![4u8; K];
        let mut order: Vec<_> = (0..K).collect();
        let mut spikes = 0u64;
        for pass in 0..32 {
            for j in (1..K).rev() {
                order.swap(j, rng.n(j + 1));
            }
            for &key in &order {
                let v = rng.n(4);
                let a = (lo + rng.n(range)) as f32;
                step(&w, &mut states[key], v, a);
                reference[key] = v as u8;
                spikes += states[key].spikes.count_ones() as u64;
            }
            if [3, 31].contains(&pass) {
                let mut qrng = Rng(345 + pass);
                let mut correct = 0;
                for j in (1..K).rev() {
                    order.swap(j, qrng.n(j + 1));
                }
                for &key in &order {
                    correct += (query(&w, states[key], (lo + qrng.n(range)) as f32)
                        == reference[key]) as usize;
                }
                println!(
                    "{model},{N},{K},{},{lo},{},{},{correct},{:.6},{spikes}",
                    N * K,
                    lo + range - 1,
                    (pass + 1) * K as u64,
                    100. * correct as f64 / K as f64
                );
            }
        }
    }
}
