// Frozen first layer. CPU FP32, offline linear probes only.
#[allow(dead_code)]
mod events;
fn weight(i: usize) -> f32 {
    let mut x = 1u32 ^ 0xb705cd87 ^ i as u32;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    ((x >> 8) as f32 / 8388608. - 1.) / 140f32.sqrt()
}
fn main() {
    const N: usize = 512;
    let w: Vec<_> = (0..140 * N)
        .map(|i| weight((i % N) * 140 + i / N))
        .collect();
    let mut weights = vec![[0f32; 4]; 6 * 2 * 5 * 513];
    println!("split,width,mode,pairs,distinct95,distinct99,spikes_per_cell_tick,linear_pct,query_routed_pct");
    for (split, gap) in [("train", 0), ("short", 2), ("mid", 30), ("long", 60)] {
        let seed = split.bytes().fold(23u64, |a, b| a * 257 + b as u64);
        let mut prev = [[[0u128; 4]; 2]; 6];
        let mut distinct = [[[0; 2]; 2]; 6];
        let mut counts = [[0u64; 2]; 6];
        let mut n = 0;
        let mut samples = Vec::new();
        let training = split == "train";
        events::generate(
            seed,
            if training { 640 } else { 128 },
            4,
            gap,
            true,
            std::io::sink(),
            |x, y| {
                let q = (0..4)
                    .find(|&q| {
                        x[99 * 140 + 96 + 8 * q..99 * 140 + 104 + 8 * q]
                            .iter()
                            .all(|&v| v >= 3)
                    })
                    .unwrap();
                let mut last = [[0u128; 4]; 6];
                let mut v = [[0f32; N]; 6];
                for (t, frame) in x.chunks_exact(140).enumerate() {
                    let mut u = [0f32; N];
                    for (i, &a) in frame.iter().enumerate() {
                        if a != 0 {
                            for (d, b) in u.iter_mut().zip(&w[i * N..(i + 1) * N]) {
                                *d += a as f32 * b;
                            }
                        }
                    }
                    let event = frame.iter().any(|&a| a >= 3);
                    for m in 0..6 {
                        let mut mask = [0u128; 4];
                        for (i, z) in v[m].iter_mut().enumerate() {
                            let drive = u[i];
                            let gate = (drive.abs() - 0.25).clamp(0., 1.);
                            *z = match m {
                                0 => 0.85 * *z + drive,
                                1 => gate.mul_add(drive - *z, *z),
                                2 => gate.mul_add(3. * drive - *z, *z),
                                _ => gate.mul_add(3. * drive.signum() - *z, *z),
                            };
                            if *z > 1. && (m < 4 || (m == 4 && gate > 0.) || (m == 5 && event)) {
                                mask[i / 128] |= 1u128 << (i % 128);
                                if m == 0 {
                                    *z -= 1.;
                                }
                            }
                        }
                        counts[m][0] += mask[0].count_ones() as u64;
                        counts[m][1] += mask.iter().map(|a| a.count_ones() as u64).sum::<u64>();
                        if t == 95 || t == 99 {
                            if t == 99 {
                                last[m] = mask;
                            }
                            let j = (t - 95) / 4;
                            if n % 2 == 0 {
                                prev[m][j] = mask;
                            } else {
                                distinct[m][0][j] += (mask[0] != prev[m][j][0]) as usize;
                                distinct[m][1][j] += (mask != prev[m][j]) as usize;
                            }
                        }
                    }
                }
                samples.push((last, q, y));
                n += 1;
            },
        )
        .unwrap();
        for (m, mode) in ["lif", "hold", "gain3", "sign3", "local", "event"]
            .iter()
            .enumerate()
        {
            for (i, width) in [128, 512].iter().enumerate() {
                let mut correct = [0; 2];
                let mut indices: Vec<_> = (0..n).collect();
                let mut seed = 1u32;
                for epoch in 0..if training { 8 } else { 1 } {
                    for j in (1..n).rev() {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        indices.swap(j, seed as usize % (j + 1));
                    }
                    for &index in &indices {
                        let (masks, q, y) = &samples[index];
                        let mut active = [0; 513];
                        let mut len = 1;
                        active[0] = 512;
                        for (b, &bits) in masks[m][..width / 128].iter().enumerate() {
                            let mut bits = bits;
                            while bits != 0 {
                                active[len] = 128 * b + bits.trailing_zeros() as usize;
                                len += 1;
                                bits &= bits - 1;
                            }
                        }
                        for (head, bank) in [0, 1 + q].iter().enumerate() {
                            let base = ((2 * m + i) * 5 + bank) * 513;
                            let mut l = [0f32; 4];
                            for &a in &active[..len] {
                                for c in 0..4 {
                                    l[c] += weights[base + a][c];
                                }
                            }
                            let best = (0..4).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap();
                            if !training {
                                correct[head] += (best == *y) as usize;
                                continue;
                            }
                            let top = l[best];
                            let mut sum = 0.;
                            for z in &mut l {
                                *z = (*z - top).exp();
                                sum += *z;
                            }
                            let rate = 0.25 / (len as f32).sqrt() / (1. + epoch as f32);
                            for c in 0..4 {
                                let delta = rate * ((c == *y) as u8 as f32 - l[c] / sum);
                                for &a in &active[..len] {
                                    weights[base + a][c] += delta;
                                }
                            }
                        }
                    }
                }
                if training {
                    continue;
                }
                println!(
                    "{split},{width},{mode},{},{},{},{:.6},{:.2},{:.2}",
                    n / 2,
                    distinct[m][i][0],
                    distinct[m][i][1],
                    counts[m][i] as f64 / (n * 100 * width) as f64,
                    100. * correct[0] as f64 / n as f64,
                    100. * correct[1] as f64 / n as f64
                );
            }
        }
    }
}
