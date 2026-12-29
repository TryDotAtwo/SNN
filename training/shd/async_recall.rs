//! SHDBIN01. Four counterfactuals per episode share background, schedule and query.
//! The last two values of the queried key swap order within each pair.
use std::io::{self, BufWriter, Write};
const F: usize = 140;
const T: usize = 100;
struct R(u64);
impl R {
    fn n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) % n as u64) as usize
    }
}
fn generate(
    seed: u64,
    groups: usize,
    keys: usize,
    delay: usize,
    noise: usize,
    mut out: impl Write,
) -> io::Result<()> {
    let mut g = R(seed);
    let mut labels = Vec::new();
    let mut data = Vec::new();
    for _ in 0..groups {
        let k = if keys == 0 { 1 << g.n(3) } else { keys };
        let q = g.n(k);
        let mut base = [0u8; T * F];
        for t in 0..T {
            for _ in 0..noise {
                base[t * F + g.n(F)] += 1;
            }
        }
        for t in 96..T {
            for i in 0..8 {
                base[t * F + 96 + 8 * q + i] += 3;
            }
        }
        let mut writes = Vec::new();
        for key in 0..k {
            let count = 2 + g.n(5);
            let mut t = 92
                - if key == q && delay > 0 {
                    delay
                } else {
                    1 + g.n(60)
                };
            let mut choices = [0, 1, 2, 3];
            for i in 1..4 {
                choices.swap(i, g.n(i + 1));
            }
            for i in 0..count {
                let v = if i == 0 {
                    choices[0]
                } else if i == 1 {
                    choices[1]
                } else {
                    g.n(4)
                };
                writes.push((key, i, t, v, choices));
                if i + 1 < count {
                    t -= 5 + g.n(1 + (t - 5 * (count - i - 1)).min(5));
                }
            }
        }
        let mut hist = [0u32; F];
        for variant in 0..4 {
            let mut x = base;
            let mut y = 0;
            for &(key, i, t, v, c) in &writes {
                let val = if key == q && i < 2 { c[variant ^ i] } else { v };
                if key == q && i == 0 {
                    y = val;
                }
                for j in t..t + 4 {
                    for a in 0..6 {
                        x[j * F + key * 24 + val * 6 + a] += 3;
                    }
                }
            }
            let mut h = [0u32; F];
            for (j, &v) in x.iter().enumerate() {
                h[j % F] += v as u32;
            }
            if variant % 2 == 0 {
                hist = h;
            } else {
                assert_eq!(hist, h);
            }
            labels.push(y as u8);
            data.extend_from_slice(&x);
        }
    }
    out.write_all(b"SHDBIN01")?;
    for n in [groups * 4, T, F, 4] {
        out.write_all(&(n as u32).to_le_bytes())?;
    }
    out.write_all(&labels)?;
    out.write_all(&data)
}
fn main() -> io::Result<()> {
    if std::env::args().any(|a| a == "--check") {
        return generate(701, 32, 0, 0, 6, io::sink());
    }
    std::fs::create_dir_all("data")?;
    let file = |s: &str| std::fs::File::create(format!("data/{s}.bin")).map(BufWriter::new);
    generate(701, 1280, 0, 0, 6, file("train")?)?;
    for k in [1, 2, 4] {
        for d in [4, 32, 60] {
            generate(800 + k as u64, 256, k, d, 6, file(&format!("k{k}d{d}"))?)?;
        }
    }
    Ok(())
}
