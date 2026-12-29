//! Random-access recall. Episodes, including all counterfactuals, stay in one split.
use std::io::{self, BufWriter, Write};
const T: usize = 100;
const F: usize = 140;
struct R(u64);
impl R {
    fn draw(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}
// Raw input only. No tick indices or write metadata are passed to this control.
fn direct(x: &[u8], k: usize) -> usize {
    let mut mem = [4; 4];
    for frame in x.chunks_exact(F) {
        for key in 0..k {
            for value in 0..4 {
                let start = 24 * key + 6 * value;
                if frame[start..start + 6].iter().all(|&z| z >= 3) {
                    mem[key] = value;
                }
            }
            let start = 96 + key * 8;
            if frame[start..start + 8].iter().all(|&z| z >= 3) {
                return mem[key];
            }
        }
    }
    4
}
pub fn generate(
    seed: u64,
    episodes: usize,
    k: usize,
    gap: usize,
    check: bool,
    mut out: impl Write,
    mut observe: impl FnMut(&[u8], usize),
) -> io::Result<()> {
    let mut rng = R(seed);
    let mut labels = Vec::new();
    let mut data = Vec::new();
    for _ in 0..episodes {
        let mut base = [0u8; F * T];
        for t in 0..T {
            for _ in 0..6 {
                base[t * F + rng.draw(F)] += 1;
            }
        }
        let mut last = [(0, 0, 0, 0); 4];
        for key in 0..k {
            let pause = if gap == 0 { 2 + rng.draw(57) } else { gap };
            let mut t = 92 - pause - rng.draw(6);
            let a = rng.draw(4);
            let b = (a + 1 + rng.draw(3)) % 4;
            let prev = t - 5 - rng.draw(5);
            last[key] = (t, prev, a, b);
            t = prev;
            for _ in 0..rng.draw(5) {
                if t < 5 {
                    break;
                }
                t -= 5 + rng.draw((t - 4).min(6));
                let offset = key * 24 + rng.draw(4) * 6;
                for j in t..t + 4 {
                    for i in 0..6 {
                        base[j * F + offset + i] += 3;
                    }
                }
            }
            for (time, val) in [(last[key].0, a), (prev, b)] {
                for j in time..time + 4 {
                    for i in 0..6 {
                        base[j * F + key * 24 + val * 6 + i] += 3;
                    }
                }
            }
        }
        // Query every key of exactly the same stream, then swap only that key's last two values.
        for q in 0..k {
            let (late, early, a, b) = last[q];
            let mut x = base;
            for j in 96..T {
                for i in 0..8 {
                    x[j * F + 96 + 8 * q + i] += 3;
                }
            }
            for label in [a, b] {
                assert_eq!(direct(&x, k), label);
                observe(&x, label);
                labels.push(label as u8);
                if !check {
                    data.extend_from_slice(&x);
                }
                if label == a {
                    for (t, from, to) in [(late, a, b), (early, b, a)] {
                        for j in t..t + 4 {
                            for i in 0..6 {
                                x[j * F + 24 * q + from * 6 + i] -= 3;
                                x[j * F + 24 * q + to * 6 + i] += 3;
                            }
                        }
                    }
                }
            }
        }
    }
    if check {
        eprintln!("direct correct {}/{}", labels.len(), episodes * 2 * k);
        return Ok(());
    }
    out.write_all(b"SHDBIN01")?;
    for n in [labels.len(), T, F, 4] {
        out.write_all(&(n as u32).to_le_bytes())?;
    }
    out.write_all(&labels)?;
    out.write_all(&data)?;
    out.flush()
}
fn main() -> io::Result<()> {
    let check = std::env::args().any(|a| a == "--check");
    if !check {
        std::fs::create_dir_all("hold23")?;
    }
    for (split, n, k, gap) in [
        ("train", 768, 4, 0),
        ("short", 128, 4, 2),
        ("mid", 128, 4, 30),
        ("long", 128, 4, 60),
        ("one", 512, 1, 60),
        ("two", 256, 2, 60),
    ] {
        let seed = split.bytes().fold(23u64, |a, b| a * 257 + b as u64);
        if check {
            print!("{split} ");
            generate(seed, n, k, gap, true, io::sink(), |_, _| {})?;
        } else {
            generate(
                seed,
                n,
                k,
                gap,
                false,
                BufWriter::new(std::fs::File::create(format!("hold23/{split}.bin"))?),
                |_, _| {},
            )?;
        }
    }
    Ok(())
}
