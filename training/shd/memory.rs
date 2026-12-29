//! Synthetic 100-tick event tests. The same independent noise, cue, values
//! and label are used for the short- and long-delay counterfactuals.
use std::{
    env, fs,
    io::{BufWriter, Write},
};
const T: usize = 100;
const F: usize = 140;
struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}
fn sample(kind: &str, lag: usize, y: usize, r: &mut Rng) -> Vec<u8> {
    let mut x = vec![0u8; T * F];
    for tick in 0..T {
        for _ in 0..6 {
            x[tick * F + r.draw(F)] += 1;
        }
    }
    let mut fire = |t, p, v| {
        x[t * F + p] += v;
    };
    match kind {
        "memcue" => {
            // Each address holds one distinct value. Only the late query selects the target.
            let q = r.draw(4);
            let mut values = [0, 1, 2, 3];
            for i in (1..4).rev() {
                values.swap(i, r.draw(i + 1));
            }
            let j = values.iter().position(|&v| v == y).unwrap();
            values.swap(j, q);
            let near = r.draw(2) == 0;
            let delay = if lag > 0 {
                lag
            } else if near {
                10
            } else {
                70
            };
            let end = 86 + r.draw(5);
            for dt in 0..6 {
                for (a, &v) in values.iter().enumerate() {
                    for k in 0..6 {
                        fire(end - delay + dt, 6 * (a * 4 + v) + k, 5u8);
                    }
                }
                for k in 0..10 {
                    fire(end + dt, 96 + q * 10 + k, 5u8);
                }
            }
        }
        "memmotion" => {
            // 10 x 10 event sensor. The counts in one traversal are invariant to reversal.
            let a = r.draw(10);
            let b = r.draw(10);
            let start = 4 + r.draw(23);
            let speed = 4 + r.draw(4);
            for i in 0..10 {
                let u = (a + if y % 2 == 0 { i } else { 10 - i }) % 10;
                for k in 0..5 {
                    let v = (b + k) % 10;
                    let site = if y < 2 { u + 10 * v } else { v + 10 * u };
                    for dt in 0..3 {
                        fire(start + i * speed + dt, site, 5u8);
                    }
                }
            }
        }
        "memphase" => {
            // Same pulse and distractors, target = arrival quarter of the time window.
            let t = y * 25 + 2 + r.draw(17);
            let start = r.draw(F);
            for dt in 0..5 {
                for j in 0..24 {
                    fire(t + dt, (start + j) % F, 5u8);
                }
            }
        }
        _ => panic!("unknown benchmark"),
    }
    x
}
fn main() {
    let task = env::args().nth(1).unwrap();
    fs::create_dir_all("data").unwrap();
    for (name, n, lag) in [
        ("train", 2560, 0),
        ("test", 1024, 0),
        ("near", 1024, 10),
        ("far", 1024, 70),
    ] {
        if lag > 0 && task != "memcue" {
            continue;
        }
        let mut rng = Rng(if name == "train" {
            1
        } else {
            0xc8e82059a7db415d
        });
        let mut f = BufWriter::new(fs::File::create(format!("data/{name}.bin")).unwrap());
        f.write_all(b"SHDBIN01").unwrap();
        for a in [n, T, F, 4] {
            f.write_all(&(a as u32).to_le_bytes()).unwrap();
        }
        let mut labels = (0..n).map(|i| (i % 4) as u8).collect::<Vec<_>>();
        for i in (1..n).rev() {
            labels.swap(i, rng.draw(i + 1));
        }
        f.write_all(&labels).unwrap();
        for y in labels {
            f.write_all(&sample(&task, lag, y as usize, &mut rng))
                .unwrap();
        }
    }
}
