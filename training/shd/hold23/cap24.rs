//! Four possible values per address. The query is chosen after the stream is generated.
use super::{sample, train, Ablate, Sample, GRU, N};
pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn n(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((v ^ (v >> 31)) % n as u64) as usize
    }
}
fn pair(r: &mut Rng, k: usize, local: usize, extra: usize) -> [Sample; 2] {
    let mut events = Vec::new();
    let mut amps = Vec::new();
    for key in 0..k {
        amps.push((7 + r.n(5)) as f32);
        for _ in 0..2 + r.n(3) + extra {
            events.push((key, r.n(4)));
        }
    }
    for j in (1..events.len()).rev() {
        events.swap(j, r.n(j + 1));
    }
    let mut last = vec![usize::MAX; k];
    let mut prev = last.clone();
    for (j, &(key, _)) in events.iter().enumerate() {
        prev[key] = last[key];
        last[key] = j;
    }
    for key in 0..k {
        let v = events[last[key]].1;
        events[prev[key]].1 = (v + 1 + r.n(3)) % 4;
    }
    let q = r.n(k);
    let qa = (7 + r.n(5)) as f32;
    let mut make = || {
        // Updates in other banks cannot influence the final sample, including its gradients.
        // Keep their clocks independent. This is a functional evaluation, not a timed implementation.
        let mut frames = Vec::new();
        let mut direct = vec![4; k];
        for &(key, val) in &events {
            direct[key] = val;
            if key / local == q / local {
                frames.push(vec![((key % local * 5 + val) * N, amps[key])]);
            }
        }
        frames.push(vec![((q % local * 5 + 4) * N, qa)]);
        let y = direct[q];
        events.swap(last[q], prev[q]);
        Sample { frames, y }
    };
    [make(), make()]
}
fn panel(seed: u64, n: usize, k: usize, local: usize, extra: usize) -> Vec<Sample> {
    let mut r = Rng(seed);
    (0..n / 2)
        .flat_map(|_| pair(&mut r, k, local, extra))
        .collect()
}
pub(super) fn run() {
    let arch = if GRU { "gru" } else { "snn" };
    let keys: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|s| s.parse().ok())
        .collect();
    for local in if keys.is_empty() {
        vec![1, 4, 8, 16]
    } else {
        keys
    } {
        let tag = format!("cap24-{arch}{N}-k{local}");
        let w = if std::env::args().any(|a| a == "--eval") {
            std::fs::read(format!("{tag}.f32le"))
                .unwrap()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                .collect()
        } else {
            let d = panel(24001, 6144, local, local, 0);
            let w = train(&d, true, Ablate::None, &tag);
            std::fs::write(
                format!("{tag}.f32le"),
                w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
            )
            .unwrap();
            w
        };
        if local != 16 {
            report(&tag, &w, local, local, 0);
        }
        report(&tag, &w, 16, local, 0);
        report(&tag, &w, 16, local, 4);
    }
}
fn report(tag: &str, w: &[f32], k: usize, local: usize, extra: usize) {
    let d = panel(24100 + k as u64 + extra as u64, 2048, k, local, extra);
    let mut correct = 0;
    let mut both = 0;
    let mut spikes = 0;
    let mut ticks = 0;
    for pair in d.chunks_exact(2) {
        let mut pass = true;
        for s in pair {
            let (ok, n) = sample(w, s, true, Ablate::None, None);
            correct += ok as usize;
            pass &= ok;
            spikes += n;
            ticks += s.frames.len();
        }
        both += pass as usize;
    }
    println!(
        "test,{tag},{k},{extra},{},{},{:.3},{:.3},{:.3}",
        N * k / local,
        super::P,
        100. * correct as f32 / d.len() as f32,
        200. * both as f32 / d.len() as f32,
        100. * spikes as f32 / (ticks * N) as f32
    );
}
