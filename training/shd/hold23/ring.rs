//! FP32 CPU mechanism control: native-sized groups, one learned recurrent edge per cell.
#[allow(dead_code)]
mod events;
#[cfg(width32)]
const N: usize = 32;
#[cfg(width128)]
const N: usize = 128;
#[cfg(gru16)]
const N: usize = 16;
#[cfg(width4)]
const N: usize = 4;
#[cfg(width8)]
const N: usize = 8;
#[cfg(width16)]
const N: usize = 16;
#[cfg(not(any(width32, width128, gru16, width4, width8, width16)))]
const N: usize = 64;
fn source(j: usize) -> usize {
    let mask = N.min(32) - 1;
    (j & !mask) | ((j + 1) & mask)
}
const F: usize = 140;
const B: usize = N * F;
const R: usize = B + N;
const G: usize = R + N;
const H: usize = G + N;
const O: usize = H + N;
const GRU: bool = cfg!(gru16) || cfg!(gru32) || cfg!(microgru);
const P: usize = if GRU {
    3 * N * (F + N + 1) + 4 * N
} else {
    O + 4 * N
};
mod cap24;
mod dense;
mod online24;
type V = [f32; N];
struct Sample {
    frames: Vec<Vec<(usize, f32)>>,
    y: usize,
}
fn data(name: &str, n: usize, gap: usize) -> Vec<Sample> {
    let seed = name.bytes().fold(23u64, |a, b| a * 257 + b as u64);
    let mut d = Vec::new();
    events::generate(seed, n, 4, gap, true, std::io::sink(), |x, y| {
        let frames = x
            .chunks_exact(F)
            .map(|frame| {
                frame
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| **a != 0)
                    .map(|(i, a)| (i * N, *a as f32))
                    .collect()
            })
            .collect();
        d.push(Sample { frames, y });
    })
    .unwrap();
    d
}
fn random(r: &mut u32) -> f32 {
    *r = r.wrapping_mul(1664525).wrapping_add(1013904223);
    (*r >> 8) as f32 / 8388608. - 1.
}
fn init() -> Vec<f32> {
    if GRU {
        return dense::init();
    }
    let mut w = vec![0.; P];
    let mut r = 1;
    for x in &mut w[..B] {
        *x = random(&mut r) / (F as f32).sqrt();
    }
    for x in &mut w[R..G] {
        *x = random(&mut r) * 0.05;
    }
    w[G..H].fill(0.25);
    w[H..O].fill(1.);
    for x in &mut w[O..] {
        *x = random(&mut r) / (N as f32).sqrt();
    }
    w
}
#[derive(Clone, Copy, PartialEq)]
enum Ablate {
    None,
    NoRing,
    Clear,
    Readout,
}
fn sample(
    w: &[f32],
    s: &Sample,
    event: bool,
    ab: Ablate,
    grad: Option<&mut [f32]>,
) -> (bool, usize) {
    if GRU {
        return dense::sample(w, s, ab, grad);
    }
    if cfg!(skip) && ab != Ablate::Clear {
        let z = Sample {
            frames: s
                .frames
                .iter()
                .filter(|f| f.iter().any(|&(_, a)| a >= 3.))
                .cloned()
                .collect(),
            y: s.y,
        };
        return ring_sample(w, &z, event, ab, grad);
    }
    ring_sample(w, s, event, ab, grad)
}
fn ring_sample(
    w: &[f32],
    s: &Sample,
    event: bool,
    ab: Ablate,
    mut grad: Option<&mut [f32]>,
) -> (bool, usize) {
    let ticks = s.frames.len();
    let mut v = vec![[0.; N]; ticks + 1];
    let mut spike = vec![[0.; N]; ticks + 1];
    let mut drive = vec![[0.; N]; ticks];
    let mut emit = vec![false; ticks];
    let mut count = 0;
    for (t, frame) in s.frames.iter().enumerate() {
        if ab == Ablate::Clear && t == 96 {
            v[t].fill(0.);
            spike[t].fill(0.);
        }
        emit[t] = !event || frame.iter().any(|&(_, a)| a >= 3.);
        let u = &mut drive[t];
        u.copy_from_slice(&w[B..R]);
        for &(offset, a) in frame {
            for j in 0..N {
                u[j] += w[offset + j] * a;
            }
        }
        for j in 0..N {
            if ab != Ablate::NoRing {
                u[j] += w[R + j] * spike[t][source(j)];
            }
            let g = (u[j].abs() - w[G + j]).clamp(0., 1.);
            let z = v[t][j] + g * (3f32.copysign(u[j]) - v[t][j]);
            v[t + 1][j] = z;
            if emit[t] && z > w[H + j] {
                spike[t + 1][j] = 1.;
                count += 1;
            }
        }
    }
    let mut logits = [0f32; 4];
    for c in 0..4 {
        for j in 0..N {
            logits[c] += w[O + c * N + j] * spike[ticks][j];
        }
    }
    let best = (0..4)
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap();
    if let Some(dw) = grad.as_mut() {
        let top = logits[best];
        let mut sum = 0.;
        for l in &mut logits {
            *l = (*l - top).exp();
            sum += *l;
        }
        let mut ds: V = [0.; N];
        let mut dv: V = [0.; N];
        for c in 0..4 {
            let e = logits[c] / sum - (s.y == c) as u8 as f32;
            for j in 0..N {
                dw[O + c * N + j] += e * spike[ticks][j];
                ds[j] += e * w[O + c * N + j];
            }
        }
        if ab != Ablate::Readout {
            for t in (0..ticks).rev() {
                let mut du = [0.; N];
                let mut prev = [0.; N];
                for j in 0..N {
                    let delta = v[t + 1][j] - w[H + j];
                    let sp = if emit[t] {
                        ds[j] * (1. - delta.abs()).max(0.)
                    } else {
                        0.
                    };
                    dw[H + j] -= sp;
                    dv[j] += sp;
                    let u = drive[t][j];
                    let g = (u.abs() - w[G + j]).clamp(0., 1.);
                    if g > 0. && g < 1. {
                        let dg = dv[j] * (3f32.copysign(u) - v[t][j]);
                        dw[G + j] -= dg;
                        du[j] = dg * u.signum();
                        dw[B + j] += du[j];
                        dw[R + j] += du[j] * spike[t][source(j)];
                        prev[source(j)] = du[j] * w[R + j];
                    }
                    dv[j] *= 1. - g;
                }
                ds = prev;
                for &(offset, a) in &s.frames[t] {
                    for j in 0..N {
                        dw[offset + j] += a * du[j];
                    }
                }
            }
        }
    }
    (best == s.y, count)
}
fn evaluate(w: &[f32], d: &[Sample], ev: bool, ab: Ablate) -> (f32, f32) {
    let (mut ok, mut n) = (0, 0);
    for s in d {
        let (b, k) = sample(w, s, ev, ab, None);
        ok += b as usize;
        n += k;
    }
    (
        100. * ok as f32 / d.len() as f32,
        100. * n as f32 / (d.iter().map(|s| s.frames.len()).sum::<usize>() * N) as f32,
    )
}
fn train(d: &[Sample], ev: bool, ab: Ablate, tag: &str) -> Vec<f32> {
    let mut w = init();
    let mut best = w.clone();
    let mut score = -1.;
    let mut m = vec![0.; P];
    let mut v = vec![0.; P];
    let mut dw = vec![0.; P];
    let mut ids: Vec<_> = (0..5120).collect();
    let mut r = 1;
    let mut step = 0;
    for epoch in 1..=8 {
        for j in (1..ids.len()).rev() {
            random(&mut r);
            ids.swap(j, r as usize % (j + 1));
        }
        for batch in ids.chunks(16) {
            dw.fill(0.);
            for &i in batch {
                sample(&w, &d[i], ev, ab, Some(&mut dw));
            }
            step += 1;
            let rate = 0.001 * (1. - 0.999f32.powi(step)).sqrt() / (1. - 0.9f32.powi(step));
            for i in 0..P {
                let g = dw[i] / 16.;
                m[i] = 0.9 * m[i] + 0.1 * g;
                v[i] = 0.999 * v[i] + 0.001 * g * g;
                w[i] -= rate * m[i] / (v[i].sqrt() + 1e-8);
            }
            if !GRU {
                for x in &mut w[G..H] {
                    *x = x.clamp(0.02, 1.5);
                }
            }
        }
        let (acc, activity) = evaluate(&w, &d[5120..], ev, Ablate::None);
        println!("{tag},{epoch},validation,normal,{acc:.3},{activity:.3}");
        if acc > score {
            score = acc;
            best.clone_from(&w);
        }
    }
    best
}
fn load(tag: &str) -> Vec<f32> {
    let raw = std::fs::read(filename(tag)).unwrap();
    assert_eq!(raw.len(), P * 4);
    raw.chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect()
}
fn stress() {
    let mut rng = 23u32;
    let mut rows = Vec::new();
    // Pick one address per background before looking at the query. Exclude its queries
    // so the intervention never changes the ground truth of any evaluated case.
    for block in data("busy", 256, 60).chunks_exact(8) {
        random(&mut rng);
        let dest = (rng >> 30) as usize;
        let mut vals = [0; 12];
        for x in &mut vals {
            random(&mut rng);
            *x = (rng >> 30) as usize;
        }
        for (i, s) in block.iter().enumerate() {
            if i / 2 != dest {
                rows.push((
                    Sample {
                        frames: s.frames.clone(),
                        y: s.y,
                    },
                    dest,
                    vals,
                ));
            }
        }
    }
    let mut data: Vec<_> = rows
        .iter()
        .map(|(s, _, _)| Sample {
            frames: s.frames.clone(),
            y: s.y,
        })
        .collect();
    println!("writes,model,accuracy_pct,spike_pct");
    for k in 0..=12 {
        if k > 0 {
            for (s, (_, dest, vals)) in data.iter_mut().zip(&rows) {
                for frame in &mut s.frames[35 + (k - 1) * 5..39 + (k - 1) * 5] {
                    for j in 0..6 {
                        frame.push(((dest * 24 + vals[k - 1] * 6 + j) * N, 3.));
                    }
                }
            }
        }
        if [0, 1, 4, 8, 12].contains(&k) {
            for &(tag, event) in if GRU {
                &[("gru", false)][..]
            } else {
                &[("event", true), ("tonic", false), ("frozen", true)][..]
            } {
                let (a, b) = evaluate(&load(tag), &data, event, Ablate::None);
                println!("{k},{tag},{a:.3},{b:.3}");
            }
        }
    }
}
fn filename(tag: &str) -> String {
    if cfg!(skip) && !cfg!(replay) {
        return format!("skip{tag}{N}.f32le");
    }
    if N == 64 {
        format!("{tag}.f32le")
    } else {
        format!("{tag}{N}.f32le")
    }
}
fn delay() {
    let d = data("extra", 128, 60);
    let models = if GRU {
        vec![("gru", false, load("gru"))]
    } else if cfg!(skip) {
        vec![("event", true, load("event"))]
    } else {
        vec![
            ("event", true, load("event")),
            ("tonic", false, load("tonic")),
        ]
    };
    println!("width,model,extra_ticks,noise,accuracy_pct");
    for (ticks, noise) in [(0, 0), (100, 6), (1000, 6), (1000, 0)] {
        let mut correct = vec![0; models.len()];
        for (group, block) in d.chunks_exact(8).enumerate() {
            let mut rng = 123 + group as u32;
            let mut extra = Vec::new();
            for _ in 0..ticks {
                let mut x = [0u8; F];
                for _ in 0..noise {
                    random(&mut rng);
                    x[((rng as u64 * F as u64) >> 32) as usize] += 1;
                }
                extra.push(
                    x.iter()
                        .enumerate()
                        .filter(|(_, a)| **a != 0)
                        .map(|(i, a)| (i * N, *a as f32))
                        .collect::<Vec<_>>(),
                );
            }
            for s in block {
                let mut z = Sample {
                    frames: s.frames.clone(),
                    y: s.y,
                };
                z.frames.splice(96..96, extra.iter().cloned());
                for (i, (_, ev, w)) in models.iter().enumerate() {
                    correct[i] += sample(w, &z, *ev, Ablate::None, None).0 as usize;
                }
            }
        }
        for (i, (name, _, _)) in models.iter().enumerate() {
            println!(
                "{N},{name},{ticks},{noise},{:.3}",
                100. * correct[i] as f32 / d.len() as f32
            );
        }
    }
}
fn main() {
    if std::env::args().any(|a| a == "--capacity") {
        return cap24::run();
    }
    if std::env::args().any(|a| a == "--online") {
        return online24::run();
    }
    if std::env::args().any(|a| a == "--delay") {
        return delay();
    }
    if std::env::args().any(|a| a == "--stress") {
        return stress();
    }
    let d = data("train", 768, 0);
    let tests = [
        ("short", data("short", 128, 2)),
        ("mid", data("mid", 128, 30)),
        ("long", data("long", 128, 60)),
    ];
    println!("model,epoch,split,ablation,accuracy_pct,spike_pct");
    for &(tag, ev, mode) in if GRU {
        &[("gru", false, Ablate::None)][..]
    } else if cfg!(skip) {
        &[("event", true, Ablate::None)][..]
    } else {
        &[
            ("event", true, Ablate::None),
            ("tonic", false, Ablate::None),
            ("frozen", true, Ablate::Readout),
        ][..]
    } {
        let w = train(&d, ev, mode, tag);
        std::fs::write(
            filename(tag),
            w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        )
        .unwrap();
        for (split, panel) in &tests {
            for (ab, name) in [
                (Ablate::None, "normal"),
                (Ablate::NoRing, "no_edges"),
                (Ablate::Clear, "clear_before_query"),
            ] {
                if cfg!(skip) && ab == Ablate::Clear && !GRU {
                    continue;
                }
                let (a, b) = evaluate(&w, panel, ev, ab);
                println!("{tag},best,{split},{name},{a:.3},{b:.3}");
            }
        }
    }
}
