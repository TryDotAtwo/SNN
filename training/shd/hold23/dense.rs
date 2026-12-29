//! Dense GRU, reset applied after recurrent projection, retention bias 3.
use super::{random, Ablate, Sample, F, N};
const D: usize = 3 * N;
const B: usize = F * D;
const R: usize = B + D;
const O: usize = R + N * D;
pub(super) fn init() -> Vec<f32> {
    let mut w = vec![0.; O + 4 * N];
    let mut r = 1;
    for x in &mut w[..B] {
        *x = random(&mut r) / (F as f32).sqrt();
    }
    w[B..B + N].fill(3.);
    for x in &mut w[R..] {
        *x = random(&mut r) / (N as f32).sqrt();
    }
    w
}
pub(super) fn sample(w: &[f32], s: &Sample, ab: Ablate, grad: Option<&mut [f32]>) -> (bool, usize) {
    let ticks = s.frames.len();
    let mut h = vec![[0.; N]; ticks + 1];
    let mut gate = vec![[0.; D]; ticks];
    let mut candidate = vec![[0.; N]; ticks];
    for (t, frame) in s.frames.iter().enumerate() {
        if ab == Ablate::Clear && t == 96 {
            h[t].fill(0.);
        }
        if cfg!(skip) && !frame.iter().any(|&(_, a)| a >= 3.) {
            h[t + 1] = h[t];
            continue;
        }
        let a = &mut gate[t];
        a.copy_from_slice(&w[B..R]);
        for &(i, x) in frame {
            for j in 0..D {
                a[j] += x * w[i * 3 + j];
            }
        }
        let mut u = [0.; D];
        if ab != Ablate::NoRing {
            for i in 0..N {
                for j in 0..D {
                    u[j] += h[t][i] * w[R + i * D + j];
                }
            }
        }
        for j in 0..2 * N {
            a[j] = 1. / (1. + (-a[j] - u[j]).exp());
        }
        for j in 0..N {
            candidate[t][j] = u[2 * N + j];
            a[2 * N + j] = (a[2 * N + j] + u[2 * N + j] * a[N + j]).tanh();
            h[t + 1][j] = a[j] * h[t][j] + (1. - a[j]) * a[2 * N + j];
        }
    }
    let mut logits = [0f32; 4];
    for c in 0..4 {
        for j in 0..N {
            logits[c] += w[O + c * N + j] * h[ticks][j];
        }
    }
    let best = (0..4)
        .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
        .unwrap();
    if let Some(dw) = grad {
        let top = logits[best];
        let mut sum = 0.;
        for a in &mut logits {
            *a = (*a - top).exp();
            sum += *a;
        }
        let mut dh = [0.; N];
        for c in 0..4 {
            let e = logits[c] / sum - (s.y == c) as u8 as f32;
            for j in 0..N {
                dw[O + c * N + j] += e * h[ticks][j];
                dh[j] += e * w[O + c * N + j];
            }
        }
        for t in (0..ticks).rev() {
            if cfg!(skip) && !s.frames[t].iter().any(|&(_, a)| a >= 3.) {
                continue;
            }
            let mut da = [0.; D];
            let a = &gate[t];
            for j in 0..N {
                let (z, r, v) = (a[j], a[N + j], a[2 * N + j]);
                da[j] = dh[j] * (h[t][j] - v) * z * (1. - z);
                da[2 * N + j] = dh[j] * (1. - z) * (1. - v * v);
                da[N + j] = da[2 * N + j] * candidate[t][j] * r * (1. - r);
                dh[j] *= z;
            }
            for j in 0..D {
                dw[B + j] += da[j];
            }
            for &(i, x) in &s.frames[t] {
                for j in 0..D {
                    dw[i * 3 + j] += x * da[j];
                }
            }
            for j in 0..N {
                da[2 * N + j] *= a[N + j];
            }
            for i in 0..N {
                for j in 0..D {
                    dw[R + i * D + j] += h[t][i] * da[j];
                    dh[i] += w[R + i * D + j] * da[j];
                }
            }
        }
    }
    (best == s.y, 0)
}
