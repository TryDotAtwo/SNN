//! rustc --edition=2021 -O training/beam/cube_response_curve.rs
//! ./cube_response_curve calibration.bin curves.bin
//! Input rows are [998 f32 projections][998 u32 early counts][998 u32 late counts].
//! Output is [998 f32 minima][998 f32 inverse steps][998 x 64 float2 counts].
use std::{env, fs, io, path::PathBuf};

const R: usize = 998;
const N: usize = 64;
const ROW: usize = 3 * R * 4;
const SMOOTH: f64 = 0.5;

fn projection(row: &[u8], r: usize) -> f32 {
    f32::from_le_bytes(row[4 * r..4 * r + 4].try_into().unwrap())
}

fn counts(row: &[u8], r: usize) -> [f64; 2] {
    std::array::from_fn(|window| {
        let offset = 4 * ((window + 1) * R + r);
        u32::from_le_bytes(row[offset..offset + 4].try_into().unwrap()) as f64
    })
}

#[derive(Clone, Copy, Default)]
struct Node {
    diag: f64,
    upper: f64,
    rhs: [f64; 2],
}

// Fit what the device interpolates: each observation has weights 1-t and t
// on adjacent knots. Both count windows share a tridiagonal normal matrix.
// A small penalty on squared first differences fills empty intervals linearly,
// extends unsupported tails flat and stabilizes sparsely observed knots.
fn solve(nodes: &mut [Node; N], peak: [f64; 2]) -> [[f32; 2]; N] {
    for i in 0..N - 1 {
        nodes[i].diag += SMOOTH;
        nodes[i + 1].diag += SMOOTH;
        nodes[i].upper -= SMOOTH;
    }
    for i in 1..N {
        let prev = nodes[i - 1];
        let factor = prev.upper / prev.diag;
        nodes[i].diag -= factor * prev.upper;
        for w in 0..2 {
            nodes[i].rhs[w] -= factor * prev.rhs[w];
        }
    }
    let mut next = [0.; 2];
    let mut out = [[0.; 2]; N];
    for i in (0..N).rev() {
        let node = nodes[i];
        for w in 0..2 {
            next[w] = (node.rhs[w] - node.upper * next[w]) / node.diag;
            out[i][w] = next[w].clamp(0., peak[w]) as f32;
        }
    }
    out
}

fn main() -> io::Result<()> {
    let args: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [input, output] = args.as_slice() else {
        return Err(io::Error::other("usage: cube_response_curve INPUT.bin OUTPUT.bin"));
    };
    let data = fs::read(input)?;
    if data.is_empty() || data.len() % ROW != 0 {
        return Err(io::Error::other("expected complete 11976-byte calibration rows"));
    }
    let rows = data.len() / ROW;
    let mut mean = [0.; R];
    let mut m2 = [0.; R];
    for (s, row) in data.chunks_exact(ROW).enumerate() {
        for r in 0..R {
            let x = f64::from(projection(row, r));
            if !x.is_finite() {
                return Err(io::Error::other(format!("non-finite projection at row {s}, ROI {r}")));
            }
            let delta = x - mean[r];
            mean[r] += delta / (s + 1) as f64;
            m2[r] += delta * (x - mean[r]);
        }
    }
    let mut xmin = [0f32; R];
    let mut inv = [0f32; R];
    let mut constant = 0;
    for r in 0..R {
        let sigma = (m2[r] / rows as f64).sqrt();
        if sigma == 0. {
            constant += 1;
            xmin[r] = mean[r] as f32;
            inv[r] = 1.;
        } else {
            xmin[r] = (mean[r] - 4. * sigma) as f32;
            inv[r] = ((N - 1) as f64 / (8. * sigma)) as f32;
        }
    }
    let mut fit = vec![[Node::default(); N]; R];
    let mut sums = vec![[0f64; 2]; R];
    let mut cov = vec![[0f64; 2]; R];
    let mut peak = [[0f64; 2]; R];
    let mut clipped = 0usize;
    for row in data.chunks_exact(ROW) {
        for r in 0..R {
            // Match the f32 lookup at inference, including the last endpoint.
            let x = (projection(row, r) - xmin[r]) * inv[r];
            let u = x.clamp(0., (N - 1) as f32);
            clipped += usize::from(x != u);
            let i = (u as usize).min(N - 2);
            let t = f64::from(u) - i as f64;
            let y = counts(row, r);
            let nodes = &mut fit[r];
            nodes[i].diag += (1. - t).powi(2);
            nodes[i].upper += (1. - t) * t;
            nodes[i + 1].diag += t * t;
            for w in 0..2 {
                sums[r][w] += y[w];
                cov[r][w] += y[w] * (f64::from(projection(row, r)) - mean[r]);
                nodes[i].rhs[w] += (1. - t) * y[w];
                nodes[i + 1].rhs[w] += t * y[w];
                peak[r][w] = peak[r][w].max(y[w]);
            }
        }
    }
    let mut bytes = Vec::with_capacity(4 * R * (2 + 2 * N));
    for x in xmin.into_iter().chain(inv) {
        bytes.extend(x.to_le_bytes());
    }
    let mut unsupported = 0;
    for (r, nodes) in fit.iter_mut().enumerate() {
        unsupported += nodes.iter().filter(|n| n.diag == 0.).count();
        for pair in solve(nodes, peak[r]) {
            for y in pair {
                bytes.extend(y.to_le_bytes());
            }
        }
    }
    fs::write(output, &bytes)?;
    // Same interpolation and count clipping on the device, but use an affine
    // least-squares response per region/window instead of learning its shape.
    if let Some(linear) = env::var_os("CUBE_LINEAR_TABLE") {
        let mut b = bytes[..8*R].to_vec();
        for r in 0..R {
            for i in 0..N {
                let dx = f64::from(xmin[r]) + i as f64/f64::from(inv[r]) - mean[r];
                for w in 0..2 {
                    let slope = if m2[r] > 0. { cov[r][w]/m2[r] } else { 0. };
                    let y = sums[r][w]/rows as f64 + slope*dx;
                    b.extend((y as f32).to_le_bytes());
                }
            }
        }
        fs::write(linear, b)?;
    }
    println!(
        "rows={rows} regions={R} nodes={N} constant_regions={constant} clipped={clipped}/{} unsupported_knots={unsupported}/{} smooth={SMOOTH} bytes={} output={}",
        rows * R, R * N, bytes.len(), output.display()
    );
    Ok(())
}
