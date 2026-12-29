//! Build frozen event gates from a dense PUREC001 checkpoint, without samples.
//! rustc --edition=2021 -O training/beam/cube_gate_energy.rs
//! ./cube_gate_energy [final.io] [output_directory]
use std::{env, fs, io, path::PathBuf};

const CHECKPOINT: &str = "results/beam/cube3/segments25/mixed/out/mixed/final.io";
const DIRECTORY: &str = "results/beam/cube3/route25/energy";
const R: usize = 998;
const B: usize = 46;
const COLORS: usize = 6;
const FEATURES: usize = 48 * COLORS;
const HEADS: usize = 18 + 1;
const READOUT: usize = (FEATURES + 1) * R; // input matrix and its bias

fn main() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let input = args
        .next()
        .map_or_else(|| PathBuf::from(CHECKPOINT), PathBuf::from);
    let dir = args
        .next()
        .map_or_else(|| PathBuf::from(DIRECTORY), PathBuf::from);
    let data = fs::read(input)?;
    assert_eq!(data.len(), 8 + 4 * (READOUT + HEADS * (2 * R + 1)));
    assert_eq!(&data[..8], b"PUREC001");
    let w: Vec<_> = data[8..]
        .chunks_exact(4)
        .map(|v| f64::from(f32::from_le_bytes(v.try_into().unwrap())))
        .collect();
    assert!(w.iter().all(|x| x.is_finite()));

    // repack_desktop in region_matched.hpp uses these exact ROI intervals.
    // Each event row is in physical CTA order. Router::top ranks the summed
    // scores in descending order for the requested budget.
    let mut score = vec![0.; FEATURES * B];
    let mut prior = [0.; B];
    for b in 0..B {
        for r in b * R / B..(b + 1) * R / B {
            let gain = (0..2 * HEADS)
                .map(|j| w[READOUT + j * R + r].powi(2))
                .sum::<f64>()
                .sqrt();
            for start in (0..FEATURES).step_by(COLORS) {
                let colors = start..start + COLORS;
                let mean = colors.clone().map(|i| w[i * R + r]).sum::<f64>() / COLORS as f64;
                for i in colors {
                    score[i * B + b] += gain * (w[i * R + r] - mean).powi(2);
                }
            }
        }
        prior[b] = score[b..].iter().step_by(B).sum::<f64>() / FEATURES as f64;
    }

    fs::create_dir_all(&dir)?;
    for k in [32u32, 23, 12, 8, 4] {
        let n = 2 * FEATURES * B;
        let mut bytes = Vec::with_capacity(12 + 4 * (n + B));
        for field in [0x31525443u32, k, n as u32] {
            bytes.extend(field.to_le_bytes());
        }
        // Router::Input indexes old colors in bank 0 and new colors in bank 1.
        // The static policy ranks the trailing B entries independently.
        for &x in score.iter().chain(&score).chain(&prior) {
            bytes.extend((x as f32).to_le_bytes());
        }
        let path = dir.join(format!("energy{k}.gate"));
        fs::write(&path, &bytes)?;
        println!("{} K={k} weights={n} bytes={}", path.display(), bytes.len());
    }
    Ok(())
}
