//! Hard synapses from a frozen learned softmax. No board, move table or labels.
use std::{env, fs};
const N: usize = 48;
const M: usize = 18;

// Hungarian algorithm, rows = recipients, columns = sources.
// Minimize -sum log p. Column 0 starts each augmenting path.
fn assign(w: &[f32]) -> [usize; N] {
    let mut u = [0.; N + 1];
    let mut v = [0.; N + 1];
    let mut owner = [0; N + 1];
    let mut via = [0; N + 1];
    for row in 1..=N {
        owner[0] = row;
        let mut j = 0;
        let mut slack = [f64::INFINITY; N + 1];
        let mut seen = [false; N + 1];
        loop {
            seen[j] = true;
            let i = owner[j];
            let mut next = 0;
            for col in 1..=N {
                if seen[col] {
                    continue;
                }
                let p = f64::from(w[(i - 1) * N + col - 1]);
                let cost = -p.max(f64::MIN_POSITIVE).ln() - u[i] - v[col];
                if cost < slack[col] {
                    slack[col] = cost;
                    via[col] = j;
                }
                if slack[col] < slack[next] {
                    next = col;
                }
            }
            let change = slack[next];
            for col in 0..=N {
                if seen[col] {
                    u[owner[col]] += change;
                    v[col] -= change;
                } else {
                    slack[col] -= change;
                }
            }
            j = next;
            if owner[j] == 0 {
                break;
            }
        }
        while j != 0 {
            owner[j] = owner[via[j]];
            j = via[j];
        }
    }
    let mut result = [0; N];
    for col in 1..=N {
        result[owner[col] - 1] = col - 1;
    }
    result
}

fn main() -> std::io::Result<()> {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(), 4, "project WEIGHTS TOP1 PERMUTATION");
    let w = fs::read(&args[1])?;
    assert_eq!(w.len(), M * N * N * 4);
    let weights: Vec<_> = w
        .chunks_exact(4)
        .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
        .collect();
    assert!(weights.iter().all(|p| p.is_finite() && *p >= 0.));
    let mut top = vec![0f32; weights.len()];
    let mut perm = top.clone();
    let mut changed = 0;
    for (a, bank) in weights.chunks_exact(N * N).enumerate() {
        let sources = assign(bank);
        for (i, row) in bank.chunks_exact(N).enumerate() {
            let best = (0..N).max_by(|&i, &j| row[i].total_cmp(&row[j])).unwrap();
            let index = a * N * N + i * N;
            top[index + best] = 1.;
            perm[index + sources[i]] = 1.;
            changed += usize::from(sources[i] != best);
        }
    }
    println!("rows={} changed_by_matching={changed}", M * N);
    for (dst, data) in args[2..].iter().zip([top, perm]) {
        let bytes: Vec<_> = data.into_iter().flat_map(f32::to_le_bytes).collect();
        fs::write(dst, bytes)?;
    }
    Ok(())
}
