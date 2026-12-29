// Standalone CPU experiment. Compile after the original temporal_transformer.rs
// in one translation unit to access the exact encoder tape without changing it.
// From the repository root in PowerShell
// Get-Content training/beam/temporal_transformer.rs,results/beam/topspin8/encoder_diagnostic/probe.rs | rustc -Awarnings --edition 2021 -O - -o .vast-next/encoder_probe.exe
// No arguments trains the mean-token control, --frozen compares frozen encoders,
// --selected evaluates the validation-selected probe, --export writes its head.
#[path = "training/beam/cayley_training_data.rs"]
mod cayley_training_data;
#[path = "training/beam/puzzle.rs"]
mod puzzle;
#[path = "training/beam/random_walk_data.rs"]
mod random_walk_data;
#[path = "training/beam/witness_paths.rs"]
mod witness_paths;

use puzzle::{Beam, Distances, Split, State};
use std::collections::{HashMap, HashSet};

fn predict(net: &Transformer, board: &State, pool: bool) -> Forward {
    let mut input = net.encode_baseline(board);
    if pool {
        // Single mean token. Tape::backward spreads its adjoint to all positions.
        input.states = Arc::get_mut(&mut input.tape).unwrap().mean(input.states);
    }
    net.baseline(&input)
}

fn validate(roots: &[puzzle::Puzzle], score: impl Fn(&State) -> [f32; 3]) -> (usize, usize, usize) {
    let (mut solved, mut optimal, mut excess) = (0, 0, 0);
    for task in roots {
        let mut beam = Beam::with_history(task.state, 8, 128, 2);
        while let Some(layer) = beam.next_layer() {
            let mut scores = Vec::with_capacity(layer.len());
            for family in layer.chunks_exact(3) {
                scores.extend(score(&family[0].parent));
            }
            beam.apply_scores(&scores);
        }
        if let Some(path) = &beam.result().path {
            assert_eq!(
                path.iter().copied().fold(task.state, puzzle::apply_move),
                puzzle::GOAL
            );
            solved += 1;
            optimal += usize::from(path.len() == task.distance as usize);
            excess += path.len() - task.distance as usize;
        }
    }
    (solved, optimal, excess)
}

fn features(net: &Transformer, state: &State, mean: bool) -> Vec<f64> {
    let encoded = net.encode_baseline(state);
    let rows = &encoded.tape.0[encoded.states].value;
    let mut x = if mean {
        let mut pooled = vec![0.0f32; net.width];
        for row in rows.chunks_exact(net.width) {
            add_scaled(&mut pooled, row, 1.0 / 8.0);
        }
        pooled.into_iter().map(f64::from).collect::<Vec<_>>()
    } else {
        rows.iter().copied().map(f64::from).collect()
    };
    x.push(1.0);
    x
}

// Least squares with a unit ridge penalty, leaving the intercept unpenalized.
fn fit_probe(net: &Transformer, examples: &[(State, [f32; 3])], mean: bool) -> Vec<[f64; 3]> {
    let n = features(net, &examples[0].0, mean).len();
    let mut gram = vec![vec![0.0f64; n]; n];
    let mut rhs = vec![[0.0f64; 3]; n];
    for (board, targets) in examples {
        let x = features(net, board, mean);
        for (i, &xi) in x.iter().enumerate() {
            for (cell, &xj) in gram[i][..=i].iter_mut().zip(&x) {
                *cell += xi * xj;
            }
            for j in 0..3 {
                rhs[i][j] += xi * f64::from(targets[j]);
            }
        }
    }
    // Cholesky factorization and forward/back substitution for three moves.
    for i in 0..n {
        if i + 1 < n {
            gram[i][i] += 1.0;
        }
        for j in 0..=i {
            let mut value = gram[i][j];
            for k in 0..j {
                value -= gram[i][k] * gram[j][k];
            }
            gram[i][j] = if i == j {
                value.sqrt()
            } else {
                value / gram[j][j]
            };
        }
        for a in 0..3 {
            for j in 0..i {
                rhs[i][a] -= gram[i][j] * rhs[j][a];
            }
            rhs[i][a] /= gram[i][i];
        }
    }
    for i in (0..n).rev() {
        for a in 0..3 {
            for j in i + 1..n {
                rhs[i][a] -= gram[j][i] * rhs[j][a];
            }
            rhs[i][a] /= gram[i][i];
        }
    }
    rhs
}

fn main() {
    let tasks = puzzle::dataset(&Distances::new());
    let roots: Vec<_> = tasks
        .iter()
        .copied()
        .filter(|p| p.split == Split::Validation)
        .collect();
    let held_out: HashSet<_> = tasks
        .iter()
        .filter(|p| p.split != Split::Train)
        .map(|p| p.state)
        .collect();
    let labels: HashMap<_, _> = witness_paths::generate(1_000_000, 24, 1, &held_out)
        .examples
        .into_iter()
        .collect();
    let mut examples = vec![];
    for board in labels.keys() {
        let children = [0, 1, 2].map(|m| puzzle::apply_move(*board, m));
        if children.iter().all(|child| labels.contains_key(child)) {
            examples.push((*board, children.map(|s| labels[&s] / 16.0)));
        }
    }
    examples.sort_unstable_by_key(|x| x.0);
    cayley_training_data::shuffle(&mut examples, 1);
    assert_eq!(examples.len(), 39924);
    let overall = examples
        .iter()
        .flat_map(|x| x.1)
        .map(f64::from)
        .sum::<f64>()
        / (examples.len() * 3) as f64;
    let (mut between, mut within) = (0.0, 0.0);
    for (_, y) in &examples {
        let mean = y.iter().copied().map(f64::from).sum::<f64>() / 3.0;
        between += 3.0 * (mean - overall).powi(2);
        within += y
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>();
    }
    eprintln!(
        "families={} within_fraction={:.6}",
        examples.len(),
        within / (between + within)
    );
    let export = std::env::args().any(|arg| arg == "--export");
    if export || std::env::args().any(|arg| arg == "--selected") {
        let hybrid = Transformer::load(Path::new(
            "results/beam/topspin8/cayley_transformer_dense25/hybrid/hybrid.f32le",
        ))
        .unwrap();
        let weights = fit_probe(&hybrid, &examples, false);
        if export {
            // Rows 0..191 are 8 positions x 24 features, row 192 is the intercept.
            let mut file = BufWriter::new(
                File::create("results/beam/topspin8/encoder_diagnostic/hybrid_linear_head.csv")
                    .unwrap(),
            );
            writeln!(file, "feature,L,R,F4").unwrap();
            for (i, [left, right, flip]) in weights.iter().enumerate() {
                writeln!(file, "{i},{left},{right},{flip}").unwrap();
            }
            file.flush().unwrap();
            return;
        }
        println!("state,exact_distance,solved,optimal,excess");
        for root in tasks.iter().filter(|p| p.split == Split::Test) {
            let (solved, optimal, excess) = validate(std::slice::from_ref(root), |board| {
                let x = features(&hybrid, board, false);
                std::array::from_fn(|a| {
                    x.iter().zip(&weights).map(|(&v, w)| v * w[a]).sum::<f64>() as f32
                })
            });
            let board: String = root.state.iter().map(|x| char::from(b'0' + x)).collect();
            println!("{board},{},{solved},{optimal},{excess}", root.distance);
        }
        return;
    }
    println!("mode,epoch,train_rmse,val_solved,val_optimal,val_excess");
    let reference = Transformer::load(Path::new(
        "results/beam/topspin8/cayley_transformer_hybrid/ordinary_dense/transformer_only.f32le",
    ))
    .unwrap();
    if std::env::args().any(|arg| arg == "--frozen") {
        let hybrid = Transformer::load(Path::new(
            "results/beam/topspin8/cayley_transformer_dense25/hybrid/hybrid.f32le",
        ))
        .unwrap();
        for (name, net, epoch) in [("hybrid", &hybrid, 3), ("ordinary", &reference, 19)] {
            for mean in [true, false] {
                let weights = fit_probe(net, &examples, mean);
                let (solved, optimal, excess) = validate(&roots, |board| {
                    let x = features(net, board, mean);
                    std::array::from_fn(|a| {
                        x.iter().zip(&weights).map(|(&v, w)| v * w[a]).sum::<f64>() as f32
                    })
                });
                let mode = if mean { "mean" } else { "positions" };
                println!("ridge_{name}_{mode},{epoch},,{solved},{optimal},{excess}");
            }
        }
        return;
    }
    for tie in [false, true] {
        let (solved, optimal, excess) = validate(&roots, |board| {
            let scores = predict(&reference, board, false).scores;
            if tie {
                [scores.iter().sum::<f32>() / 3.0; 3]
            } else {
                scores
            }
        });
        let name = if tie {
            "saved_tied_siblings"
        } else {
            "saved_original"
        };
        println!("{name},19,,{solved},{optimal},{excess}");
    }
    let mut model = Transformer::new(24, 998, 1);
    let pool = !std::env::args().any(|arg| arg == "--eight");
    let name = if pool { "mean" } else { "eight" };
    for epoch in 1..=19 {
        let mut order: Vec<_> = (0..examples.len()).collect();
        cayley_training_data::shuffle(&mut order, 1 + epoch as u64);
        let mut sum = 0.0;
        for batch in order.chunks(32) {
            model.zero_grad();
            for &i in batch {
                let (board, y) = &examples[i];
                let output = predict(&model, board, pool);
                let gradient = std::array::from_fn(|j| {
                    let error = output.scores[j] - y[j];
                    sum += f64::from(error * 16.0).powi(2);
                    error.clamp(-1.0, 1.0) / 3.0
                });
                model.backward(&output, gradient, 0.0);
            }
            model.step(0.001, 1.0 / batch.len() as f32);
        }
        let (solved, optimal, excess) =
            validate(&roots, |board| predict(&model, board, pool).scores);
        let rmse = (sum / (examples.len() * 3) as f64).sqrt();
        println!("{name},{epoch},{rmse:.6},{solved},{optimal},{excess}");
    }
}
