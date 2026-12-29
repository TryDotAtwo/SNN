#[path = "../training/beam/puzzle.rs"]
mod puzzle;
#[path = "../training/beam/random_walk_data.rs"]
mod random_walk_data;
#[path = "../training/beam/cayley_training_data.rs"]
mod cayley_training_data;

use cayley_training_data::{Corpus, held_out_states, shuffle};

fn main() {
    let distances = puzzle::Distances::new();
    let excluded = held_out_states(&puzzle::dataset(&distances));
    let corpus = Corpus::generate(1024, 32, 1, &excluded).unwrap();
    println!("epoch,label_mean,constant_mean_rmse");
    for epoch in 1..=6 {
        let mut rows = corpus.observations.clone();
        shuffle(&mut rows, 1 + epoch);
        let labels = &rows[..3072];
        let mean = labels.iter().map(|(_, steps)| f64::from(*steps)).sum::<f64>() / labels.len() as f64;
        let rmse = (labels.iter().map(|(_, steps)| (f64::from(*steps) - mean).powi(2)).sum::<f64>() / labels.len() as f64).sqrt();
        println!("{epoch},{mean:.6},{rmse:.6}");
    }
}
