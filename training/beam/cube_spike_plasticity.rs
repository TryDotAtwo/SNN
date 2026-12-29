//! rustc --edition=2021 -O training/beam/cube_spike_plasticity.rs -o plasticity
//! ./plasticity weights.bin > protocol.log
//! Train only the event-selected spike synapses. No policy or tensor weights.
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{panel, turn, walk_stream, State, MOVES};
use std::{env, fs, io};

const SEED: u64 = 1;
const WALKS: usize = 2048;
const DEPTH: usize = 8;
const POP: usize = 48;
const CHANNELS: usize = 6;
const THRESHOLD: f32 = 0.5;
const LR: f32 = 1. / 32.;
type Synapses = [[f32; POP]; POP]; // [dst][src], shared across all six channels
type Spikes = [u8; POP]; // one mask per population; zeros and simultaneous spikes are legal

struct Walk {
    observed: [Spikes; DEPTH],
    actions: [usize; DEPTH - 1],
}

fn walks() -> Vec<Walk> {
    let (mut held, test) = panel(SEED);
    held.extend(test);
    let data = walk_stream(SEED, WALKS, DEPTH, &held).next().unwrap();
    assert_eq!(data.len(), WALKS * DEPTH);
    data.chunks_exact(DEPTH)
        .map(|chunk| {
            let boards: [State; DEPTH] = std::array::from_fn(|i| chunk[i].board);
            // Recover event IDs once from the observed trajectory. Neither
            // endpoint, a permutation, nor a distance label is a rollout input.
            let actions =
                std::array::from_fn(|i| usize::from(turn::between(boards[i], boards[i + 1])));
            Walk {
                observed: boards.map(|b| b.map(|color| 1 << color)),
                actions,
            }
        })
        .collect()
}

fn initialize() -> Vec<Synapses> {
    let mut state = SEED;
    let mut w = vec![[[0.; POP]; POP]; MOVES];
    for weight in w.iter_mut().flatten().flatten() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *weight = (state >> 62) as f32 * LR;
    }
    w
}

fn current(row: &[f32; POP], input: &Spikes) -> [f32; CHANNELS] {
    let mut u = [0.; CHANNELS];
    for (&weight, &mask) in row.iter().zip(input) {
        let mut active = mask;
        while active != 0 {
            u[active.trailing_zeros() as usize] += weight;
            active &= active - 1;
        }
    }
    u
}

fn forward(bank: &Synapses, input: &Spikes) -> Spikes {
    std::array::from_fn(|d| {
        let u = current(&bank[d], input);
        let mut output = 0;
        for (c, v) in u.into_iter().enumerate() {
            if v >= THRESHOLD {
                output |= 1 << c;
            }
        }
        output
    })
}

fn fit(weights: &mut [Synapses], data: &[Walk]) {
    for walk in data {
        for (t, &a) in walk.actions.iter().enumerate() {
            let input = &walk.observed[t];
            for (row, &target) in weights[a].iter_mut().zip(&walk.observed[t + 1]) {
                let u = current(row, input);
                // Independent hinge losses with margin 0.5 around threshold.
                // The observed input has exactly one active channel per source.
                // The update is presynaptic activity times local postsynaptic error.
                for (w, &spikes) in row.iter_mut().zip(input) {
                    let c = spikes.trailing_zeros() as usize;
                    if target & spikes != 0 {
                        if u[c] < 1. {
                            *w += LR;
                        }
                    } else if u[c] > 0. {
                        *w = (*w - LR).max(0.);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Accuracy {
    boards: usize,
    exact: usize,
    wrong_populations: usize,
    wrong_bits: u32,
}
impl Accuracy {
    fn add(&mut self, predicted: &Spikes, observed: &Spikes) {
        self.boards += 1;
        self.exact += usize::from(predicted == observed);
        for (&p, &y) in predicted.iter().zip(observed) {
            self.wrong_populations += usize::from(p != y);
            self.wrong_bits += (p ^ y).count_ones();
        }
    }
    fn print(&self, phase: &str, mode: &str, step: usize) {
        println!(
            "{phase},{mode},{step},{},{},{:.9},{:.9},{:.9}",
            self.boards,
            self.exact,
            self.exact as f64 / self.boards as f64,
            1. - self.wrong_populations as f64 / (self.boards * POP) as f64,
            1. - f64::from(self.wrong_bits) / (self.boards * POP * CHANNELS) as f64
        );
    }
}

fn evaluate(phase: &str, weights: &[Synapses], data: &[Walk]) {
    let mut single = Accuracy::default();
    let mut steps = [Accuracy::default(); DEPTH - 1];
    for walk in data {
        let mut spikes = walk.observed[0];
        for (t, &a) in walk.actions.iter().enumerate() {
            // Rollout starts once per walk. Subsequent inputs are always
            // the previous prediction, including missing and excess spikes.
            spikes = forward(&weights[a], &spikes);
            let target = &walk.observed[t + 1];
            steps[t].add(&spikes, target);
            single.add(&forward(&weights[a], &walk.observed[t]), target);
        }
    }
    let all = weights.len() * POP * POP;
    let values = weights.iter().flatten().flatten();
    let nonzero = values.clone().filter(|&&w| w > 0.).count();
    let strong = values.filter(|&&w| w >= THRESHOLD).count();
    println!("# {phase} count={all} nonzero={nonzero} at_or_above_threshold={strong} zero_fraction={:.9}", 1. - nonzero as f64 / all as f64);
    single.print(phase, "observed_input", 1);
    for (i, m) in steps.iter().enumerate() {
        m.print(phase, "free", i + 1);
    }
}

fn main() -> io::Result<()> {
    let dst = env::args_os().nth(1).expect("usage: plasticity OUTPUT.bin");
    let data = walks();
    let mut weights = initialize();
    println!("# seed={SEED} first_epoch_only walks={} boards_per_walk={DEPTH} adjacent_events={} training_data_only", data.len(), data.len() * (DEPTH-1));
    println!("# online nonnegative margin perceptron passes=1 lr={LR} threshold={THRESHOLD} init=[0,1,2,3]*lr target_current>=1 silent_current<=0");
    println!("# 48 populations x 6 independent spikes; 18 event banks; channel-shared synapses; policy and tensor cells untouched");
    println!(
        "phase,input,step,boards,exact_boards,board_accuracy,population_accuracy,bit_accuracy"
    );
    evaluate("pre", &weights, &data);
    fit(&mut weights, &data);
    evaluate("post", &weights, &data);
    let bytes: Vec<u8> = weights
        .iter()
        .flatten()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    fs::write(dst, &bytes)?;
    println!(
        "# headerless_f32le order=[action][dst][src] bytes={}",
        bytes.len()
    );
    Ok(())
}
