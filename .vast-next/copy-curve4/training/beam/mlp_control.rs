#[allow(dead_code)]
mod puzzle;
mod cayley_training_data;
mod random_walk_data;
#[allow(dead_code)]
mod frontier_replay;
mod mlp_history;
mod mlp_teacher;
mod mlp_cayley;
mod mlp_frontier_layer;

use puzzle::{Beam, Distances, Puzzle, Split, State, MOVES, SIZE};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SEED: u64 = 1;
const WALKS: usize = 256;
const MAX_STEPS: u8 = 32;
const EPOCHS: usize = 2;
const WIDTH: usize = 8;
const BUDGET: usize = 128;
const BATCH: usize = 32;
const LEARNING_RATE: f32 = 0.001;
const SHAPE: [usize; 4] = [SIZE * SIZE, 128, 64, 1];
const LABEL_SCALE: f32 = 16.0;

struct Rng(u64);

impl Rng {
    fn symmetric(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let uniform = ((value ^ (value >> 31)) >> 40) as f32 / (1u32 << 24) as f32;
        2.0 * uniform - 1.0
    }
}

#[derive(Clone)]
struct Layer {
    values: Vec<f32>,
    inputs: usize,
}

impl Layer {
    fn random(inputs: usize, outputs: usize, rng: &mut Rng) -> Self {
        let scale = (6.0 / (inputs + outputs) as f32).sqrt();
        let mut values = Vec::with_capacity(outputs * (inputs + 1));
        for _ in 0..outputs {
            values.extend((0..inputs).map(|_| rng.symmetric() * scale));
            values.push(0.0);
        }
        Self { values, inputs }
    }

    fn forward(&self, input: &[f32], out: &mut [f32], relu: bool) {
        for (row, output) in self.values.chunks_exact(self.inputs + 1).zip(out) {
            let dot = row.iter().zip(input).map(|(w, x)| w * x).sum::<f32>();
            let value = dot + row[self.inputs];
            *output = if relu { value.max(0.0) } else { value };
        }
    }

    fn backward(&self, input: &[f32], delta: &[f32], gradient: &mut [f32], prev: &mut [f32]) {
        prev.fill(0.0);
        let stride = self.inputs + 1;
        for ((row, grad), &err) in self
            .values
            .chunks_exact(stride)
            .zip(gradient.chunks_exact_mut(stride))
            .zip(delta)
        {
            let (weights_grad, bias_grad) = grad.split_at_mut(self.inputs);
            bias_grad[0] += err;
            for (g, &x) in weights_grad.iter_mut().zip(input) {
                *g += err * x;
            }
            for (d, &w) in prev.iter_mut().zip(row) {
                *d += err * w;
            }
        }
    }
}

#[derive(Clone)]
struct Mlp([Layer; 3]);

type Hidden = ([f32; SHAPE[0]], [f32; SHAPE[1]], [f32; SHAPE[2]]);
type Activations = ([f32; SHAPE[0]], [f32; SHAPE[1]], [f32; SHAPE[2]], f32);

impl Mlp {
    fn random() -> Self {
        let mut rng = Rng(SEED);
        Self(std::array::from_fn(|i| {
            Layer::random(SHAPE[i], SHAPE[i + 1], &mut rng)
        }))
    }

    fn hidden(&self, state: State) -> Hidden {
        let mut input = [0.0; SHAPE[0]];
        for (position, token) in state.into_iter().enumerate() {
            input[position * SIZE + usize::from(token)] = 1.0;
        }
        let mut h1 = [0.0; SHAPE[1]];
        let mut h2 = [0.0; SHAPE[2]];
        self.0[0].forward(&input, &mut h1, true);
        self.0[1].forward(&h1, &mut h2, true);
        (input, h1, h2)
    }

    fn forward(&self, state: State) -> Activations {
        let (input, h1, h2) = self.hidden(state);
        let mut out = [0.0];
        self.0[2].forward(&h2, &mut out, false);
        (input, h1, h2, out[0])
    }

    fn score(&self, state: State) -> f32 {
        self.forward(state).3 * LABEL_SCALE
    }

    fn accumulate(&self, state: State, label: u8, gradient: &mut [Vec<f32>; 3]) -> f64 {
        self.accumulate_target(state, f32::from(label), gradient)
    }

    fn accumulate_target(&self, state: State, label_steps: f32, gradient: &mut [Vec<f32>; 3]) -> f64 {
        let (input, h1, h2, output) = self.forward(state);
        let error = output - label_steps / LABEL_SCALE;
        let mut dh2 = [0.0; SHAPE[2]];
        let mut dh1 = [0.0; SHAPE[1]];
        self.0[2].backward(&h2, &[2.0 * error], &mut gradient[2], &mut dh2);
        mask_relu(&mut dh2, &h2);
        self.0[1].backward(&h1, &dh2, &mut gradient[1], &mut dh1);
        mask_relu(&mut dh1, &h1);
        self.0[0].backward(&input, &dh1, &mut gradient[0], &mut []);
        f64::from(error).powi(2) * f64::from(LABEL_SCALE).powi(2)
    }
}

fn mask_relu(delta: &mut [f32], activated: &[f32]) {
    for (d, &a) in delta.iter_mut().zip(activated) {
        if a <= 0.0 {
            *d = 0.0;
        }
    }
}

struct Adam {
    first: [Vec<f32>; 3],
    second: [Vec<f32>; 3],
    step: i32,
}

impl Adam {
    fn new(model: &Mlp) -> Self {
        Self {
            first: zero_like(model),
            second: zero_like(model),
            step: 0,
        }
    }

    fn update(&mut self, model: &mut Mlp, gradient: &[Vec<f32>; 3], count: usize) {
        self.update_with_rate(model, gradient, count, LEARNING_RATE);
    }

    fn update_with_rate(
        &mut self,
        model: &mut Mlp,
        gradient: &[Vec<f32>; 3],
        count: usize,
        rate: f32,
    ) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        self.step += 1;
        let fix_first = 1.0 - BETA1.powi(self.step);
        let fix_second = 1.0 - BETA2.powi(self.step);
        for (((layer, first), second), gradients) in model
            .0
            .iter_mut()
            .zip(&mut self.first)
            .zip(&mut self.second)
            .zip(gradient)
        {
            for (((weight, m), v), &grad) in layer
                .values
                .iter_mut()
                .zip(first)
                .zip(second)
                .zip(gradients)
            {
                let g = grad / count as f32;
                *m = BETA1 * *m + (1.0 - BETA1) * g;
                *v = BETA2 * *v + (1.0 - BETA2) * g * g;
                *weight -= rate * (*m / fix_first) / ((*v / fix_second).sqrt() + 1e-8);
            }
        }
    }
}

fn zero_like(model: &Mlp) -> [Vec<f32>; 3] {
    std::array::from_fn(|i| vec![0.0; model.0[i].values.len()])
}

struct Example {
    state: State,
    walk: u8,
    exact: u8,
}

fn train(
    initial: &Mlp,
    data: &[Example],
    label: fn(&Example) -> u8,
    name: &str,
    mut log: impl Write,
) -> Result<Mlp> {
    let mut model = initial.clone();
    let mut optimizer = Adam::new(&model);
    let mut gradient = zero_like(&model);
    for epoch in 1..=EPOCHS {
        let start = Instant::now();
        let mut sum = 0.0;
        for batch in data.chunks(BATCH) {
            for grad in &mut gradient {
                grad.fill(0.0);
            }
            for sample in batch {
                sum += model.accumulate(sample.state, label(sample), &mut gradient);
            }
            optimizer.update(&mut model, &gradient, batch.len());
        }
        writeln!(
            log,
            "{name},{epoch},{},{:.6},{:.6}",
            data.len(),
            sum / data.len() as f64,
            start.elapsed().as_secs_f64()
        )?;
    }
    Ok(model)
}

fn state_id(state: State) -> String {
    state.iter().map(|x| char::from(b'0' + x)).collect()
}

fn beam_test(
    name: &str,
    score: impl Fn(State) -> f32,
    test: &[Puzzle],
    dist: &Distances,
    mut rows: impl Write,
    mut summary: impl Write,
) -> Result<()> {
    let mut solved = 0;
    let mut optimal = 0;
    let mut closest_sum = 0;
    let mut expanded = 0;
    let mut rank_correct = 0;
    for entry in test {
        let mut beam = Beam::new(entry.state, WIDTH, BUDGET);
        let mut closest = entry.distance;
        let mut hits = 0;
        while let Some(children) = beam.next_layer() {
            let scores: Vec<_> = children.iter().map(|child| score(child.state)).collect();
            for (siblings, predictions) in
                children.chunks_exact(MOVES).zip(scores.chunks_exact(MOVES))
            {
                let exact: [u8; MOVES] = std::array::from_fn(|i| dist.get(siblings[i].state));
                let selected = (0..MOVES)
                    .min_by(|&a, &b| predictions[a].total_cmp(&predictions[b]).then(a.cmp(&b)))
                    .unwrap();
                let nearest = *exact.iter().min().unwrap();
                closest = closest.min(nearest);
                hits += usize::from(exact[selected] == nearest);
            }
            beam.apply_scores(&scores);
        }
        let result = beam.result();
        if let Some(path) = &result.path {
            let end = path
                .iter()
                .fold(entry.state, |s, &m| puzzle::apply_move(s, m));
            if end != puzzle::GOAL || path.len() < usize::from(entry.distance) {
                return Err(format!("invalid solution for {}", state_id(entry.state)).into());
            }
            solved += 1;
            optimal += usize::from(path.len() == usize::from(entry.distance));
        }
        closest_sum += usize::from(closest);
        expanded += result.expanded;
        rank_correct += hits;
        writeln!(
            rows,
            "{name},{},{},{},{},{closest},{hits}",
            state_id(entry.state),
            entry.distance,
            u8::from(result.path.is_some()),
            result.expanded
        )?;
    }
    writeln!(
        summary,
        "{name},{},{solved},{optimal},{closest_sum},{expanded},{rank_correct}",
        test.len()
    )?;
    Ok(())
}

fn parse_state(value: &str) -> Result<State> {
    let mut result = [0; SIZE];
    if value.len() != SIZE {
        return Err(format!("invalid board {value:?}").into());
    }
    let mut seen = 0u16;
    for (out, byte) in result.iter_mut().zip(value.bytes()) {
        let value = byte.wrapping_sub(b'0');
        if usize::from(value) >= SIZE || (seen & (1 << value)) != 0 {
            return Err(format!("invalid board {value:?}").into());
        }
        *out = value;
        seen |= 1 << value;
    }
    Ok(result)
}

fn score_frontier(
    source: &Path,
    out: &Path,
    models: [&Mlp; 3],
    training: &HashMap<State, (u8, u8)>,
) -> Result<()> {
    let mut lines = BufReader::new(File::open(source)?).lines();
    let header = lines.next().ok_or("empty frontier CSV")??;
    let position = header
        .trim_start_matches('\u{feff}')
        .split(',')
        .position(|key| matches!(key, "state" | "child" | "child_state"))
        .ok_or("frontier CSV needs an eight-digit state column")?;
    let mut output = BufWriter::new(File::create(out)?);
    writeln!(
        output,
        "{header},mlp_initial,mlp_walk,mlp_exact,seen_in_training"
    )?;
    let mut cached = HashMap::new();
    for line in lines {
        let line = line?;
        let state = parse_state(
            line.split(',')
                .nth(position)
                .ok_or("missing state column")?,
        )?;
        let [initial, walk, exact] = *cached
            .entry(state)
            .or_insert_with(|| models.map(|m| m.score(state)));
        writeln!(
            output,
            "{line},{initial:.9},{walk:.9},{exact:.9},{}",
            u8::from(training.contains_key(&state))
        )?;
    }
    output.flush()?;
    Ok(())
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = args
        .next()
        .ok_or("usage: mlp_control OUTPUT [FRONTIER_CSV]")?;
    if output == "--teacher" {
        return mlp_teacher::run(args);
    }
    if output == "--history" {
        return mlp_history::run(args);
    }
    if output == "--cayley" {
        return mlp_cayley::run(args);
    }
    if output == "--cayley-action-probe" {
        return mlp_cayley::action_probe(args);
    }
    if output == "--frontier-layer" {
        return mlp_frontier_layer::run(args);
    }
    let source = args.next();
    if args.next().is_some() {
        return Err("usage: mlp_control OUTPUT [FRONTIER_CSV]".into());
    }
    let out = Path::new(&output);
    fs::create_dir_all(out)?;
    let distances = Distances::new();
    let test: Vec<_> = puzzle::dataset(&distances)
        .into_iter()
        .filter(|p| p.split == Split::Test)
        .collect();
    let held_out: HashSet<_> = test.iter().map(|p| p.state).collect();
    let mut examples = Vec::new();
    for walk in random_walk_data::generate(WALKS, MAX_STEPS, SEED)? {
        for (state, step) in walk.states.into_iter().zip(walk.first_steps) {
            if let Some(walk) = step.filter(|_| !held_out.contains(&state)) {
                examples.push(Example {
                    state,
                    walk,
                    exact: distances.get(state),
                });
            }
        }
    }
    let mut labels: HashMap<State, (u8, u8)> = HashMap::new();
    let mut excess = 0;
    let mut exact_count = 0;
    for sample in &examples {
        let (min, max) = labels
            .entry(sample.state)
            .or_insert((sample.walk, sample.walk));
        *min = (*min).min(sample.walk);
        *max = (*max).max(sample.walk);
        excess += usize::from(sample.walk - sample.exact);
        exact_count += usize::from(sample.walk == sample.exact);
    }
    let conflicts = labels.values().filter(|(min, max)| min != max).count();
    fs::write(out.join("label_noise.csv"), format!(
        "examples,unique_states,cases_with_exact_step,states_with_conflicting_steps,mean_excess_steps\n{},{},{exact_count},{conflicts},{:.9}\n",
        examples.len(), labels.len(), excess as f64 / examples.len() as f64,
    ))?;
    if test.len() != 20 || examples.len() != 4574 || labels.len() != 1440 {
        return Err(
            "unexpected panel or walk dataset; expected the preceding SNN run's split".into(),
        );
    }
    let initial = Mlp::random();
    let mut epochs = BufWriter::new(File::create(out.join("mlp_epochs.csv"))?);
    writeln!(
        epochs,
        "method,epoch,examples,mse_steps_squared,seconds_cpu_training"
    )?;
    let walk = train(&initial, &examples, |e| e.walk, "walk", &mut epochs)?;
    let exact = train(&initial, &examples, |e| e.exact, "exact", &mut epochs)?;
    epochs.flush()?;

    let mut rows = BufWriter::new(File::create(out.join("mlp_beam_rows.csv"))?);
    let mut summary = BufWriter::new(File::create(out.join("mlp_beam_summary.csv"))?);
    writeln!(
        rows,
        "method,state,exact_distance,solved,expanded,closest_distance,rank_correct"
    )?;
    writeln!(
        summary,
        "method,puzzles,solved,optimal,closest_distance_sum,expanded,rank_correct"
    )?;
    for (name, model) in [("initial", &initial), ("walk", &walk), ("exact", &exact)] {
        beam_test(
            name,
            |s| model.score(s),
            &test,
            &distances,
            &mut rows,
            &mut summary,
        )?;
    }
    beam_test(
        "oracle",
        |s| f32::from(distances.get(s)),
        &test,
        &distances,
        &mut rows,
        &mut summary,
    )?;
    rows.flush()?;
    summary.flush()?;

    if let Some(source) = source {
        score_frontier(
            Path::new(&source),
            &out.join("frontier_mlp.csv"),
            [&initial, &walk, &exact],
            &labels,
        )?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
