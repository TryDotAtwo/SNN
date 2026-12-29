use super::frontier_cycle::{canonical, phase_state, ring_values, PHASES};
use super::frontier_training::{held_out_states, BUDGET, WIDTH};
use super::puzzle::{self, State, GOAL};
use super::{
    check, evaluate, read_weights, write_summary, write_weights, Aggregate, Model, Result,
};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const WINDOW: u32 = 100;
const FEATURE_BATCH: usize = 64;
const PENALTIES: [f32; 3] = [4.0, 30.0, 160.0];
type Phases = [f32; PHASES];

#[derive(Clone, Copy)]
enum Input {
    Tiles,
    Gaps,
}

impl Input {
    fn encode(self, cycle: State) -> State {
        match self {
            Self::Tiles => cycle,
            Self::Gaps => std::array::from_fn(|i| {
                (cycle[(i + 1) % PHASES] + PHASES as u8 - cycle[i]) % PHASES as u8
            }),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Tiles => "tiles",
            Self::Gaps => "gaps",
        }
    }
}

extern "C" {
    fn beam_feature_width() -> usize;
    fn beam_parent_pulse_features(
        model: *mut c_void,
        states: *const State,
        count: u32,
        features: *mut f32,
    ) -> i32;
    fn beam_fit_readout_ridge_multi(
        features: *const f32,
        targets: *const f32,
        rows: u32,
        cols: u32,
        outputs: u32,
        regularizers: *const f32,
        regularizer_count: u32,
        coefficients: *mut f32,
    ) -> i32;
    fn beam_readout_fit_error() -> *const c_char;
}

fn features(model: &Model, states: &[State], width: usize, input: Input) -> Result<Vec<f32>> {
    let states: Vec<_> = states.iter().map(|&cycle| input.encode(cycle)).collect();
    let mut values = vec![0.0; width * states.len()];
    check(unsafe {
        beam_parent_pulse_features(
            model.0,
            states.as_ptr(),
            states.len().try_into()?,
            values.as_mut_ptr(),
        )
    })?;
    if values.iter().any(|value| !value.is_finite()) {
        return Err("non-finite spike feature".into());
    }
    Ok(values)
}

struct Head {
    weights: Vec<f32>,
    intercept: Phases,
    penalty: f32,
    input: Input,
}

impl Head {
    fn predict(&self, values: &[f32]) -> Phases {
        std::array::from_fn(|phase| {
            let start = phase * values.len();
            let sum: f32 = self.weights[start..start + values.len()]
                .iter()
                .zip(values)
                .map(|(weight, value)| weight * value)
                .sum();
            (self.intercept[phase] + sum).max(0.0)
        })
    }
}

fn fit(model: &Model, cycles: &[State], targets: &[Phases], width: usize, input: Input) -> Result<Vec<Head>> {
    let mut samples = Vec::with_capacity(cycles.len() * width);
    let feature_start = Instant::now();
    for batch in cycles.chunks(FEATURE_BATCH) {
        samples.extend(features(model, batch, width, input)?);
    }
    println!(
        "cycle training features input={} cells={} elapsed_s={:.3}",
        input.name(),
        samples.len(),
        feature_start.elapsed().as_secs_f64()
    );
    let mut mean = vec![0.0; width];
    let row_count = cycles.len() as f32;
    for row in samples.chunks_exact(width) {
        for (avg, value) in mean.iter_mut().zip(row) {
            *avg += value / row_count;
        }
    }
    for row in samples.chunks_exact_mut(width) {
        for (value, avg) in row.iter_mut().zip(&mean) {
            *value -= avg;
        }
    }
    let mut targets_centered = Vec::with_capacity(targets.len() * PHASES);
    let target_mean: Phases = std::array::from_fn(|phase| {
        targets.iter().map(|target| target[phase]).sum::<f32>() / row_count
    });
    for (phase, avg) in target_mean.into_iter().enumerate() {
        targets_centered.extend(targets.iter().map(|target| target[phase] - avg));
    }
    let head_size = PHASES * width;
    let mut coefficients = vec![0.0; PENALTIES.len() * head_size];
    let fit_start = Instant::now();
    let status = unsafe {
        beam_fit_readout_ridge_multi(
            samples.as_ptr(),
            targets_centered.as_ptr(),
            cycles.len().try_into()?,
            width.try_into()?,
            PHASES as u32,
            PENALTIES.as_ptr(),
            PENALTIES.len() as u32,
            coefficients.as_mut_ptr(),
        )
    };
    if status != 0 {
        let raw = unsafe { beam_readout_fit_error() };
        return Err(if raw.is_null() {
            "cycle readout fit failed".into()
        } else {
            unsafe { CStr::from_ptr(raw) }
                .to_string_lossy()
                .into_owned()
                .into()
        });
    }
    println!(
        "cycle training fit elapsed_s={:.3}",
        fit_start.elapsed().as_secs_f64()
    );
    Ok(coefficients
        .chunks_exact(head_size)
        .zip(PENALTIES)
        .map(|(weights, penalty)| {
            let intercept = std::array::from_fn(|phase| {
                let start = phase * width;
                target_mean[phase]
                    - weights[start..start + width]
                        .iter()
                        .zip(&mean)
                        .map(|(weight, avg)| weight * avg)
                        .sum::<f32>()
            });
            Head {
                weights: weights.to_vec(),
                intercept,
                penalty,
                input,
            }
        })
        .collect())
}

#[derive(Clone, Copy)]
enum Decoder {
    ChildCycle,
    ParentExits,
}

impl Decoder {
    fn name(self) -> &'static str {
        match self {
            Self::ChildCycle => "child_cycle",
            Self::ParentExits => "parent_exits",
        }
    }
}

struct CycleScores {
    exits: Phases,
    states: Phases,
}

struct Scorer<'a> {
    model: &'a Model,
    head: &'a Head,
    width: usize,
    decoder: Decoder,
    cache: HashMap<State, CycleScores>,
    queries: usize,
}

impl Scorer<'_> {
    fn score(&mut self, children: &[puzzle::Child], first: bool) -> Result<Vec<f32>> {
        if first {
            self.cache.clear();
        }
        let keys: Vec<_> = children
            .iter()
            .map(|child| {
                let (board, direct_exit) = match self.decoder {
                    Decoder::ChildCycle => (child.state, false),
                    Decoder::ParentExits if child.flip == 2 => (child.parent, true),
                    Decoder::ParentExits => (child.state, false),
                };
                let (cycle, phase) = canonical(board);
                (cycle, phase, direct_exit)
            })
            .collect();
        let mut pending = HashSet::new();
        let new_cycles: Vec<_> = keys
            .iter()
            .map(|key| key.0)
            .filter(|cycle| !self.cache.contains_key(cycle) && pending.insert(*cycle))
            .collect();
        if !new_cycles.is_empty() {
            let values = features(self.model, &new_cycles, self.width, self.head.input)?;
            for (cycle, values) in new_cycles
                .iter()
                .copied()
                .zip(values.chunks_exact(self.width))
            {
                let exits = self.head.predict(values);
                let states = ring_values(cycle, exits);
                self.cache.insert(cycle, CycleScores { exits, states });
            }
            self.queries += new_cycles.len();
        }
        Ok(children
            .iter()
            .zip(keys)
            .map(|(child, (cycle, phase, direct_exit))| {
                if child.state == GOAL {
                    return 0.0;
                }
                let scores = &self.cache[&cycle];
                if direct_exit {
                    scores.exits[phase]
                } else {
                    scores.states[phase]
                }
            })
            .collect())
    }
}

fn run_beam(
    model: &Model,
    head: &Head,
    width: usize,
    decoder: Decoder,
    roots: &[puzzle::Puzzle],
    distances: &puzzle::Distances,
    rows: impl Write,
) -> Result<(Aggregate, usize)> {
    let mut scorer = Scorer {
        model,
        head,
        width,
        decoder,
        cache: HashMap::new(),
        queries: 0,
    };
    let stats = evaluate(
        |children, first| scorer.score(children, first),
        roots,
        distances,
        WIDTH,
        BUDGET,
        rows,
    )?;
    Ok((stats, scorer.queries))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [checkpoint, output] = args else {
        return Err("usage: beam_train frontier-cycle PARENT_PULSE_CHECKPOINT OUTPUT".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = puzzle::Distances::new();
    let panel = puzzle::dataset(&distances);
    let withheld: HashSet<_> = held_out_states(&panel)
        .into_iter()
        .map(|state| canonical(state).0)
        .collect();
    let mut cycles = Vec::new();
    let mut labels = Vec::new();
    for index in 0..puzzle::STATE_COUNT {
        let cycle = puzzle::state_at(index);
        if cycle[0] != 0 || withheld.contains(&cycle) {
            continue;
        }
        let exits: [State; PHASES] =
            std::array::from_fn(|phase| puzzle::apply_move(phase_state(cycle, phase), 2));
        if exits
            .iter()
            .any(|&state| withheld.contains(&canonical(state).0))
        {
            continue;
        }
        cycles.push(cycle);
        labels.push(exits.map(|state| f32::from(distances.get(state))));
    }
    let roots = |split| -> Vec<_> {
        panel
            .iter()
            .copied()
            .filter(|entry| entry.split == split)
            .collect()
    };
    let validation = roots(puzzle::Split::Validation);
    let test = roots(puzzle::Split::Test);
    let model = Model::random_window(WINDOW)?;
    model.restore(&read_weights(Path::new(checkpoint))?)?;
    let width = unsafe { beam_feature_width() };
    fs::write(output.join("run.txt"), format!(
        "checkpoint={checkpoint}\nticks={WINDOW}\nfeature_width={width}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\nwithheld_rings={}\ntraining_rings={}\nexit_targets={}\nweights=frozen_except_eight_readout_heads\n",
        withheld.len(), cycles.len(), cycles.len() * PHASES,
    ))?;
    println!(
        "cycle training rings={} withheld={}",
        cycles.len(),
        withheld.len()
    );
    let mut heads = Vec::new();
    for input in [Input::Tiles, Input::Gaps] {
        heads.extend(fit(&model, &cycles, &labels, width, input)?);
    }
    let mut report = BufWriter::new(File::create(output.join("selection.csv"))?);
    writeln!(
        report,
        "split,input,decoder,penalty,puzzles,solved,optimal,closest_sum,expanded,model_calls,seconds"
    )?;
    let mut best = None;
    for (index, head) in heads.iter().enumerate() {
        for decoder in [Decoder::ChildCycle, Decoder::ParentExits] {
            let (stats, queries) = run_beam(
                &model,
                head,
                width,
                decoder,
                &validation,
                &distances,
                std::io::sink(),
            )?;
            writeln!(
                report,
                "validation,{},{},{},{},{},{},{},{},{},{:.6}",
                head.input.name(),
                decoder.name(),
                head.penalty,
                validation.len(),
                stats.solved,
                stats.optimal,
                stats.closest_sum,
                stats.expanded,
                queries,
                stats.seconds
            )?;
            let key = (
                stats.solved,
                stats.optimal,
                Reverse(stats.closest_sum),
                Reverse(queries),
            );
            if best.as_ref().is_none_or(|(previous, _, _)| key > *previous) {
                best = Some((key, index, decoder));
            }
        }
    }
    report.flush()?;
    let (_, index, decoder) = best.ok_or("no cycle decoder selected")?;
    let head = &heads[index];
    fs::write(output.join("selected.txt"), format!("input={}\ndecoder={}\npenalty={}\n", head.input.name(), decoder.name(), head.penalty))?;
    let mut encoded = Vec::new();
    encoded.extend(head.intercept);
    encoded.extend(&head.weights);
    write_weights(&output.join("cycle_readout.f32le"), &encoded)?;
    let (stats, queries) = run_beam(
        &model,
        head,
        width,
        decoder,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_puzzles.csv"))?),
    )?;
    writeln!(
        report,
        "test,{},{},{},{},{},{},{},{},{},{:.6}",
        head.input.name(),
        decoder.name(),
        head.penalty,
        test.len(),
        stats.solved,
        stats.optimal,
        stats.closest_sum,
        stats.expanded,
        queries,
        stats.seconds
    )?;
    report.flush()?;
    write_summary(output, &[(decoder.name(), &stats)], test.len())?;
    println!(
        "cycle test decoder={} penalty={} solved={}/{} optimal={} calls={queries} search_s={:.3}",
        decoder.name(),
        head.penalty,
        stats.solved,
        test.len(),
        stats.optimal,
        stats.seconds
    );
    Ok(())
}
