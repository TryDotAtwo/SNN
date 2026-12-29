use super::frontier_training::{test_frontiers, training_streams, TrainingStream, BUDGET, WIDTH};
use super::{
    check, evaluate, frontier_topk_loss, puzzle, random_walk_experiment::score_children,
    read_weights, validation_key, write_summary, write_weights, Model, Result, TrainMetrics,
    LEARNING_RATE, SEED,
};
use puzzle::{Distances, Puzzle, Split, State, MOVES};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::slice;

const TICKS: u32 = 100;

type ScoreAdjoint = unsafe extern "C" fn(*mut c_void, u32, u32, *const f32, *mut f32) -> i32;

extern "C" {
    fn beam_train_sequence_adjoint(
        model: *mut c_void,
        states: *const State,
        count: u32,
        lr: f32,
        chunk_ends: *const u32,
        chunks: u32,
        objective: ScoreAdjoint,
        context: *mut c_void,
        metrics: *mut TrainMetrics,
    ) -> i32;
}

struct Objective<'a> {
    states: &'a [State],
    distances: Vec<u8>,
    active: Vec<Range<usize>>,
    pairs: usize,
    loss: f64,
    error: Option<String>,
}

impl<'a> Objective<'a> {
    fn new(stream: &'a TrainingStream) -> Result<Self> {
        let states = &stream.trace.parents;
        let distances: Vec<u8> = stream.trace.targets.iter().map(|row| row[0]).collect();
        let mut active = Vec::new();
        for range in &stream.layers {
            let mut derivatives = [0.0; WIDTH * MOVES];
            let (_, pairs) = frontier_topk_loss::loss(
                &states[range.clone()],
                &distances[range.clone()],
                &[0.0; WIDTH * MOVES][..range.len()],
                &mut derivatives[..range.len()],
                WIDTH,
            )?;
            if pairs > 0 {
                active.push(range.clone());
            }
        }
        if active.is_empty() {
            return Err("training puzzle has no supervised top-8 cutoffs".into());
        }
        Ok(Self {
            states,
            distances,
            active,
            pairs: 0,
            loss: 0.0,
            error: None,
        })
    }

    fn differentiate(
        &mut self,
        first: usize,
        scores: &[f32],
        derivatives: &mut [f32],
    ) -> Result<()> {
        derivatives.fill(0.0);
        let end = first + scores.len();
        for range in &self.active {
            if range.end <= first || range.start >= end {
                continue;
            }
            if range.start < first || range.end > end {
                return Err("backward tape ends inside a supervised frontier".into());
            }
            let local = range.start - first..range.end - first;
            let (loss, pairs) = frontier_topk_loss::loss(
                &self.states[range.clone()],
                &self.distances[range.clone()],
                &scores[local.clone()],
                &mut derivatives[local.clone()],
                WIDTH,
            )?;
            self.pairs += pairs;
            self.loss += loss;
        }
        let normalization = self.active.len() as f32;
        for gradient in derivatives {
            *gradient /= normalization;
        }
        Ok(())
    }
}

unsafe extern "C" fn differentiate(
    context: *mut c_void,
    first: u32,
    count: u32,
    scores: *const f32,
    derivatives: *mut f32,
) -> i32 {
    let objective = &mut *context.cast::<Objective<'_>>();
    let result = objective.differentiate(
        first as usize,
        slice::from_raw_parts(scores, count as usize),
        slice::from_raw_parts_mut(derivatives, count as usize),
    );
    match result {
        Ok(()) => 0,
        Err(error) => {
            objective.error = Some(error.to_string());
            1
        }
    }
}

fn chunk_ends(stream: &TrainingStream, capacity: usize) -> Result<Vec<u32>> {
    let mut ends = Vec::new();
    let mut first = 0;
    for layer in &stream.layers {
        if layer.len() > capacity {
            return Err("one frontier exceeds the backward tape capacity".into());
        }
        if layer.end - first > capacity {
            ends.push(layer.start.try_into()?);
            first = layer.start;
        }
    }
    ends.push(stream.trace.parents.len().try_into()?);
    Ok(ends)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [teacher, checkpoint, output, epochs, tape_capacity] = args else {
        return Err("usage: beam_train frontier-train-topk TEACHER_DIR START_CHECKPOINT OUTPUT EPOCHS TAPE_CHILDREN".into());
    };
    let (epochs, capacity) = (epochs.parse::<usize>()?, tape_capacity.parse::<usize>()?);
    if epochs == 0 || !(WIDTH * MOVES..=BUDGET * MOVES).contains(&capacity) {
        return Err(
            "expected a nonzero epoch count and a tape capacity of 24..=384 children".into(),
        );
    }
    let teacher = Path::new(teacher);
    let out = Path::new(output);
    fs::create_dir_all(out)?;

    let distances = Distances::new();
    let puzzles = puzzle::dataset(&distances);
    let streams = training_streams(teacher, &distances, &puzzles)?;
    let batches: Vec<_> = streams
        .iter()
        .map(|s| chunk_ends(s, capacity))
        .collect::<Result<_>>()?;
    let mut objectives: Vec<_> = streams.iter().map(Objective::new).collect::<Result<_>>()?;
    let children: usize = objectives.iter().map(|o| o.states.len()).sum();
    let active_frontiers: usize = objectives.iter().map(|o| o.active.len()).sum();
    let max_children = objectives
        .iter()
        .map(|o| o.states.len())
        .max()
        .ok_or("empty training split")?;
    let backward = if capacity >= max_children {
        "puzzle"
    } else {
        "truncated_on_frontier_boundaries"
    };
    let split = |split| {
        puzzles
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == split)
            .collect::<Vec<Puzzle>>()
    };
    let validation = split(Split::Validation);
    let test = split(Split::Test);
    let model = Model::random_sequence(TICKS, capacity)?;
    let initial = read_weights(Path::new(checkpoint))?;
    model.restore(&initial)?;

    let run_search = |panel: &[Puzzle], name: &str| {
        evaluate(
            |children, reset| score_children(&model, children, reset),
            panel,
            &distances,
            WIDTH,
            BUDGET,
            BufWriter::new(File::create(out.join(format!("{name}.csv")))?),
        )
    };
    fs::write(
        out.join("run.txt"),
        format!("seed={SEED}\nticks={TICKS}\nwidth={WIDTH}\nbudget={BUDGET}\nlearning_rate={LEARNING_RATE}\nepochs={epochs}\nstart={checkpoint}\npuzzles={}\nchildren={children}\nactive_frontiers={active_frontiers}\nmax_children={max_children}\ntape_children={capacity}\nreset=puzzle_only\nbackward={backward}\noptimizer_step=puzzle\n", streams.len()),
    )?;
    println!("ticks={TICKS} backward={backward} tape_children={capacity} puzzles={} children={children} active_frontiers={active_frontiers}", streams.len());
    let test_before = run_search(&test, "test_before")?;
    let val_before = run_search(&validation, "validation_before")?;
    test_frontiers(&model, teacher, out, "before")?;
    let mut epoch_log = BufWriter::new(File::create(out.join("epochs.csv"))?);
    writeln!(epoch_log, "epoch,puzzles,children,active_frontiers,pairs,pair_loss,training_seconds,validation_solved,validation_optimal,validation_closest_sum")?;
    let mut best = None;
    for epoch in 1..=epochs {
        let mut loss = 0.0;
        let mut pairs = 0;
        let mut seconds = 0.0;
        for (index, (objective, ends)) in objectives.iter_mut().zip(&batches).enumerate() {
            objective.loss = 0.0;
            objective.pairs = 0;
            let mut metrics = TrainMetrics::default();
            let status = unsafe {
                beam_train_sequence_adjoint(
                    model.0,
                    objective.states.as_ptr(),
                    objective.states.len().try_into()?,
                    LEARNING_RATE,
                    ends.as_ptr(),
                    ends.len().try_into()?,
                    differentiate,
                    (objective as *mut Objective<'_>).cast(),
                    &mut metrics,
                )
            };
            if let Some(error) = objective.error.take() {
                return Err(error.into());
            }
            check(status)?;
            if metrics.parents as usize != objective.states.len()
                || objective.pairs == 0
                || !objective.loss.is_finite()
            {
                return Err("incomplete or non-finite cutoff backpropagation".into());
            }
            loss += objective.loss;
            pairs += objective.pairs;
            seconds += metrics.seconds;
            if index == 0 || (index + 1) % 25 == 0 {
                println!(
                    "epoch={epoch} puzzles={}/{} training_seconds={seconds:.3}",
                    index + 1,
                    streams.len()
                );
            }
        }
        let mean_loss = loss / active_frontiers as f64;
        let val = run_search(&validation, &format!("validation_epoch_{epoch}"))?;
        let key = validation_key(val.solved, val.optimal, val.excess, val.closest_sum);
        if best
            .as_ref()
            .map_or(true, |(_, previous, _)| key > *previous)
        {
            let weights = model.weights()?;
            write_weights(&out.join("beam_best.f32le"), &weights)?;
            best = Some((epoch, key, weights));
        }
        writeln!(
            epoch_log,
            "{epoch},{},{children},{active_frontiers},{pairs},{mean_loss:.9},{seconds:.9},{},{},{}",
            streams.len(),
            val.solved,
            val.optimal,
            val.closest_sum
        )?;
        epoch_log.flush()?;
        println!("epoch={epoch} pair_loss={mean_loss:.6} pairs={pairs} validation_solved={}/{} closest_sum={}", val.solved, validation.len(), val.closest_sum);
    }

    let (best_epoch, _, weights) = best.ok_or("no trained checkpoint")?;
    let recurrent = unsafe { super::beam_recurrent_parameter_count() };
    let changed = |range: Range<usize>| {
        initial[range.clone()]
            .iter()
            .zip(&weights[range])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    let internal_changed = changed(0..recurrent);
    let other_changed = changed(recurrent..weights.len());
    if internal_changed == 0 || other_changed == 0 {
        return Err("expected updates in both recurrent and non-recurrent parameters".into());
    }
    model.restore(&weights)?;
    let test_after = run_search(&test, "test_after")?;
    test_frontiers(&model, teacher, out, "after")?;
    write_summary(
        out,
        &[("before", &test_before), ("after", &test_after)],
        test.len(),
    )?;
    writeln!(
        fs::OpenOptions::new().append(true).open(out.join("run.txt"))?,
        "best_epoch={best_epoch}\nupdated_recurrent_values={internal_changed}\nupdated_other_values={other_changed}\nvalidation_before_solved={}\nvalidation_before_closest_sum={}",
        val_before.solved, val_before.closest_sum,
    )?;
    println!("best_epoch={best_epoch} test_solved={}/{} recurrent_changed={internal_changed} other_changed={other_changed}", test_after.solved, test.len());
    Ok(())
}
