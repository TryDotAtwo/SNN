use super::frontier_history_decode;
use super::frontier_sibling_fit::Pairs;
use super::frontier_training::{held_out_states, BUDGET, WIDTH};
use super::sibling_history_panel;
use super::sibling_spike_metrics::SiblingMetrics;
use super::{
    check, evaluate, read_weights, write_summary, write_weights, Aggregate, Model, Result, State,
    TrainMetrics, MASKED_TARGET, MOVES, SEED,
};
use crate::puzzle::{Child, Distances, Puzzle, Split};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::slice;

const TICKS: u32 = 100;
const EPOCHS: usize = 3;
const LEARNING_RATE: f32 = 0.0003;
const TAPE_CHILDREN: usize = WIDTH * MOVES;
const SCORE_ONLY: i32 = 2;

type ScoreAdjoint = unsafe extern "C" fn(*mut c_void, u32, u32, *const f32, *mut f32) -> i32;

extern "C" {
    fn beam_train_stream_adjoint(
        model: *mut c_void,
        states: *const State,
        count: u32,
        reset: i32,
        lr: f32,
        chunk_ends: *const u32,
        chunks: u32,
        objective: ScoreAdjoint,
        context: *mut c_void,
        metrics: *mut TrainMetrics,
    ) -> i32;
    fn beam_stream_ticks(model: *mut c_void) -> u64;
}

struct Stream {
    ticks: u64,
}

impl Stream {
    fn reset(&self) -> bool {
        self.ticks == 0
    }

    fn advance(&mut self, model: &Model, children: usize) -> Result<()> {
        let expected = self.ticks + children as u64 * u64::from(TICKS);
        let actual = unsafe { beam_stream_ticks(model.0) };
        if actual != expected {
            return Err(
                format!("beam state clock: expected {expected} ticks, got {actual}").into(),
            );
        }
        self.ticks = actual;
        Ok(())
    }

    fn score(&mut self, model: &Model, states: &[State]) -> Result<Vec<f32>> {
        let mut packed = [0.0; TAPE_CHILDREN * MOVES];
        let packed = &mut packed[..states.len() * MOVES];
        model.score(states, self.reset(), packed)?;
        self.advance(model, states.len())?;
        Ok(packed
            .chunks_exact(MOVES)
            .map(|channels| channels[0])
            .collect())
    }
}

struct Feedback<'a> {
    pairs: &'a Pairs,
    scores: &'a mut [f32],
    loss: Option<f64>,
}

unsafe extern "C" fn differentiate(
    context: *mut c_void,
    first: u32,
    count: u32,
    scores: *const f32,
    adjoints: *mut f32,
) -> i32 {
    let feedback = &mut *context.cast::<Feedback<'_>>();
    if first != 0 || count as usize != feedback.scores.len() {
        return 1;
    }
    let scores = slice::from_raw_parts(scores, count as usize);
    if !scores.iter().all(|score| score.is_finite()) {
        return 1;
    }
    feedback.scores.copy_from_slice(scores);
    if feedback.pairs.is_empty() {
        feedback.loss = Some(0.0);
        return SCORE_ONLY;
    }
    let adjoints = slice::from_raw_parts_mut(adjoints, count as usize);
    adjoints.fill(0.0);
    feedback.loss = Some(feedback.pairs.evaluate(scores, Some(adjoints)));
    0
}

fn learn(
    stream: &mut Stream,
    model: &Model,
    states: &[State],
    pairs: &Pairs,
) -> Result<(Vec<f32>, f64, f64)> {
    let count = u32::try_from(states.len())?;
    let mut scores = vec![0.0; states.len()];
    let mut feedback = Feedback {
        pairs,
        scores: &mut scores,
        loss: None,
    };
    let mut metrics = TrainMetrics::default();
    check(unsafe {
        beam_train_stream_adjoint(
            model.0,
            states.as_ptr(),
            count,
            i32::from(stream.reset()),
            LEARNING_RATE,
            &count,
            1,
            differentiate,
            (&mut feedback as *mut Feedback<'_>).cast(),
            &mut metrics,
        )
    })?;
    let loss = feedback.loss.ok_or("missing own-frontier objective")?;
    if metrics.parents != count || !loss.is_finite() {
        return Err("incomplete or non-finite own-frontier training".into());
    }
    stream.advance(model, states.len())?;
    Ok((scores, loss, metrics.seconds))
}

fn evaluate_stream(
    model: &Model,
    test: &[Puzzle],
    distances: &Distances,
    report: impl Write,
) -> Result<(Aggregate, u64)> {
    let mut stream = Stream { ticks: 0 };
    let result = evaluate(
        |children, _| {
            let states: Vec<_> = children.iter().map(|child| child.state).collect();
            stream.score(model, &states)
        },
        test,
        distances,
        WIDTH,
        BUDGET,
        report,
    )?;
    Ok((result, stream.ticks))
}

fn supervision(
    children: &[Child],
    distances: &Distances,
    masked: &std::collections::HashSet<State>,
) -> Vec<u8> {
    children
        .chunks_exact(MOVES)
        .flat_map(|group| {
            if group.iter().any(|child| masked.contains(&child.state)) {
                [MASKED_TARGET; MOVES]
            } else {
                std::array::from_fn(|index| distances.get(group[index].state))
            }
        })
        .collect()
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [teacher, checkpoint, output] = args else {
        return Err("usage: beam_train frontier-own-train TEACHER_DIR CHECKPOINT OUTPUT".into());
    };
    let panel = sibling_history_panel::load(Path::new(teacher))?;
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let puzzles = crate::puzzle::dataset(&distances);
    let masked = held_out_states(&puzzles);
    let train = panel
        .train
        .iter()
        .map(|episode| {
            puzzles
                .iter()
                .find(|puzzle| puzzle.split == Split::Train && puzzle.state == episode.puzzle)
                .copied()
                .ok_or("own-frontier training root absent in the pinned split")
        })
        .collect::<std::result::Result<Vec<Puzzle>, _>>()?;
    let test: Vec<_> = puzzles
        .iter()
        .filter(|puzzle| puzzle.split == Split::Test)
        .copied()
        .collect();
    let initial = read_weights(Path::new(checkpoint))?;
    let eval = Model::random_sequence(TICKS, TAPE_CHILDREN)?;
    eval.restore(&initial)?;

    let mut history = BufWriter::new(File::create(output.join("cross_puzzle_history.csv"))?);
    writeln!(history, "{}", frontier_history_decode::CSV_HEADER)?;
    let (before, test_ticks_before) = evaluate_stream(
        &eval,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_before.csv"))?),
    )?;
    println!(
        "own frontier before training: solved={}/{} ticks={test_ticks_before}",
        before.solved,
        test.len()
    );
    frontier_history_decode::probe(&eval, &panel, "before", &mut history)?;
    history.flush()?;
    drop(eval);

    let model = Model::random_sequence(TICKS, TAPE_CHILDREN)?;
    model.restore(&initial)?;
    let mut stream = Stream { ticks: 0 };
    let mut epochs = BufWriter::new(File::create(output.join("epochs.csv"))?);
    let mut boundaries = BufWriter::new(File::create(output.join("stream_boundaries.csv"))?);
    writeln!(
        epochs,
        "epoch,first_tick,end_tick,puzzles,solved,closest_distance_sum,expanded,generated,updates,strict_pairs,pair_accuracy,best_child,mean_pair_loss,training_seconds"
    )?;
    writeln!(boundaries, "epoch,puzzle_index,first_tick,reset")?;
    for epoch in 1..=EPOCHS {
        let first_tick = stream.ticks;
        let mut updates = 0;
        let mut puzzle_index = 0;
        let mut loss = 0.0;
        let mut seconds = 0.0;
        let mut ranking = SiblingMetrics::default();
        let aggregate = evaluate(
            |children, first| {
                if first {
                    writeln!(
                        boundaries,
                        "{epoch},{puzzle_index},{},{}",
                        stream.ticks,
                        u8::from(stream.reset())
                    )?;
                    boundaries.flush()?;
                    puzzle_index += 1;
                }
                let states: Vec<_> = children.iter().map(|child| child.state).collect();
                let labels = supervision(children, &distances, &masked);
                let pairs = Pairs::new(&labels)?;
                let (scores, step_loss, step_seconds) =
                    learn(&mut stream, &model, &states, &pairs)?;
                updates += usize::from(!pairs.is_empty());
                loss += step_loss;
                seconds += step_seconds;
                for (scores, labels) in scores.chunks_exact(MOVES).zip(labels.chunks_exact(MOVES)) {
                    ranking.observe(scores.try_into()?, labels.try_into()?)?;
                }
                Ok(scores)
            },
            &train,
            &distances,
            WIDTH,
            BUDGET,
            BufWriter::new(File::create(
                output.join(format!("train_epoch_{epoch}.csv")),
            )?),
        )?;
        if ranking.pairs == 0 || puzzle_index != train.len() {
            return Err("missing training supervision or stream boundary".into());
        }
        let pair_accuracy = ranking.pair_credit / ranking.pairs as f64;
        let best_child = ranking.best_credit / ranking.triplets as f64;
        let mean_loss = loss / ranking.pairs as f64;
        writeln!(
            epochs,
            "{epoch},{first_tick},{},{},{},{},{},{},{updates},{},{pair_accuracy:.8},{best_child:.8},{mean_loss:.8},{seconds:.6}",
            stream.ticks,
            train.len(),
            aggregate.solved,
            aggregate.closest_sum,
            aggregate.expanded,
            aggregate.generated,
            ranking.pairs,
        )?;
        epochs.flush()?;
        println!("own frontier epoch {epoch}/{EPOCHS}: solved={}/{} strict_pairs={} pair_accuracy={pair_accuracy:.4} updates={updates} ticks={first_tick}..{} training_s={seconds:.2}", aggregate.solved, train.len(), ranking.pairs, stream.ticks);
    }

    let weights = model.weights()?;
    write_weights(&output.join("beam_own_final.f32le"), &weights)?;
    drop(model);
    let eval = Model::random_sequence(TICKS, TAPE_CHILDREN)?;
    eval.restore(&weights)?;
    let (after, test_ticks_after) = evaluate_stream(
        &eval,
        &test,
        &distances,
        BufWriter::new(File::create(output.join("test_after.csv"))?),
    )?;
    frontier_history_decode::probe(&eval, &panel, "after", &mut history)?;
    history.flush()?;
    write_summary(
        output,
        &[("before", &before), ("after", &after)],
        test.len(),
    )?;
    fs::write(
        output.join("run.txt"),
        format!(
            "seed={SEED}\nticks_per_child={TICKS}\ncheckpoint={checkpoint}\nlearning_rate={LEARNING_RATE}\nepochs={EPOCHS}\ntrain_puzzles={}\ntest_puzzles={}\nwidth={WIDTH}\nbudget={BUDGET}\nreset=first_batch_of_entire_stream\nbackward=current_frontier_only\nloss=mean_logistic_strict_sibling_pair\npolicy=snn_score_dedup_topk\ntrain_ticks={}\ntest_ticks_before={test_ticks_before}\ntest_ticks_after={test_ticks_after}\n",
            train.len(),
            test.len(),
            stream.ticks,
        ),
    )?;
    println!(
        "own frontier after training: solved={}/{} ticks={test_ticks_after}",
        after.solved,
        test.len()
    );
    Ok(())
}
