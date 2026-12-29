use super::frontier_training::{held_out_states, BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Puzzle, Split, GOAL};
use super::{
    check, evaluate, read_weights, write_summary, write_weights, Aggregate, Model, Result, State,
    TrainMetrics, MASKED_TARGET, MOVES, SEED,
};
use std::collections::HashSet;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::ptr;

const TICKS: u32 = 100;
const EPOCHS: usize = 2;
const ROOTS_PER_DEPTH: usize = 8;
const LEARNING_RATE: f32 = 0.0003;

#[repr(C)]
#[derive(Default)]
struct PulseReceipt {
    clean_parent_forwards: u64,
    pulse_ticks: u32,
    silent_ticks: u32,
    active_regions_per_pulse: u32,
}

extern "C" {
    fn beam_parent_pulse(
        model: *mut c_void,
        states: *const State,
        count: u32,
        distances: *const [u8; MOVES],
        lr: f32,
        out_scores: *mut f32,
        out: *mut TrainMetrics,
    ) -> i32;
    fn beam_parent_pulse_receipt(model: *mut c_void, out: *mut PulseReceipt) -> i32;
}

fn score(
    model: &Model,
    children: &[Child],
    targets: Option<&[[u8; MOVES]]>,
) -> Result<(Vec<f32>, TrainMetrics)> {
    let mut states = Vec::with_capacity(children.len() / MOVES);
    let groups = children.chunks_exact(MOVES);
    if children.is_empty() || !groups.remainder().is_empty() {
        return Err("expected complete parent move groups".into());
    }
    for siblings in groups {
        let parent = siblings[0].parent;
        if siblings
            .iter()
            .enumerate()
            .any(|(move_id, child)| child.parent != parent || usize::from(child.flip) != move_id)
        {
            return Err("unexpected beam move order".into());
        }
        states.push(parent);
    }
    if targets.is_some_and(|targets| targets.len() != states.len()) {
        return Err("BFS labels do not match parent count".into());
    }
    let mut output = vec![0.0; children.len()];
    let mut metrics = TrainMetrics::default();
    check(unsafe {
        beam_parent_pulse(
            model.0,
            states.as_ptr(),
            states.len().try_into()?,
            targets.map_or(ptr::null(), |rows| rows.as_ptr()),
            if targets.is_some() {
                LEARNING_RATE
            } else {
                0.0
            },
            output.as_mut_ptr(),
            &mut metrics,
        )
    })?;
    if metrics.parents as usize != states.len()
        || !metrics.loss.is_finite()
        || output.iter().any(|score| !score.is_finite())
    {
        return Err("incomplete or non-finite parent pulse pass".into());
    }
    Ok((output, metrics))
}

fn targets(children: &[Child], distances: &Distances, masked: &HashSet<State>) -> Vec<[u8; MOVES]> {
    children
        .chunks_exact(MOVES)
        .map(|group| {
            std::array::from_fn(|index| {
                let child = &group[index];
                if masked.contains(&child.parent) || masked.contains(&child.state) {
                    MASKED_TARGET
                } else {
                    distances.get(child.state)
                }
            })
        })
        .collect()
}

#[derive(Default)]
struct Cutoffs {
    total: usize,
    retained_best: usize,
}

impl Cutoffs {
    fn observe(&mut self, children: &[Child], scores: &[f32], distances: &Distances) {
        if children.len() <= WIDTH || children.iter().any(|child| child.state == GOAL) {
            return;
        }
        let mut order: Vec<_> = (0..children.len()).collect();
        order.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
        let mut seen = HashSet::with_capacity(children.len());
        let mut unique = order
            .into_iter()
            .map(|index| children[index].state)
            .filter(|state| seen.insert(*state));
        let best_kept = unique
            .by_ref()
            .take(WIDTH)
            .map(|state| distances.get(state))
            .min()
            .expect("a nonempty frontier has at least one unique child");
        if let Some(best_pruned) = unique.map(|state| distances.get(state)).min() {
            self.total += 1;
            self.retained_best += usize::from(best_kept <= best_pruned);
        }
    }
}

fn test(
    model: &Model,
    roots: &[Puzzle],
    distances: &Distances,
    output: &Path,
    stage: &str,
) -> Result<(Aggregate, Cutoffs)> {
    let mut cutoffs = Cutoffs::default();
    let summary = evaluate(
        |children, _| {
            let (scores, _) = score(model, children, None)?;
            cutoffs.observe(children, &scores, distances);
            Ok(scores)
        },
        roots,
        distances,
        WIDTH,
        BUDGET,
        BufWriter::new(File::create(output.join(format!("test_{stage}.csv")))?),
    )?;
    println!(
        "parent pulse {stage}: solved={}/{} retained_best={}/{}",
        summary.solved,
        roots.len(),
        cutoffs.retained_best,
        cutoffs.total
    );
    Ok((summary, cutoffs))
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [checkpoint, output] = args else {
        return Err("usage: beam_train frontier-parent-pulse STATE_ONLY_CHECKPOINT OUTPUT".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let distances = Distances::new();
    let puzzles = puzzle::dataset(&distances);
    let masked = held_out_states(&puzzles);
    let train: Vec<_> = (14..=16)
        .flat_map(|depth| {
            puzzles
                .iter()
                .copied()
                .filter(move |puzzle| puzzle.split == Split::Train && puzzle.distance == depth)
                .take(ROOTS_PER_DEPTH)
        })
        .collect();
    let held_out: Vec<_> = puzzles
        .iter()
        .copied()
        .filter(|puzzle| puzzle.split == Split::Test)
        .collect();
    if train.len() != 3 * ROOTS_PER_DEPTH || held_out.len() != 20 {
        return Err("incomplete pulse benchmark split".into());
    }
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(checkpoint))?)?;
    fs::write(
        output.join("run.txt"),
        format!(
            "seed={SEED}\ncheckpoint={checkpoint}\nticks_per_parent={TICKS}\npulse_period=10\npulse_width=1\nreset=before_every_parent\ninput=parent_board\noutput=three_move_scores\nloss=exact_child_bfs_regression\ntraining_roots={}\nepochs={EPOCHS}\nlearning_rate={LEARNING_RATE}\nbeam_width={WIDTH}\nparent_budget={BUDGET}\n",
            train.len(),
        ),
    )?;
    let (before, before_cutoffs) = test(&model, &held_out, &distances, output, "before")?;
    let mut report = BufWriter::new(File::create(output.join("epochs.csv"))?);
    writeln!(
        report,
        "epoch,puzzles,solved,expanded,supervised_parents,mean_half_squared_loss,retained_best,cutoffs,training_seconds"
    )?;
    let mut training_parents = 0;
    for epoch in 1..=EPOCHS {
        let mut cutoffs = Cutoffs::default();
        let mut loss = 0.0;
        let mut seconds = 0.0;
        let mut supervised = 0;
        let result = evaluate(
            |children, _| {
                let targets = targets(children, &distances, &masked);
                let labeled = targets
                    .iter()
                    .filter(|group| group.iter().any(|&d| d != MASKED_TARGET))
                    .count();
                let (scores, metrics) = score(&model, children, Some(&targets))?;
                loss += metrics.loss * f64::from(metrics.parents);
                seconds += metrics.seconds;
                supervised += labeled;
                cutoffs.observe(children, &scores, &distances);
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
        if supervised == 0 {
            return Err("expected supervised parent boards".into());
        }
        training_parents += result.expanded;
        let mean_loss = loss / supervised as f64;
        writeln!(
            report,
            "{epoch},{},{},{},{supervised},{mean_loss:.8},{},{},{seconds:.6}",
            train.len(),
            result.solved,
            result.expanded,
            cutoffs.retained_best,
            cutoffs.total
        )?;
        report.flush()?;
        println!(
            "parent pulse epoch {epoch}/{EPOCHS}: solved={}/{} supervised={supervised} loss={mean_loss:.6} train_s={seconds:.2}",
            result.solved, train.len(),
        );
    }
    write_weights(&output.join("beam_parent_pulse.f32le"), &model.weights()?)?;
    let (after, after_cutoffs) = test(&model, &held_out, &distances, output, "after")?;
    let mut receipt = PulseReceipt::default();
    check(unsafe { beam_parent_pulse_receipt(model.0, &mut receipt) })?;
    if receipt.clean_parent_forwards
        != u64::try_from(training_parents + before.expanded + after.expanded)?
        || receipt.pulse_ticks != 10
        || receipt.silent_ticks != 90
        || receipt.active_regions_per_pulse != 8
    {
        return Err(
            "GPU parent pulse receipt did not match the training and search protocol".into(),
        );
    }
    let receipt =
        format!(
        "clean_parent_forwards={}\npulse_ticks={}\nsilent_ticks={}\nactive_regions_per_pulse={}\n",
        receipt.clean_parent_forwards, receipt.pulse_ticks, receipt.silent_ticks,
        receipt.active_regions_per_pulse,
    );
    fs::write(output.join("pulse_receipt.txt"), &receipt)?;
    print!("{receipt}");
    write_summary(
        output,
        &[("before", &before), ("after", &after)],
        held_out.len(),
    )?;
    let mut cutoffs = BufWriter::new(File::create(output.join("test_cutoffs.csv"))?);
    writeln!(cutoffs, "stage,cutoffs,retained_best")?;
    for (stage, stats) in [("before", before_cutoffs), ("after", after_cutoffs)] {
        writeln!(cutoffs, "{stage},{},{}", stats.total, stats.retained_best)?;
    }
    cutoffs.flush()?;
    Ok(())
}
