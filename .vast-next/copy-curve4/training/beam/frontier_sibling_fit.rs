use super::sibling_history_panel::{self, HistoryCase, TrainingEpisode, CHILDREN};
use super::sibling_spike_metrics::SiblingMetrics;
use super::{
    check, read_weights, write_weights, Model, Result, State, TrainMetrics, MASKED_TARGET, MOVES,
    SEED,
};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::slice;

const TICKS: u32 = 100;
const EPOCHS: usize = 12;
const LEARNING_RATE: f32 = 0.001;
const MOVES_PER_SCORE: f64 = 16.0;
const SIBLING_PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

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

pub(super) struct Pairs(Vec<(usize, usize)>);

impl Pairs {
    pub(super) fn new(targets: &[u8]) -> Result<Self> {
        if !targets.len().is_multiple_of(MOVES) {
            return Err("expected complete sibling triples".into());
        }
        let mut pairs = Vec::new();
        for (group, targets) in targets.chunks_exact(MOVES).enumerate() {
            if targets.contains(&MASKED_TARGET) {
                continue;
            }
            let start = group * MOVES;
            for (a, b) in SIBLING_PAIRS {
                match targets[a].cmp(&targets[b]) {
                    std::cmp::Ordering::Less => pairs.push((start + a, start + b)),
                    std::cmp::Ordering::Greater => pairs.push((start + b, start + a)),
                    std::cmp::Ordering::Equal => {}
                }
            }
        }
        Ok(Self(pairs))
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn evaluate(&self, scores: &[f32], mut adjoints: Option<&mut [f32]>) -> f64 {
        if self.is_empty() {
            return 0.0;
        }
        let mut loss = 0.0;
        let scale = MOVES_PER_SCORE / self.len() as f64;
        for &(near, far) in &self.0 {
            let gap = MOVES_PER_SCORE * (f64::from(scores[near]) - f64::from(scores[far]));
            let residual = (-gap.abs()).exp();
            loss += gap.max(0.0) + residual.ln_1p();
            if let Some(gradient) = adjoints.as_deref_mut() {
                let sigmoid = if gap >= 0.0 { 1.0 } else { residual } / (1.0 + residual);
                let derivative = (scale * sigmoid) as f32;
                gradient[near] += derivative;
                gradient[far] -= derivative;
            }
        }
        loss
    }
}

struct Objective {
    pairs: Pairs,
    pair_loss_sum: Option<f64>,
}

impl Objective {
    fn new(targets: &[u8]) -> Result<Self> {
        let pairs = Pairs::new(targets)?;
        if targets.len() != CHILDREN || pairs.is_empty() {
            return Err("invalid sibling training episode size or pair count".into());
        }
        Ok(Self {
            pairs,
            pair_loss_sum: None,
        })
    }
}

unsafe extern "C" fn differentiate(
    context: *mut c_void,
    first: u32,
    count: u32,
    scores: *const f32,
    adjoints: *mut f32,
) -> i32 {
    if first != 0 || count as usize != CHILDREN {
        return 1;
    }
    let objective = &mut *context.cast::<Objective>();
    let scores = slice::from_raw_parts(scores, count as usize);
    if !scores.iter().all(|score| score.is_finite()) {
        return 1;
    }
    let adjoints = slice::from_raw_parts_mut(adjoints, count as usize);
    adjoints.fill(0.0);
    objective.pair_loss_sum = Some(objective.pairs.evaluate(scores, Some(adjoints)));
    0
}

fn score(model: &Model, states: &[State]) -> Result<[f32; CHILDREN]> {
    if states.len() != CHILDREN {
        return Err("expected a 24-child replay".into());
    }
    let mut scores = [0.0; CHILDREN * MOVES];
    model.score(states, true, &mut scores)?;
    Ok(std::array::from_fn(|index| scores[index * MOVES]))
}

fn fit_episode(
    model: &Model,
    episode: &TrainingEpisode,
    objective: &mut Objective,
) -> Result<(f64, f64)> {
    let count = u32::try_from(episode.states.len())?;
    let mut metrics = TrainMetrics::default();
    objective.pair_loss_sum = None;
    check(unsafe {
        beam_train_sequence_adjoint(
            model.0,
            episode.states.as_ptr(),
            count,
            LEARNING_RATE,
            &count,
            1,
            differentiate,
            (objective as *mut Objective).cast(),
            &mut metrics,
        )
    })?;
    let loss = objective.pair_loss_sum.ok_or("missing sibling objective")?;
    if metrics.parents != count || !loss.is_finite() {
        return Err("incomplete or non-finite sibling training".into());
    }
    Ok((loss, metrics.seconds))
}

fn log_epoch(
    model: &Model,
    train: &[TrainingEpisode],
    objectives: &[Objective],
    epoch: usize,
    updated_loss: Option<f64>,
    seconds: f64,
    report: &mut impl Write,
) -> Result<()> {
    let mut ranking = SiblingMetrics::default();
    let mut loss = 0.0;
    for (episode, objective) in train.iter().zip(objectives) {
        let scores = score(model, &episode.states)?;
        loss += objective.pairs.evaluate(&scores, None);
        for (scores, targets) in scores
            .chunks_exact(MOVES)
            .zip(episode.targets.chunks_exact(MOVES))
        {
            ranking.observe(scores.try_into()?, targets.try_into()?)?;
        }
    }
    let pairs = ranking.pairs as f64;
    let accuracy = ranking.pair_credit / pairs;
    let best = ranking.best_credit / ranking.triplets as f64;
    let updated_loss = updated_loss.map_or(String::new(), |value| format!("{:.8}", value / pairs));
    let loss = loss / pairs;
    writeln!(
        report,
        "{epoch},{},{},{loss:.8},{updated_loss},{accuracy:.8},{best:.8},{seconds:.6}",
        ranking.triplets, ranking.pairs
    )?;
    report.flush()?;
    println!("epoch={epoch} train_pair={accuracy:.4} train_best={best:.4} loss={loss:.5} gpu_s={seconds:.3}");
    Ok(())
}

#[derive(Default)]
struct Agreement {
    pairs: usize,
    flips: usize,
    ties_changed: usize,
}

impl Agreement {
    fn observe(&mut self, reference: [f32; MOVES], other: [f32; MOVES], target: [u8; MOVES]) {
        for (a, b) in SIBLING_PAIRS {
            if target[a] == target[b] {
                continue;
            }
            let first = reference[a] - reference[b];
            let second = other[a] - other[b];
            self.pairs += 1;
            self.flips += usize::from(first < 0.0 && second > 0.0 || first > 0.0 && second < 0.0);
            self.ties_changed += usize::from((first == 0.0) != (second == 0.0));
        }
    }
}

fn board_text(board: State) -> String {
    board
        .into_iter()
        .map(|value| char::from(b'0' + value))
        .collect()
}

fn log_history(
    model: &Model,
    cases: &[HistoryCase],
    stage: &str,
    split: &str,
    summary: &mut impl Write,
    trace: &mut impl Write,
) -> Result<()> {
    let mut rankings = [SiblingMetrics::default(); 3];
    let mut agreements = [Agreement::default(), Agreement::default()];
    for (case_index, case) in cases.iter().enumerate() {
        let mut suffix = [[0.0; MOVES]; 3];
        for (index, states) in [&case.a, &case.a, &case.b].into_iter().enumerate() {
            suffix[index] = score(model, states)?[CHILDREN - MOVES..].try_into()?;
            rankings[index].observe(suffix[index], case.target)?;
            for (child, value) in suffix[index].into_iter().enumerate() {
                writeln!(
                    trace,
                    "{stage},{split},{case_index},{},{},{},{},{},{},{},{value:.9}",
                    ["A", "A_repeat", "B"][index],
                    board_text(case.puzzle),
                    board_text(case.alternate_puzzle),
                    board_text(case.parent),
                    child,
                    board_text(states[CHILDREN - MOVES + child]),
                    case.target[child],
                )?;
            }
        }
        agreements[0].observe(suffix[0], suffix[1], case.target);
        agreements[1].observe(suffix[0], suffix[2], case.target);
    }
    for (index, name) in ["A_repeat", "B"].into_iter().enumerate() {
        let (reference, other) = (rankings[0], rankings[index + 1]);
        let agreement = &agreements[index];
        writeln!(
            summary,
            "{stage},{split},{name},{},{},{:.8},{:.8},{:.8},{:.8},{},{}",
            reference.triplets,
            agreement.pairs,
            reference.pair_credit / reference.pairs as f64,
            other.pair_credit / other.pairs as f64,
            reference.best_credit / reference.triplets as f64,
            other.best_credit / other.triplets as f64,
            agreement.flips,
            agreement.ties_changed,
        )?;
    }
    summary.flush()?;
    trace.flush()?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [teacher, checkpoint, output] = args else {
        return Err("usage: beam_train frontier-sibling-fit TEACHER_DIR CHECKPOINT OUTPUT".into());
    };
    let panel = sibling_history_panel::load(Path::new(teacher))?;
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let mut objectives = panel
        .train
        .iter()
        .map(|episode| Objective::new(&episode.targets))
        .collect::<Result<Vec<_>>>()?;
    let pairs: usize = objectives
        .iter()
        .map(|objective| objective.pairs.len())
        .sum();
    let model = Model::random_sequence(TICKS, CHILDREN)?;
    let initial = read_weights(Path::new(checkpoint))?;
    model.restore(&initial)?;
    let mut epochs = BufWriter::new(File::create(output.join("epochs.csv"))?);
    let mut history = BufWriter::new(File::create(output.join("history.csv"))?);
    let mut scores = BufWriter::new(File::create(output.join("history_scores.csv"))?);
    writeln!(epochs, "epoch,train_triplets,train_strict_pairs,train_replay_pair_loss,online_pair_loss,train_pair_accuracy,train_best_child,training_seconds")?;
    writeln!(history, "stage,split,compared_to_A,triplets,strict_pairs,A_pair_accuracy,other_pair_accuracy,A_best_child,other_best_child,order_flips,changed_ties")?;
    writeln!(scores, "stage,split,case,history,puzzle,alternate_puzzle,parent,move_id,state,exact_distance,score")?;
    fs::write(
        output.join("run.txt"),
        format!(
            "seed={SEED}\nticks={TICKS}\ncheckpoint={checkpoint}\nlearning_rate={LEARNING_RATE}\nepochs={EPOCHS}\ntrain_episodes={}\nchildren_per_episode={CHILDREN}\ntrain_strict_pairs_per_epoch={pairs}\ntrain_history_cases={}\ntest_history_cases={}\nreset=episode_start_only\nbackward=whole_episode\nloss=mean_logistic_strict_sibling_pair\n",
            panel.train.len(),
            panel.train_history.len(),
            panel.held_out.len(),
        ),
    )?;

    let mut manifest = BufWriter::new(File::create(output.join("train_streams.csv"))?);
    writeln!(manifest, "episode,puzzle,child_index,state,target")?;
    for (index, episode) in panel.train.iter().enumerate() {
        for (child, (&state, &target)) in episode.states.iter().zip(&episode.targets).enumerate() {
            writeln!(
                manifest,
                "{index},{},{child},{},{target}",
                board_text(episode.puzzle),
                board_text(state)
            )?;
        }
    }
    manifest.flush()?;
    log_epoch(&model, &panel.train, &objectives, 0, None, 0.0, &mut epochs)?;
    log_history(
        &model,
        &panel.train_history,
        "before",
        "train",
        &mut history,
        &mut scores,
    )?;
    log_history(
        &model,
        &panel.held_out,
        "before",
        "test",
        &mut history,
        &mut scores,
    )?;
    for epoch in 1..=EPOCHS {
        let mut loss = 0.0;
        let mut seconds = 0.0;
        for (episode, objective) in panel.train.iter().zip(&mut objectives) {
            let (result, elapsed) = fit_episode(&model, episode, objective)?;
            loss += result;
            seconds += elapsed;
        }
        log_epoch(
            &model,
            &panel.train,
            &objectives,
            epoch,
            Some(loss),
            seconds,
            &mut epochs,
        )?;
    }
    let final_weights = model.weights()?;
    write_weights(&output.join("beam_sibling_final.f32le"), &final_weights)?;
    log_history(
        &model,
        &panel.train_history,
        "after",
        "train",
        &mut history,
        &mut scores,
    )?;
    log_history(
        &model,
        &panel.held_out,
        "after",
        "test",
        &mut history,
        &mut scores,
    )?;
    Ok(())
}
