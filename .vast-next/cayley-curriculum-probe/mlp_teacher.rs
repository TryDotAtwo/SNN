use super::{
    puzzle, state_id, zero_like, Adam, Beam, Distances, Mlp, Puzzle, Result, Rng, Split, State,
    BATCH, BUDGET, WIDTH,
};
use std::cmp::Reverse;
use std::collections::{HashSet, VecDeque};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const DEFAULT_EPOCHS: usize = 96;

fn labeled_states(
    distances: &Distances,
    panel: &[Puzzle],
) -> (Vec<(State, u8)>, HashSet<State>) {
    let withheld: HashSet<_> = panel
        .iter()
        .filter(|entry| entry.split != Split::Train)
        .flat_map(|entry| {
            std::iter::once(entry.state).chain(puzzle::moves(entry.state).map(|(_, child)| child))
        })
        .collect();
    let mut seen = vec![false; puzzle::STATE_COUNT];
    let mut queue = VecDeque::from([puzzle::GOAL]);
    seen[puzzle::rank(puzzle::GOAL)] = true;
    let mut examples = Vec::with_capacity(puzzle::STATE_COUNT - withheld.len());
    while let Some(state) = queue.pop_front() {
        if !withheld.contains(&state) {
            examples.push((state, distances.get(state)));
        }
        for (_, child) in puzzle::moves(state) {
            let seen = &mut seen[puzzle::rank(child)];
            if !*seen {
                *seen = true;
                queue.push_back(child);
            }
        }
    }
    (examples, withheld)
}

fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        // TopSpin fits into the exact integer range of the shared 24-bit RNG.
        let uniform = (rng.symmetric() + 1.0) * 0.5;
        items.swap(i, (uniform * (i + 1) as f32) as usize);
    }
}

#[derive(Default)]
pub(super) struct Stats {
    pub(super) puzzles: usize,
    pub(super) solved: usize,
    pub(super) optimal: usize,
    pub(super) closest_sum: usize,
    pub(super) excess_moves: usize,
    pub(super) expanded: usize,
    pub(super) generated: usize,
    max_children: usize,
}

impl Stats {
    fn quality(&self) -> (usize, usize, Reverse<usize>) {
        (self.solved, self.optimal, Reverse(self.closest_sum))
    }
}

type LayerWriter<'a> = Option<&'a mut dyn Write>;

pub(super) fn search(
    mut score: impl FnMut(State, bool) -> f32,
    distances: &Distances,
    entries: impl Iterator<Item = Puzzle>,
    mut frontiers: LayerWriter<'_>,
    mut manifest: LayerWriter<'_>,
) -> Result<Stats> {
    let mut stats = Stats::default();
    for entry in entries {
        let start = state_id(entry.state);
        let mut beam = Beam::new(entry.state, WIDTH, BUDGET);
        let mut layer_count = 0;
        let mut closest = entry.distance;
        while let Some(children) = beam.next_layer() {
            let predictions: Vec<_> = children
                .iter()
                .enumerate()
                .map(|(i, child)| score(child.state, layer_count == 0 && i == 0))
                .collect();
            for (i, (child, &score)) in children.iter().zip(&predictions).enumerate() {
                let exact = distances.get(child.state);
                closest = closest.min(exact);
                if let Some(out) = frontiers.as_deref_mut() {
                    writeln!(
                        out,
                        "{start},{layer_count},{i},{},{},{},{exact},{WIDTH},{score}",
                        state_id(child.state),
                        state_id(child.parent),
                        child.flip
                    )?;
                }
            }
            beam.apply_scores(&predictions);
            layer_count += 1;
        }
        let result = beam.result();
        let solved = result.path.is_some();
        let optimal = result
            .path
            .as_ref()
            .map_or(false, |path| path.len() == usize::from(entry.distance));
        if let Some(path) = &result.path {
            let end = path
                .iter()
                .fold(entry.state, |state, &move_id| puzzle::apply_move(state, move_id));
            if end != puzzle::GOAL || path.len() < usize::from(entry.distance) {
                return Err(format!("invalid recovered solution for {start}").into());
            }
            stats.excess_moves += path.len() - usize::from(entry.distance);
        }
        if let Some(out) = manifest.as_deref_mut() {
            writeln!(
                out,
                "{start},{},{},{},{layer_count},{},{},{closest}",
                entry.distance,
                u8::from(solved),
                u8::from(optimal),
                result.expanded,
                result.generated
            )?;
        }
        stats.puzzles += 1;
        stats.solved += usize::from(solved);
        stats.optimal += usize::from(optimal);
        stats.closest_sum += usize::from(closest);
        stats.expanded += result.expanded;
        stats.generated += result.generated;
        stats.max_children = stats.max_children.max(result.generated);
    }
    Ok(stats)
}

pub(super) fn checkpoint(path: &Path, model: &Mlp) -> Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for layer in &model.0 {
        for &value in &layer.values {
            file.write_all(&value.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let usage = "usage: mlp_control --teacher OUTPUT [EPOCHS]";
    let out = args.next().ok_or(usage)?;
    let out = Path::new(&out);
    let epochs: usize = args
        .next()
        .map(|value| value.into_string().map_err(|_| usage)?.parse().map_err(|_| usage))
        .transpose()?
        .unwrap_or(DEFAULT_EPOCHS);
    if epochs == 0 || args.next().is_some() {
        return Err(usage.into());
    }
    fs::create_dir_all(out)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let (mut examples, withheld) = labeled_states(&distances, &panel);
    let validation = || {
        panel
            .iter()
            .copied()
            .filter(|entry| entry.split == Split::Validation)
    };

    let mut model = Mlp::random();
    let mut optimizer = Adam::new(&model);
    let mut gradient = zero_like(&model);
    let mut shuffle_rng = Rng(super::SEED + 1);
    let mut history = BufWriter::new(File::create(out.join("teacher_epochs.csv"))?);
    writeln!(
        history,
        "epoch,train_examples,mse_steps_squared,seconds,validation_solved,validation_optimal,validation_closest_sum"
    )?;
    let mut best: Option<(usize, Mlp, Stats)> = None;
    for epoch in 1..=epochs {
        let start = Instant::now();
        shuffle(&mut examples, &mut shuffle_rng);
        let mut loss = 0.0;
        for batch in examples.chunks(BATCH) {
            for grad in &mut gradient {
                grad.fill(0.0);
            }
            for &(state, exact) in batch {
                loss += model.accumulate(state, exact, &mut gradient);
            }
            optimizer.update(&mut model, &gradient, batch.len());
        }
        let seconds = start.elapsed().as_secs_f64();
        let stats = search(|state, _| model.score(state), &distances, validation(), None, None)?;
        writeln!(
            history,
            "{epoch},{},{:.8},{seconds:.6},{},{},{}",
            examples.len(),
            loss / examples.len() as f64,
            stats.solved,
            stats.optimal,
            stats.closest_sum
        )?;
        history.flush()?;
        if best.as_ref().map_or(true, |(_, _, previous)| {
            stats.quality() > previous.quality()
        }) {
            println!(
                "epoch={epoch} validation_solved={}/{} optimal={}",
                stats.solved, stats.puzzles, stats.optimal
            );
            best = Some((epoch, model.clone(), stats));
        }
    }
    let (epoch, model, _) = best.ok_or("no MLP checkpoint selected")?;
    checkpoint(&out.join("teacher.f32le"), &model)?;
    fs::write(
        out.join("teacher_run.txt"),
        format!(
            "graph={}\nseed={}\ninput=one_hot_state\nshape=64,128,64,1\nlabel=exact_bfs_distance\ntrain_examples={}\nexcluded_supervision_states={}\nselection=validation_solved_then_optimal_then_closest_sum\nselected_epoch={epoch}\nwidth={WIDTH}\nparent_budget={BUDGET}\n",
            puzzle::GRAPH_NAME,
            super::SEED,
            examples.len(),
            withheld.len()
        ),
    )?;
    let mut summary = BufWriter::new(File::create(out.join("teacher_summary.csv"))?);
    writeln!(
        summary,
        "split,puzzles,solved,optimal,closest_distance_sum,expanded,children,max_children_per_puzzle"
    )?;
    for split in [Split::Train, Split::Validation, Split::Test] {
        let mut frontiers = BufWriter::new(File::create(out.join(format!("{split}_frontiers.csv")))?);
        let mut manifest = BufWriter::new(File::create(out.join(format!("{split}_manifest.csv")))?);
        writeln!(
            frontiers,
            "puzzle,layer,child_index,state,parent,move_id,exact_distance,width,teacher_score"
        )?;
        writeln!(
            manifest,
            "state,exact_distance,solved,optimal,layers,expanded,children,closest_distance"
        )?;
        let stats = search(
            |state, _| model.score(state),
            &distances,
            panel.iter().copied().filter(|entry| entry.split == split),
            Some(&mut frontiers),
            Some(&mut manifest),
        )?;
        frontiers.flush()?;
        manifest.flush()?;
        writeln!(
            summary,
            "{split},{},{},{},{},{},{},{}",
            stats.puzzles,
            stats.solved,
            stats.optimal,
            stats.closest_sum,
            stats.expanded,
            stats.generated,
            stats.max_children
        )?;
        println!(
            "{split} solved={}/{} optimal={} children={} max_children={}",
            stats.solved, stats.puzzles, stats.optimal, stats.generated, stats.max_children
        );
    }
    summary.flush()?;
    Ok(())
}
