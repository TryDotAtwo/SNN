use super::frontier_cayley::{
    enable_fast_inference, enable_projection, restore_projection, score_scalar_boards, TICKS,
};
use super::frontier_parent_stream::beam_parent_stream;
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Child, Distances, Split, GOAL};
use super::{
    check, evaluate_with_history, read_weights, Model, Result, State, TrainMetrics, MOVES,
};
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::ptr;

const HISTORY: usize = 2;

struct Layer {
    children: Vec<Child>,
    eligible: Vec<usize>,
}

fn parent_scores(model: &Model, parents: &[State], reset: bool) -> Result<Vec<f32>> {
    let count = parents.len().try_into()?;
    let mut scores = vec![0.0; parents.len() * MOVES];
    let mut metrics = TrainMetrics::default();
    check(unsafe {
        beam_parent_stream(
            model.0,
            parents.as_ptr(),
            count,
            ptr::null(),
            0.0,
            i32::from(reset),
            scores.as_mut_ptr(),
            &mut metrics,
        )
    })?;
    if metrics.parents != count || scores.iter().any(|score| !score.is_finite()) {
        return Err("invalid fixed-frontier score batch".into());
    }
    Ok(scores)
}

fn restore(model: &Model, base: &str, projection: &str) -> Result<()> {
    model.restore(&read_weights(Path::new(base))?)?;
    enable_projection(model)?;
    restore_projection(model, &read_weights(Path::new(projection))?)
}

fn order(scores: &[f32], a: usize, b: usize) -> std::cmp::Ordering {
    scores[a].total_cmp(&scores[b]).then(a.cmp(&b))
}

fn best(scores: &[f32]) -> usize {
    (0..scores.len())
        .min_by(|&a, &b| order(scores, a, b))
        .unwrap()
}

fn report(
    out: &mut impl Write,
    name: &str,
    distances: &Distances,
    layers: &[Layer],
    predictions: &[f32],
    reference: &[f32],
) -> Result<()> {
    let mut offset = 0;
    let mut parents = 0;
    let mut best_correct = 0;
    let mut strict_pairs = 0;
    let mut correct_equivalent = 0.0;
    let mut layers_with_cutoff = 0;
    let mut best_retained = 0;
    let mut argmin_changed = 0;
    let mut frontier_regret = 0u32;
    let mut within_family_gap = 0.0;
    for layer in layers {
        let end = offset + layer.children.len();
        let layer_scores = &predictions[offset..end];
        let exact: Vec<_> = layer
            .children
            .iter()
            .map(|child| distances.get(child.state))
            .collect();
        for start in (0..layer.children.len()).step_by(MOVES) {
            let scores = &layer_scores[start..start + MOVES];
            let labels = &exact[start..start + MOVES];
            let winner = best(scores);
            let expected = best(&reference[offset + start..offset + start + MOVES]);
            let runner_up = (0..MOVES)
                .filter(|&i| i != winner)
                .min_by(|&a, &b| order(scores, a, b))
                .unwrap();
            parents += 1;
            argmin_changed += usize::from(winner != expected);
            best_correct += usize::from(labels[winner] == *labels.iter().min().unwrap());
            within_family_gap += f64::from(scores[runner_up] - scores[winner]);
            for a in 0..MOVES {
                for b in a + 1..MOVES {
                    if labels[a] == labels[b] {
                        continue;
                    }
                    strict_pairs += 1;
                    correct_equivalent += if scores[a] == scores[b] {
                        0.5
                    } else {
                        f64::from(u32::from(
                            (scores[a] < scores[b]) == (labels[a] < labels[b]),
                        ))
                    };
                }
            }
        }
        if !layer.children.iter().any(|child| child.state == GOAL) {
            let mut ranking = layer.eligible.clone();
            ranking.sort_unstable_by(|&a, &b| order(layer_scores, a, b));
            let mut seen = HashSet::new();
            let top: Vec<_> = ranking
                .iter()
                .copied()
                .filter(|&i| seen.insert(layer.children[i].state))
                .collect();
            if top.len() > WIDTH {
                layers_with_cutoff += 1;
                let oracle = top.iter().map(|&i| exact[i]).min().unwrap();
                let selected = top[..WIDTH].iter().map(|&i| exact[i]).min().unwrap();
                best_retained += usize::from(oracle == selected);
                frontier_regret += u32::from(selected - oracle);
            }
        }
        offset = end;
    }
    let mean_abs_score_shift = predictions
        .iter()
        .zip(reference)
        .map(|(&score, &baseline)| f64::from((score - baseline).abs()))
        .sum::<f64>()
        / predictions.len() as f64;
    writeln!(out, "{name},{parents},{best_correct},{strict_pairs},{correct_equivalent},{layers_with_cutoff},{best_retained},{frontier_regret},{argmin_changed},{mean_abs_score_shift:.9},{:.9}", within_family_gap / parents as f64)?;
    Ok(())
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection, scalar_base, scalar_projection] = args else {
        return Err("usage: beam_train frontier-parent-probe OUTPUT BASE PROJECTION SCALAR_BASE SCALAR_PROJECTION".into());
    };
    let model = Model::random_sequence(TICKS, WIDTH)?;
    restore(&model, base, projection)?;
    let distances = Distances::new();
    let validation: Vec<_> = puzzle::dataset(&distances)
        .into_iter()
        .filter(|puzzle| puzzle.split == Split::Validation)
        .collect();
    let mut layers = Vec::new();
    let mut recent = VecDeque::with_capacity(HISTORY);
    evaluate_with_history(
        |children, first| {
            if first {
                recent.clear();
            }
            let parents: Vec<_> = children.chunks_exact(MOVES).map(|s| s[0].parent).collect();
            if recent.len() == HISTORY {
                recent.pop_front();
            }
            recent.push_back(parents.clone());
            let eligible = children
                .iter()
                .enumerate()
                .filter(|(_, child)| !recent.iter().any(|past| past.contains(&child.state)))
                .map(|(i, _)| i)
                .collect();
            let scores = parent_scores(&model, &parents, layers.is_empty())?;
            layers.push(Layer {
                children: children.to_vec(),
                eligible,
            });
            Ok(scores)
        },
        &validation,
        &distances,
        WIDTH,
        BUDGET,
        HISTORY,
        io::sink(),
    )?;
    let parents: Vec<_> = layers
        .iter()
        .flat_map(|layer| {
            layer
                .children
                .chunks_exact(MOVES)
                .map(|siblings| siblings[0].parent)
        })
        .collect();
    let replay = |clean: bool| -> Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(parents.len() * MOVES);
        for (i, state) in parents.iter().enumerate() {
            scores.extend(parent_scores(
                &model,
                std::slice::from_ref(state),
                clean || i == 0,
            )?);
        }
        Ok(scores)
    };
    let continuous = replay(false)?;
    let repeat = replay(false)?;
    let reset = replay(true)?;
    drop(model);
    let scalar = Model::random_window(TICKS)?;
    restore(&scalar, scalar_base, scalar_projection)?;
    enable_fast_inference(&scalar)?;
    let children: Vec<_> = layers
        .iter()
        .flat_map(|layer| layer.children.iter().map(|c| c.state))
        .collect();
    let scalar_scores = score_scalar_boards(&scalar, &children)?;
    let mut out = BufWriter::new(File::create(output)?);
    writeln!(out, "method,parents,optimal_sibling_selected,strict_sibling_pairs,strict_correct_half_ties,active_cutoffs,exact_best_retained,sum_min_distance_regret,argmin_changes_vs_carry,mean_abs_score_shift_vs_carry,mean_sibling_score_margin")?;
    for (method, predictions) in [
        ("carry", &continuous),
        ("carry_repeat", &repeat),
        ("reset_each_parent", &reset),
        ("scalar_each_child", &scalar_scores),
    ] {
        report(
            &mut out,
            method,
            &distances,
            &layers,
            predictions,
            &continuous,
        )?;
    }
    out.flush()?;
    Ok(())
}
