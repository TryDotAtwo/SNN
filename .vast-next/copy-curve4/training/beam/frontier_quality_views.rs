use super::frontier_cayley::{
    enable_fast_inference, enable_projection, restore_projection, score_scalar_boards, TICKS,
};
use super::frontier_training::{BUDGET, WIDTH};
use super::puzzle::{self, Beam, Distances, Puzzle, Split, State, GOAL};
use super::{read_weights, state_id, Model, Result};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

const HISTORY: usize = 2;
const POLICIES: [(&str, &[usize]); 4] = [
    ("original", &[0]),
    ("reflection", &[0, 1]),
    ("inversion", &[0, 2]),
    ("four_views", &[0, 1, 2, 3]),
];

fn reflected(board: State) -> State {
    // Conjugation by i -> (3-i) mod 8 swaps rotations and preserves F4.
    let mirror = |i: usize| (3 + puzzle::SIZE - i) % puzzle::SIZE;
    std::array::from_fn(|i| mirror(usize::from(board[mirror(i)])) as u8)
}

fn inverse(board: State) -> State {
    // The generator set is inverse-closed, so reversing a word and inverting
    // each of its moves witnesses the same length for the inverse board.
    let mut result = GOAL;
    for (position, value) in board.into_iter().enumerate() {
        result[usize::from(value)] = position as u8;
    }
    result
}

fn views(board: State) -> [State; 4] {
    let inverse = inverse(board);
    [board, reflected(board), inverse, reflected(inverse)]
}

#[derive(Default)]
struct Totals {
    solved: usize,
    optimal: usize,
    closest: usize,
    expanded: usize,
    windows: usize,
    seconds: f64,
}

fn collect_missing(
    model: &Model,
    eligible: &[State],
    view_ids: &[usize],
    predictions: &mut HashMap<State, f32>,
) -> Result<()> {
    let mut pending = HashSet::new();
    let mut missing = Vec::new();
    for &board in eligible {
        let forms = views(board);
        for &view in view_ids {
            let form = forms[view];
            if !predictions.contains_key(&form) && pending.insert(form) {
                missing.push(form);
            }
        }
    }
    predictions.extend(
        missing
            .iter()
            .copied()
            .zip(score_scalar_boards(model, &missing)?),
    );
    Ok(())
}

fn evaluate(
    model: &Model,
    panel: &[Puzzle],
    distances: &Distances,
    view_ids: &[usize],
    mut rows: impl Write,
) -> Result<Totals> {
    writeln!(
        rows,
        "puzzle,state,bfs_moves,path_moves,optimal,expanded,windows"
    )?;
    let mut totals = Totals::default();
    for (index, puzzle) in panel.iter().enumerate() {
        let mut beam = Beam::with_history(puzzle.state, WIDTH, BUDGET, HISTORY);
        let mut predictions = HashMap::new();
        let mut seen = Vec::with_capacity(BUDGET * puzzle::MOVES);
        let start = Instant::now();
        while let Some(children) = beam.next_layer() {
            let boards: Vec<_> = children.iter().map(|child| child.state).collect();
            seen.extend(&boards);
            if boards.contains(&GOAL) {
                beam.apply_scores(&vec![0.0; boards.len()]);
                break;
            }
            let eligible: Vec<_> = beam.eligible_pending().map(|child| child.state).collect();
            collect_missing(model, &eligible, view_ids, &mut predictions)?;
            let scores: HashMap<_, _> = eligible
                .into_iter()
                .map(|state| {
                    let forms = views(state);
                    let sum: f32 = view_ids.iter().map(|&id| predictions[&forms[id]]).sum();
                    (state, sum / view_ids.len() as f32)
                })
                .collect();
            let ordered: Vec<_> = boards
                .iter()
                .map(|state| scores.get(state).copied().unwrap_or(0.0))
                .collect();
            beam.apply_scores(&ordered);
        }
        totals.seconds += start.elapsed().as_secs_f64();
        totals.windows += predictions.len();
        totals.expanded += beam.result().expanded;
        let optimum = distances.get(puzzle.state);
        totals.closest += seen
            .iter()
            .map(|&state| distances.get(state))
            .min()
            .unwrap_or(optimum)
            .min(optimum) as usize;
        let moves = beam.result().path.as_ref().map(Vec::len);
        if let Some(path) = &beam.result().path {
            let final_board = path.iter().fold(puzzle.state, |board, &action| {
                puzzle::apply_move(board, action)
            });
            if final_board != GOAL || path.len() < optimum as usize {
                return Err("beam returned an invalid solution".into());
            }
        }
        let optimal = moves == Some(optimum as usize);
        totals.solved += usize::from(moves.is_some());
        totals.optimal += usize::from(optimal);
        writeln!(
            rows,
            "{},{},{optimum},{},{},{},{}",
            index + 1,
            state_id(puzzle.state),
            moves.map(|value| value.to_string()).unwrap_or_default(),
            u8::from(optimal),
            beam.result().expanded,
            predictions.len()
        )?;
    }
    Ok(totals)
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [output, base, projection] = args else {
        return Err("usage: beam_train frontier-quality-views OUTPUT BASE PROJECTION".into());
    };
    let output = Path::new(output);
    fs::create_dir_all(output)?;
    let model = Model::random_window(TICKS)?;
    model.restore(&read_weights(Path::new(base))?)?;
    enable_projection(&model)?;
    restore_projection(&model, &read_weights(Path::new(projection))?)?;
    enable_fast_inference(&model)?;
    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    if panel.iter().any(|puzzle| {
        views(puzzle.state)
            .into_iter()
            .any(|state| distances.get(state) != puzzle.distance)
    }) {
        return Err("a board transformation did not preserve the reference distance".into());
    }
    let fold = |split| {
        panel
            .iter()
            .copied()
            .filter(|puzzle| puzzle.split == split)
            .collect::<Vec<_>>()
    };
    let validation = fold(Split::Validation);
    let test = fold(Split::Test);
    let mut summary = BufWriter::new(File::create(output.join("summary.csv"))?);
    writeln!(
        summary,
        "split,policy,puzzles,solved,optimal,closest_sum,expanded,native_windows,seconds"
    )?;
    let mut report = |split: &str, policy: &str, length: usize, totals: &Totals| -> Result<()> {
        writeln!(
            summary,
            "{split},{policy},{length},{},{},{},{},{},{:.9}",
            totals.solved,
            totals.optimal,
            totals.closest,
            totals.expanded,
            totals.windows,
            totals.seconds
        )?;
        summary.flush()?;
        println!(
            "{split} {policy}: {}/{} solved, {} optimal",
            totals.solved, length, totals.optimal
        );
        Ok(())
    };

    let mut best = None;
    for (policy, ids) in POLICIES {
        let rows = BufWriter::new(File::create(
            output.join(format!("validation-{policy}.csv")),
        )?);
        let totals = evaluate(&model, &validation, &distances, ids, rows)?;
        report("validation", policy, validation.len(), &totals)?;
        let key = (
            totals.optimal,
            totals.solved,
            Reverse(totals.closest),
            Reverse(totals.windows),
        );
        if best
            .as_ref()
            .is_none_or(|&(_, _, incumbent)| key > incumbent)
        {
            best = Some((policy, ids, key));
        }
    }
    let (policy, ids, _) = best.ok_or("no selected SNN view policy")?;
    let rows = BufWriter::new(File::create(output.join("test.csv"))?);
    let totals = evaluate(&model, &test, &distances, ids, rows)?;
    report("test", policy, test.len(), &totals)
}
