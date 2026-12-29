mod puzzle;

use std::env;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use puzzle::{
    apply_move, dataset, moves, rank, Beam, Distances, Heuristic, Puzzle, Split, State, GOAL,
    GRAPH_NAME, INVERSE_MOVES, MOVES, MOVE_NAMES, STATE_COUNT,
};

fn state_text(state: State) -> String {
    state
        .into_iter()
        .map(|value| char::from(b'0' + value))
        .collect()
}

fn write_dataset(path: &str, puzzles: &[Puzzle]) -> io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    writeln!(writer, "split,distance,state")?;
    for split in [Split::Train, Split::Validation, Split::Test] {
        for puzzle in puzzles.iter().filter(|puzzle| puzzle.split == split) {
            writeln!(
                writer,
                "{split},{},{}",
                puzzle.distance,
                state_text(puzzle.state)
            )?;
        }
    }
    writer.flush()
}

fn baseline(puzzles: &[Puzzle], split: Split, width: usize, budget: usize) {
    let heuristic = Heuristic::new();
    let mut solved = 0;
    let mut optimal = 0;
    let mut runs = 0;
    let mut total_expanded = 0;
    println!(
        "split,state,distance,width,budget,solved,solution_length,expanded,generated,layers,path"
    );
    for puzzle in puzzles.iter().filter(|puzzle| puzzle.split == split) {
        let mut beam = Beam::new(puzzle.state, width, budget);
        while let Some(children) = beam.next_layer() {
            debug_assert!(children
                .iter()
                .all(|child| apply_move(child.parent, child.flip) == child.state));
            let scores: Vec<f32> = children
                .iter()
                .map(|child| f32::from(heuristic.get(child.state)))
                .collect();
            beam.apply_scores(&scores);
        }
        let result = beam.result();
        runs += 1;
        total_expanded += result.expanded;
        let (solution_length, path) = if let Some(path) = result.path.as_ref() {
            assert_eq!(
                GOAL,
                path.iter()
                    .fold(puzzle.state, |state, &move_id| apply_move(state, move_id))
            );
            assert!(path.len() >= usize::from(puzzle.distance));
            solved += 1;
            optimal += usize::from(path.len() == usize::from(puzzle.distance));
            let solution_length = path.len().to_string();
            let path = path
                .iter()
                .map(|&move_id| MOVE_NAMES[usize::from(move_id)])
                .collect::<Vec<_>>()
                .join(" ");
            (solution_length, path)
        } else {
            (String::new(), String::new())
        };
        println!(
            "{split},{},{},{width},{budget},{},{solution_length},{},{},{},{path}",
            state_text(puzzle.state),
            puzzle.distance,
            result.path.is_some(),
            result.expanded,
            result.generated,
            result.layers
        );
    }
    eprintln!(
        "{GRAPH_NAME} pdb split={split} width={width} budget={budget} solved={solved}/{runs} optimal={optimal} total_expanded={total_expanded}"
    );
}

#[derive(Clone, Copy)]
struct TrailLink {
    parent: usize,
    move_id: u8,
}

fn trace_to_root(trail: &[Option<TrailLink>], mut node: usize, origin: usize) -> Vec<u8> {
    let mut moves = Vec::new();
    while node != origin {
        let link = trail[node].expect("search trail must reach its origin");
        moves.push(link.move_id);
        node = link.parent;
    }
    moves
}

fn bidirectional(start: State) -> (Vec<u8>, usize) {
    if start == GOAL {
        return (Vec::new(), 0);
    }
    let mut frontier = [vec![start], vec![GOAL]];
    let mut trail = [vec![None; STATE_COUNT], vec![None; STATE_COUNT]];
    let origin = [rank(start), rank(GOAL)];
    for side in 0..2 {
        trail[side][origin[side]] = Some(TrailLink {
            parent: origin[side],
            move_id: 0,
        });
    }
    let mut expanded = 0;
    loop {
        // Each frontier is one complete layer. Before the first overlap the
        // explored radii give a lower bound that a cross-edge attains exactly.
        let side = usize::from(frontier[1].len() < frontier[0].len());
        let previous = std::mem::take(&mut frontier[side]);
        assert!(!previous.is_empty(), "TopSpin graph must be connected");
        for parent in previous {
            expanded += 1;
            let parent_rank = rank(parent);
            let mut join = None;
            for (move_id, child) in moves(parent) {
                let child_rank = rank(child);
                if trail[side][child_rank].is_some() {
                    continue;
                }
                trail[side][child_rank] = Some(TrailLink {
                    parent: parent_rank,
                    move_id,
                });
                frontier[side].push(child);
                if trail[1 - side][child_rank].is_some() {
                    join.get_or_insert(child_rank);
                }
            }
            if let Some(join) = join {
                let mut path = trace_to_root(&trail[0], join, origin[0]);
                path.reverse();
                path.extend(
                    trace_to_root(&trail[1], join, origin[1])
                        .into_iter()
                        .map(|move_id| INVERSE_MOVES[usize::from(move_id)]),
                );
                return (path, expanded);
            }
        }
    }
}

fn exact_reference(puzzles: &[Puzzle], split: Split) {
    let mut expanded_total = 0;
    let mut runs = 0;
    println!("split,state,distance,solution_length,expanded,generated,path");
    for puzzle in puzzles.iter().filter(|puzzle| puzzle.split == split) {
        let (path, expanded) = bidirectional(puzzle.state);
        assert_eq!(path.len(), usize::from(puzzle.distance));
        assert_eq!(
            path.iter()
                .fold(puzzle.state, |state, &move_id| apply_move(state, move_id)),
            GOAL
        );
        let path_text = path
            .iter()
            .map(|&move_id| MOVE_NAMES[usize::from(move_id)])
            .collect::<Vec<_>>()
            .join(" ");
        println!(
            "{split},{},{},{},{expanded},{},{path_text}",
            state_text(puzzle.state),
            puzzle.distance,
            path.len(),
            expanded * MOVES
        );
        expanded_total += expanded;
        runs += 1;
    }
    eprintln!("{GRAPH_NAME} bidirectional BFS split={split} solved={runs}/{runs} shortest={runs} total_expanded={expanded_total}");
}

fn parse_split(split: &str) -> Split {
    match split {
        "train" => Split::Train,
        "validation" => Split::Validation,
        "test" => Split::Test,
        _ => panic!("split must be train, validation or test"),
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let distances = Distances::new();
    let puzzles = dataset(&distances);
    assert_eq!(puzzles.len(), 190);
    assert_eq!(
        puzzles
            .iter()
            .map(|puzzle| puzzle.state)
            .collect::<std::collections::HashSet<_>>()
            .len(),
        190
    );
    assert!(puzzles
        .iter()
        .all(|puzzle| distances.get(puzzle.state) == puzzle.distance));
    match args.as_slice() {
        [command, output] if command == "prepare" => {
            write_dataset(output, &puzzles)?;
            eprintln!("BFS depth counts: {:?}", distances.histogram());
        }
        [command, width, budget, split] if command == "baseline" => {
            let width = width.parse().expect("width must be an integer");
            let budget = budget.parse().expect("budget must be an integer");
            baseline(&puzzles, parse_split(split), width, budget);
        }
        [command, split] if command == "exact" => {
            exact_reference(&puzzles, parse_split(split));
        }
        _ => {
            eprintln!(
                "Usage: puzzle_cli prepare PUZZLES.csv | puzzle_cli baseline WIDTH BUDGET SPLIT | puzzle_cli exact SPLIT"
            );
            std::process::exit(2);
        }
    }
    Ok(())
}
