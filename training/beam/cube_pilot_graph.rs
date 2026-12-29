//! Rubik 3×3×3 pilot. Only panel construction can access exact distances.
use std::collections::{HashMap, HashSet};

#[path = "cube_turn.rs"]
pub mod turn;

pub type State = [u8; 48];
pub const MOVES: usize = 18;
#[cfg(test)]
pub const INVERSE_MOVES: [u8; MOVES] =
    [1, 0, 2, 4, 3, 5, 7, 6, 8, 10, 9, 11, 13, 12, 14, 16, 15, 17];
pub const GOAL: State = {
    let mut state = [0; 48];
    let mut i = 0;
    while i < state.len() {
        state[i] = (i / 8) as u8;
        i += 1;
    }
    state
};

// CayleyPy puzzles/cube.py, rubik_cube_htm(3). Row-major U,F,R,B,L,D,
// omitting each fixed center. Gather cycles: new[a] = old[b] for [a,b,c,d].
// Each face has three consecutive actions: quarter, inverse, half.
#[rustfmt::skip]
const TURNS: [[[usize; 4]; 5]; 6] = [
    [[ 8,13,15,10], [ 9,11,14,12], [ 5,39,42,16], [ 6,36,41,19], [ 7,34,40,21]], // f0
    [[24,26,31,29], [25,28,30,27], [ 0,37,47,18], [ 1,35,46,20], [ 2,32,45,23]], // f2
    [[16,21,23,18], [17,19,22,20], [ 2,10,42,29], [ 4,12,44,27], [ 7,15,47,24]], // r0
    [[32,34,39,37], [33,36,38,35], [ 0, 8,40,31], [ 3,11,43,28], [ 5,13,45,26]], // r2
    [[40,45,47,42], [41,43,46,44], [13,37,29,21], [14,38,30,22], [15,39,31,23]], // d0
    [[ 0, 2, 7, 5], [ 1, 4, 6, 3], [ 8,32,24,16], [ 9,33,25,17], [10,34,26,18]], // d2
];

#[inline]
pub fn apply_move(board: State, action: u8) -> State {
    let mut next = board;
    let shift = [1, 3, 2][action as usize % 3];
    for cycle in TURNS[action as usize / 3] {
        for i in 0..4 {
            next[cycle[i]] = board[cycle[(i + shift) % 4]];
        }
    }
    next
}

pub fn moves(board: State) -> impl Iterator<Item = (u8, State)> {
    (0..MOVES as u8).map(move |action| (action, apply_move(board, action)))
}

#[derive(Clone, Copy, Debug)]
pub struct Task {
    pub state: State,
    pub depth: usize,
}

// SplitMix64. A second consecutive turn of the same face can always be
// collapsed in HTM. Sample uniformly among the remaining 15 legal turns.
struct WalkRng(u64);

impl WalkRng {
    fn step(&mut self, previous: Option<u8>) -> u8 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        match previous {
            None => (z % 18) as u8,
            Some(p) => {
                let a = (z % 15) as u8;
                if a / 3 >= p / 3 {
                    a + 3
                } else {
                    a
                }
            }
        }
    }

    fn walk(&mut self, depth: usize) -> impl Iterator<Item = State> + '_ {
        let mut board = GOAL;
        let mut previous = None;
        (0..depth).map(move |_| {
            let action = self.step(previous);
            previous = Some(action);
            board = apply_move(board, action);
            board
        })
    }
}

// A witness of length d <= 7 is optimal iff the goal ball of radius 3
// and the start ball of radius d-4 are disjoint. Any shorter path would
// have length <= 3 + (d-4). Each ball has at most 3,502 states.
pub(crate) fn ball(start: State, radius: usize) -> HashSet<State> {
    let mut seen = HashSet::from([start]);
    let mut layer = vec![start];
    for _ in 0..radius {
        let mut next = Vec::new();
        for state in layer {
            for (_, child) in moves(state) {
                if seen.insert(child) {
                    next.push(child);
                }
            }
        }
        layer = next;
    }
    seen
}

pub fn panel(seed: u64) -> (Vec<Task>, Vec<Task>) {
    let (a, b, _) = panels(seed, 0, &HashSet::new());
    (a, b)
}

// Continue the same random generator past the two original splits.
// Exclude previously trained roots. Neighbors may occur in the walks.
pub fn panels(
    seed: u64,
    extra_per_depth: usize,
    trained: &HashSet<State>,
) -> (Vec<Task>, Vec<Task>, Vec<Task>) {
    let mut rng = WalkRng(seed ^ 0xf62e8b921d3947e4);
    let near_goal = ball(GOAL, 3);
    let mut held = HashSet::new();
    let mut split = |count: usize, fresh_only: bool| {
        let mut tasks = Vec::with_capacity(4 * count);
        for depth in 4..=7 {
            for _ in 0..count {
                loop {
                    let state = rng.walk(depth).last().unwrap();
                    if (fresh_only && trained.contains(&state))
                        || !near_goal.is_disjoint(&ball(state, depth - 4))
                        || held.contains(&state)
                        || moves(state).any(|(_, child)| held.contains(&child))
                    {
                        continue;
                    }
                    tasks.push(Task { state, depth });
                    held.insert(state);
                    held.extend(moves(state).map(|(_, child)| child));
                    break;
                }
            }
        }
        tasks
    };
    (
        split(5, false),
        split(5, false),
        split(extra_per_depth, true),
    )
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub board: State,
    pub label: f32,
    pub targets: [Option<f32>; MOVES],
}

/// One parent per nonzero walk step. Keep repeated shallow prefixes so each
/// nominal step gets the same weight. Only score neighbors reached by training
/// walks, including the predecessor and the goal. All labels are path witnesses.
pub fn samples(seed: u64, walks: usize, max_depth: usize, held: &[Task]) -> Vec<Sample> {
    walk_stream(seed, walks, max_depth, held).next().unwrap()
}

/// One RNG across epochs. Each block has its own local witness table,
/// keeping the label-generation budget per pass the same as for fixed data.
pub fn walk_stream(
    seed: u64,
    walks: usize,
    max_depth: usize,
    held: &[Task],
) -> impl Iterator<Item = Vec<Sample>> {
    let mut rng = WalkRng(seed ^ 0x4291288116d7f317);
    let mut excluded = HashSet::new();
    for task in held {
        excluded.insert(task.state);
        excluded.extend(moves(task.state).map(|(_, child)| child));
    }
    std::iter::repeat_with(move || {
        let mut witness = HashMap::from([(GOAL, 0usize)]);
        let mut boards = Vec::with_capacity(walks * max_depth);
        let mut path = Vec::with_capacity(max_depth);
        for _ in 0..walks {
            loop {
                path.clear();
                path.extend(rng.walk(max_depth));
                if path.iter().all(|b| *b != GOAL && !excluded.contains(b)) {
                    break;
                }
            }
            for (index, &board) in path.iter().enumerate() {
                let best = witness.entry(board).or_insert(index + 1);
                *best = (*best).min(index + 1);
                boards.push(board);
            }
        }
        boards
            .into_iter()
            .map(|board| {
                let mut targets = [None; MOVES];
                for (a, child) in moves(board) {
                    targets[a as usize] = witness.get(&child).map(|&d| d as f32);
                }
                Sample {
                    board,
                    label: witness[&board] as f32,
                    targets,
                }
            })
            .collect()
    })
}

/// One score vector per expanded parent. As in TopSpin, expand a whole layer
/// (capped by the remaining budget), detect the goal before pruning, and keep
/// the best arrival per state, excluding this and the previous expanded layer.
pub fn search<F: FnMut(&State) -> [f32; MOVES]>(
    task: &Task,
    width: usize,
    budget: usize,
    mut score: F,
) -> (Option<Vec<u8>>, usize) {
    search_layers::<0>(task, width, budget, |frontier, candidates, _| {
        for (parent, (board, _)) in frontier.iter().enumerate() {
            append_children(candidates, parent, *board, score(board));
        }
    })
}

/// Score exactly the parents being expanded together, in frontier order.
/// The first layer and the last budget-limited layer need no padding.
pub fn search_batched(
    task: &Task,
    width: usize,
    budget: usize,
    mut score: impl FnMut(&[State]) -> Vec<[f32; MOVES]>,
) -> (Option<Vec<u8>>, usize) {
    let mut boards = Vec::new();
    search_layers::<0>(task, width, budget, |frontier, candidates, _| {
        boards.clear();
        boards.extend(frontier.iter().map(|p| p.0));
        let scores = score(&boards);
        assert_eq!(scores.len(), boards.len(), "missing parent scores");
        for (parent, (&board, row)) in boards.iter().zip(scores).enumerate() {
            append_children(candidates, parent, board, row);
        }
    })
}

/// Parent slots are indices into the last *scored* layer. All siblings can
/// read one slot. A root has no predecessor and requests a clean state.
/// The first slice is the Rust trace. Only the second is input to the model.
#[cfg(all(cube_path, cube_frontier))]
pub fn search_inherited(
    task: &Task,
    width: usize,
    budget: usize,
    input: turn::Input,
    mut score: impl FnMut(&[State], &[State], &[u8], bool) -> Vec<[f32; MOVES]>,
) -> (Option<Vec<u8>>, usize) {
    const SLOTS: usize = 8;
    assert!(width <= SLOTS);
    let mut boards = Vec::with_capacity(width);
    let mut codes = Vec::new();
    search_layers::<SLOTS>(task, width, budget, |frontier, candidates, parents| {
        boards.clear();
        boards.extend(frontier.iter().map(|p| p.0));
        let reset = frontier[0].1.is_empty();
        let payload = if reset || input == turn::Input::Board {
            &boards
        } else {
            // The winning path already identifies its last action after dedup.
            codes.clear();
            codes.extend(
                frontier
                    .iter()
                    .map(|&(board, ref path)| input.child(board, *path.last().unwrap())),
            );
            &codes
        };
        let scores = score(&boards, payload, &parents[..boards.len()], reset);
        assert_eq!(scores.len(), boards.len(), "missing path scores");
        for (parent, (&board, row)) in boards.iter().zip(scores).enumerate() {
            append_children(candidates, parent, board, row);
        }
    })
}

type Candidate = (f32, usize, u8, State);

fn append_children(
    candidates: &mut Vec<Candidate>,
    parent: usize,
    board: State,
    scores: [f32; MOVES],
) {
    assert!(scores.iter().all(|v| v.is_finite()));
    for (a, child) in moves(board) {
        candidates.push((scores[a as usize], parent, a, child));
    }
}

fn search_layers<const SLOTS: usize>(
    task: &Task,
    width: usize,
    budget: usize,
    mut expand: impl FnMut(&[(State, Vec<u8>)], &mut Vec<Candidate>, &[u8; SLOTS]),
) -> (Option<Vec<u8>>, usize) {
    assert!(width > 0);
    if task.state == GOAL {
        return (Some(Vec::new()), 0);
    }
    let mut frontier = vec![(task.state, Vec::new())];
    let mut parents = [0u8; SLOTS];
    let mut previous = Vec::new();
    let mut expanded = 0;
    while expanded < budget && !frontier.is_empty() {
        frontier.truncate(budget - expanded);
        expanded += frontier.len();
        let mut candidates = Vec::with_capacity(frontier.len() * MOVES);
        expand(&frontier, &mut candidates, &parents);
        if let Some(&(_, parent, a, _)) = candidates.iter().find(|c| c.3 == GOAL) {
            let mut path = frontier[parent].1.clone();
            path.push(a);
            assert_eq!(path.iter().copied().fold(task.state, apply_move), GOAL);
            return (Some(path), expanded);
        }
        // Stable sort breaks ties in parent order, then action order.
        candidates.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut seen: HashSet<State> = previous.into_iter().collect();
        previous = frontier.iter().map(|p| p.0).collect();
        seen.extend(previous.iter().copied());
        let mut next = Vec::new();
        for (_, parent, a, child) in candidates {
            if seen.insert(child) {
                // Only the stable winner of a duplicate state owns its history.
                if SLOTS != 0 {
                    parents[next.len()] = parent as u8;
                }
                let mut path = frontier[parent].1.clone();
                path.push(a);
                next.push((child, path));
                if next.len() == width {
                    break;
                }
            }
        }
        frontier = next;
    }
    (None, expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_pilot() {
        let stickers = std::array::from_fn(|i| i as u8);
        for (a, board) in moves(stickers) {
            assert_eq!(apply_move(board, INVERSE_MOVES[a as usize]), stickers);
        }
        assert_eq!(ball(GOAL, 3).len(), 1 + 18 + 243 + 3240);
        let (val, test) = panel(42);
        assert_eq!((val.len(), test.len()), (20, 20));
        let held: Vec<_> = val.into_iter().chain(test).collect();
        let excluded: HashSet<_> = held.iter().flat_map(|t| ball(t.state, 1)).collect();
        assert_eq!(excluded.len(), 40 * (MOVES + 1));
        let train = samples(42, 64, 8, &held);
        assert_eq!(train.len(), 512);
        for row in train {
            assert!(!excluded.contains(&row.board));
            assert!(row.targets.iter().flatten().any(|&d| d < row.label));
            for (a, child) in moves(row.board) {
                assert!(row.targets[a as usize].is_none() || !excluded.contains(&child));
            }
        }
        let two = Task {
            state: apply_move(apply_move(GOAL, 0), 6),
            depth: 2,
        };
        let mut scores = [1.0; MOVES];
        scores[7] = 0.0;
        assert_eq!(search(&two, 8, 128, |_| scores), (Some(vec![7, 1]), 9));
        assert_eq!(search(&two, 8, 1, |_| scores), (None, 1));
    }
}
