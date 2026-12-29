use std::collections::{HashSet, VecDeque};
use std::fmt;

pub const GRAPH_NAME: &str = "top_spin-8-4";
pub const SIZE: usize = 8;
pub type State = [u8; SIZE];
pub const GOAL: State = [0, 1, 2, 3, 4, 5, 6, 7];
pub const MOVES: usize = 3;
pub const MOVE_NAMES: [&str; MOVES] = ["L", "R", "F4"];
pub const STATE_COUNT: usize = 40_320;
pub const DATASET_SEED: u64 = 20261204;
const STRATA: [(u8, usize, usize, usize); 3] = [(14, 50, 7, 7), (15, 50, 7, 7), (16, 50, 6, 6)];

// CayleyPy PermutationGroups.top_spin(8, 4) in generator order.
const GENERATORS: [State; MOVES] = [
    [1, 2, 3, 4, 5, 6, 7, 0],
    [7, 0, 1, 2, 3, 4, 5, 6],
    [3, 2, 1, 0, 4, 5, 6, 7],
];
pub const INVERSE_MOVES: [u8; MOVES] = [1, 0, 2];

pub fn apply_move(state: State, move_id: u8) -> State {
    GENERATORS[usize::from(move_id)].map(|source| state[usize::from(source)])
}

pub fn moves(state: State) -> impl Iterator<Item = (u8, State)> {
    (0..MOVES as u8).map(move |move_id| (move_id, apply_move(state, move_id)))
}

pub fn rank(state: State) -> usize {
    let mut seen = 0u16;
    let mut rank = 0usize;
    for (pos, value) in state.into_iter().enumerate() {
        let bit = 1u16 << value;
        let used_below = (seen & (bit - 1)).count_ones() as usize;
        rank = rank * (state.len() - pos) + usize::from(value) - used_below;
        seen |= bit;
    }
    rank
}

fn state_at(mut rank: usize) -> State {
    let mut code = [0usize; SIZE];
    for radix in 1..=code.len() {
        code[SIZE - radix] = rank % radix;
        rank /= radix;
    }
    let mut state = [0u8; SIZE];
    let mut remaining = GOAL;
    for (pos, digit) in code.into_iter().enumerate() {
        state[pos] = remaining[digit];
        remaining.copy_within(digit + 1.., digit);
    }
    state
}

pub struct Distances {
    by_rank: Vec<u8>,
    histogram: Vec<usize>,
}

impl Distances {
    pub fn new() -> Self {
        let mut by_rank = vec![u8::MAX; STATE_COUNT];
        let mut pending = VecDeque::from([GOAL]);
        let mut histogram = vec![1];
        by_rank[0] = 0;
        while let Some(parent) = pending.pop_front() {
            let candidate_distance = by_rank[rank(parent)] + 1;
            for (_, child) in moves(parent) {
                let distance = &mut by_rank[rank(child)];
                if *distance != u8::MAX {
                    continue;
                }
                *distance = candidate_distance;
                histogram.resize(histogram.len().max(usize::from(candidate_distance) + 1), 0);
                histogram[usize::from(candidate_distance)] += 1;
                pending.push_back(child);
            }
        }
        // Match the complete size and distance histogram published with CayleyPy.
        assert_eq!(
            histogram,
            [
                1, 3, 6, 12, 23, 44, 85, 148, 244, 389, 621, 996, 1584, 2484, 3764, 5452, 6968,
                7138, 6292, 3036, 848, 166, 16,
            ]
        );
        Self { by_rank, histogram }
    }

    pub fn get(&self, state: State) -> u8 {
        self.by_rank[rank(state)]
    }

    pub fn histogram(&self) -> &[usize] {
        &self.histogram
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

impl fmt::Display for Split {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Puzzle {
    pub split: Split,
    pub state: State,
    pub distance: u8,
}

fn shuffle(items: &mut [State], seed: &mut u64) {
    for end in (1..items.len()).rev() {
        // SplitMix64 fixes the split across Rust versions and platforms.
        *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = *seed;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        items.swap(end, (value % (end as u64 + 1)) as usize);
    }
}

pub fn dataset(distances: &Distances) -> Vec<Puzzle> {
    // First draw held-out starts. Avoid putting those starts or their immediate
    // neighbors in the training start set, so all 150 training starts have valid
    // complete supervision even when the caller filters held-out starts.
    let mut buckets = vec![Vec::new(); distances.histogram().len()];
    for (index, &distance) in distances.by_rank.iter().enumerate() {
        if (14..=16).contains(&distance) {
            buckets[usize::from(distance)].push(state_at(index));
        }
    }
    let mut seed = DATASET_SEED;
    let mut holdout_start_or_neighbor = HashSet::new();
    let mut puzzles = Vec::with_capacity(190);
    for (distance, _, validation_count, test_count) in STRATA {
        let starts = &mut buckets[usize::from(distance)];
        shuffle(starts, &mut seed);
        for (position, &state) in starts[..validation_count + test_count].iter().enumerate() {
            holdout_start_or_neighbor.insert(state);
            holdout_start_or_neighbor.extend(moves(state).map(|(_, child)| child));
            let split = if position < validation_count {
                Split::Validation
            } else {
                Split::Test
            };
            puzzles.push(Puzzle {
                split,
                state,
                distance,
            });
        }
    }
    for (distance, train_count, validation_count, test_count) in STRATA {
        let starts = &buckets[usize::from(distance)];
        let previous_len = puzzles.len();
        puzzles.extend(
            starts[validation_count + test_count..]
                .iter()
                .copied()
                .filter(|state| !holdout_start_or_neighbor.contains(state))
                .take(train_count)
                .map(|state| Puzzle {
                    split: Split::Train,
                    state,
                    distance,
                }),
        );
        assert_eq!(puzzles.len() - previous_len, train_count);
    }
    puzzles.sort_by_key(|puzzle| match puzzle.split {
        Split::Train => 0,
        Split::Validation => 1,
        Split::Test => 2,
    });
    puzzles
}

const PATTERN_SIZE: usize = 4;
type Pattern = [u8; PATTERN_SIZE];

struct PatternTable {
    labels: Pattern,
    distances: Vec<u8>,
}

impl PatternTable {
    fn key(pattern: Pattern) -> usize {
        pattern
            .into_iter()
            .fold(0, |key, pos| key * SIZE + usize::from(pos))
    }

    fn new(labels: Pattern, destinations: &[State; MOVES]) -> Self {
        let mut distances = vec![u8::MAX; SIZE.pow(PATTERN_SIZE as u32)];
        let mut pending = VecDeque::from([labels]);
        distances[Self::key(labels)] = 0;
        while let Some(parent) = pending.pop_front() {
            let distance = distances[Self::key(parent)] + 1;
            for destination in destinations {
                let child = parent.map(|pos| destination[usize::from(pos)]);
                let child_distance = &mut distances[Self::key(child)];
                if *child_distance == u8::MAX {
                    *child_distance = distance;
                    pending.push_back(child);
                }
            }
        }
        Self { labels, distances }
    }

    fn get(&self, positions: State) -> u8 {
        self.distances[Self::key(self.labels.map(|label| positions[usize::from(label)]))]
    }
}

pub struct Heuristic {
    patterns: [PatternTable; 2],
}

impl Heuristic {
    pub fn new() -> Self {
        // In goal order the state obtained by the inverse move tells where
        // each tracked label would go when the corresponding move is applied.
        let destinations = INVERSE_MOVES.map(|inverse| apply_move(GOAL, inverse));
        Self {
            patterns: [
                PatternTable::new([0, 1, 2, 3], &destinations),
                PatternTable::new([4, 5, 6, 7], &destinations),
            ],
        }
    }

    pub fn get(&self, state: State) -> u8 {
        let mut positions = [0u8; SIZE];
        for (pos, label) in state.into_iter().enumerate() {
            positions[usize::from(label)] = pos as u8;
        }
        // Both projections can make progress in one move, so max is admissible.
        self.patterns[0]
            .get(positions)
            .max(self.patterns[1].get(positions))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Child {
    pub state: State,
    pub parent: State,
    pub flip: u8,
}

#[derive(Default, Debug)]
pub struct BeamResult {
    pub path: Option<Vec<u8>>,
    pub expanded: usize,
    pub generated: usize,
    pub layers: usize,
}

struct Node {
    state: State,
    predecessor: Option<(usize, u8)>,
}

pub struct Beam {
    width: usize,
    budget: usize,
    history_depth: usize,
    recent_expanded: VecDeque<Vec<State>>,
    nodes: Vec<Node>,
    frontier: Vec<usize>,
    pending: Vec<Child>,
    result: BeamResult,
}

impl Beam {
    pub fn new(start: State, width: usize, budget: usize) -> Self {
        Self::with_history(start, width, budget, 0)
    }

    /// Exclude candidates in the most recent expanded frontiers, including the current one.
    pub fn with_history(start: State, width: usize, budget: usize, history_depth: usize) -> Self {
        assert!(width > 0);
        Self {
            width,
            budget,
            history_depth,
            recent_expanded: VecDeque::new(),
            nodes: vec![Node {
                state: start,
                predecessor: None,
            }],
            frontier: vec![0],
            pending: Vec::new(),
            result: BeamResult {
                path: (start == GOAL).then(Vec::new),
                ..BeamResult::default()
            },
        }
    }

    pub fn next_layer(&mut self) -> Option<&[Child]> {
        assert!(
            self.pending.is_empty(),
            "apply the previous layer's scores first"
        );
        let count = self.frontier.len().min(self.budget - self.result.expanded);
        if count == 0 || self.result.path.is_some() {
            return None;
        }
        if self.history_depth != 0 {
            if self.recent_expanded.len() == self.history_depth {
                self.recent_expanded.pop_front();
            }
            self.recent_expanded.push_back(
                self.frontier[..count]
                    .iter()
                    .map(|&index| self.nodes[index].state)
                    .collect(),
            );
        }
        for node_index in self.frontier.iter().take(count) {
            let parent = self.nodes[*node_index].state;
            self.pending
                .extend(moves(parent).map(|(flip, state)| Child {
                    state,
                    parent,
                    flip,
                }));
        }
        self.result.expanded += count;
        self.result.generated += self.pending.len();
        self.result.layers += 1;
        Some(&self.pending)
    }

    pub(crate) fn eligible_pending(&self) -> impl Iterator<Item = Child> + '_ {
        self.pending.iter().copied().filter(|child| {
            !self
                .recent_expanded
                .iter()
                .flatten()
                .any(|&state| state == child.state)
        })
    }

    pub fn apply_scores(&mut self, scores: &[f32]) {
        assert!(!self.pending.is_empty());
        assert_eq!(self.pending.len(), scores.len());
        assert!(scores.iter().all(|score| score.is_finite()));
        if let Some(goal_index) = self.pending.iter().position(|child| child.state == GOAL) {
            self.result.path = Some(self.path_to(goal_index));
            self.pending.clear();
            return;
        }

        // Visit candidates in total score order and keep the first of each
        // distinct state. This is top-K over the duplicate winners.
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_unstable_by(|&left, &right| {
            scores[left]
                .total_cmp(&scores[right])
                .then(left.cmp(&right))
        });
        let mut kept = HashSet::with_capacity(self.width);
        // Keep score rows aligned with their original parent and move while excluding history.
        kept.extend(self.recent_expanded.iter().flatten().copied());
        let mut next = Vec::with_capacity(self.width);
        for child_index in order {
            let child = self.pending[child_index];
            if kept.insert(child.state) {
                next.push(self.nodes.len());
                self.nodes.push(Node {
                    state: child.state,
                    predecessor: Some((self.frontier[child_index / MOVES], child.flip)),
                });
            }
            if next.len() == self.width {
                break;
            }
        }
        self.frontier = next;
        self.pending.clear();
    }

    fn path_to(&self, child_index: usize) -> Vec<u8> {
        let mut path = vec![self.pending[child_index].flip];
        let mut node_index = self.frontier[child_index / MOVES];
        while let Some((parent_index, flip)) = self.nodes[node_index].predecessor {
            path.push(flip);
            node_index = parent_index;
        }
        path.reverse();
        debug_assert_eq!(
            path.iter()
                .fold(self.nodes[0].state, |state, &move_id| apply_move(
                    state, move_id
                )),
            GOAL
        );
        path
    }

    pub fn result(&self) -> &BeamResult {
        &self.result
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn states_in_nodes(
        &self,
        nodes: std::ops::Range<usize>,
    ) -> impl Iterator<Item = State> + '_ {
        self.nodes[nodes].iter().map(|node| node.state)
    }
}
