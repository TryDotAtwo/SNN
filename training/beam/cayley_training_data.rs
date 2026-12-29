use super::puzzle::{self, moves, Puzzle, Split, State};
use super::random_walk_data;
use std::collections::{HashMap, HashSet, VecDeque};

pub(crate) const OBSERVED_WALKS: usize = 16_384;

pub(super) struct Corpus {
    pub(super) observations: Vec<(State, f32)>,
    pub(super) upper: HashMap<State, f32>,
    pub(super) unique_states: Vec<State>,
}

impl Corpus {
    pub(super) fn generate(
        walks: usize,
        max_steps: u8,
        seed: u64,
        held_out: &HashSet<State>,
    ) -> Result<Self, String> {
        Ok(Self::from_walks(
            random_walk_data::generate(walks, max_steps, seed)?,
            held_out,
        ))
    }

    pub(super) fn non_backtracking(
        walks: usize,
        max_steps: u8,
        seed: u64,
        held_out: &HashSet<State>,
    ) -> Result<Self, String> {
        Ok(Self::from_walks(
            random_walk_data::generate_policy(walks, max_steps, seed, true)?,
            held_out,
        ))
    }

    fn from_walks(walks: Vec<random_walk_data::Walk>, held_out: &HashSet<State>) -> Self {
        let mut observations = Vec::new();
        let mut upper = HashMap::<State, f32>::new();
        for walk in walks {
            for (state, first_step) in walk.states.into_iter().zip(walk.first_steps) {
                if let Some(step) = first_step.filter(|_| !held_out.contains(&state)) {
                    let value = f32::from(step);
                    observations.push((state, value));
                    upper
                        .entry(state)
                        .and_modify(|best| *best = best.min(value))
                        .or_insert(value);
                }
            }
        }
        let mut unique_states: Vec<_> = upper.keys().copied().collect();
        unique_states.sort_unstable();
        Self {
            observations,
            upper,
            unique_states,
        }
    }
}

/// Shortest paths using only legal edges that the training stream has observed.
pub(crate) struct ObservedPaths {
    adjacency: Vec<Vec<usize>>,
    distances: Vec<u16>,
    pending: VecDeque<usize>,
    pub(crate) edges: usize,
    pub(crate) reached: usize,
    pub(crate) decreases: usize,
}

impl ObservedPaths {
    const UNKNOWN: u16 = u16::MAX;

    pub(crate) fn from_walks(walks: &[random_walk_data::Walk], masked: &HashSet<State>) -> Self {
        let goal = puzzle::rank(puzzle::GOAL);
        let mut paths = Self {
            adjacency: vec![Vec::new(); puzzle::STATE_COUNT],
            distances: vec![Self::UNKNOWN; puzzle::STATE_COUNT],
            pending: VecDeque::from([goal]),
            edges: 0,
            reached: 1,
            decreases: 0,
        };
        paths.distances[goal] = 0;
        for walk in walks {
            for edge in walk.states.windows(2) {
                if !masked.contains(&edge[0]) && !masked.contains(&edge[1]) {
                    paths.add_edge(puzzle::rank(edge[0]), puzzle::rank(edge[1]));
                }
            }
        }
        paths.propagate();
        paths
    }

    fn add_edge(&mut self, a: usize, b: usize) -> bool {
        if self.adjacency[a].contains(&b) {
            return false;
        }
        self.adjacency[a].push(b);
        self.adjacency[b].push(a);
        self.edges += 1;
        true
    }

    pub(crate) fn observe(&mut self, parent: State, children: impl Iterator<Item = State>) {
        let parent = puzzle::rank(parent);
        for child in children {
            let child = puzzle::rank(child);
            if self.add_edge(parent, child) {
                self.pending.push_back(parent);
                self.pending.push_back(child);
            }
        }
    }

    pub(crate) fn propagate(&mut self) {
        while let Some(node) = self.pending.pop_front() {
            let current = self.distances[node];
            if current == Self::UNKNOWN {
                continue;
            }
            let candidate = current + 1;
            for &neighbor in &self.adjacency[node] {
                let previous = self.distances[neighbor];
                if candidate < previous {
                    self.distances[neighbor] = candidate;
                    self.reached += usize::from(previous == Self::UNKNOWN);
                    self.decreases += usize::from(previous != Self::UNKNOWN);
                    self.pending.push_back(neighbor);
                }
            }
        }
    }

    pub(crate) fn distance(&self, board: State) -> Option<u16> {
        let distance = self.distances[puzzle::rank(board)];
        (distance != Self::UNKNOWN).then_some(distance)
    }
}

pub(crate) fn observed_path_examples(
    walk_count: usize,
    max_steps: u8,
    seed: u64,
    masked: &HashSet<State>,
) -> Result<(Vec<(State, f32)>, usize), String> {
    let walks = random_walk_data::generate_policy(walk_count, max_steps, seed, true)?;
    let paths = ObservedPaths::from_walks(&walks, masked);
    let unique: HashSet<State> = walks.into_iter().flat_map(|walk| walk.states).collect();
    let mut examples: Vec<_> = unique
        .into_iter()
        .filter(|state| !masked.contains(state))
        .filter_map(|state| paths.distance(state).map(|distance| (state, f32::from(distance))))
        .collect();
    examples.sort_unstable_by_key(|&(state, _)| state);
    Ok((examples, paths.edges))
}

pub(super) fn held_out_states(panel: &[Puzzle]) -> HashSet<State> {
    panel
        .iter()
        .filter(|puzzle| puzzle.split != Split::Train)
        .flat_map(|puzzle| {
            std::iter::once(puzzle.state).chain(moves(puzzle.state).map(|(_, child)| child))
        })
        .collect()
}

pub(super) fn shuffle<T>(items: &mut [T], mut seed: u64) {
    for index in (1..items.len()).rev() {
        seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut sample = seed;
        sample = (sample ^ (sample >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        sample = (sample ^ (sample >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        sample ^= sample >> 31;
        items.swap(index, (sample % (index as u64 + 1)) as usize);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holdout_filters_labels_without_changing_walks() {
        let original = Corpus::generate(16, 24, 1, &HashSet::new()).unwrap();
        let held_out = HashSet::from([original.observations[1].0]);
        let expected: Vec<_> = original
            .observations
            .iter()
            .copied()
            .filter(|(state, _)| !held_out.contains(state))
            .collect();
        let masked = Corpus::generate(16, 24, 1, &held_out).unwrap();
        assert_eq!(masked.observations, expected);
        assert!(!masked.upper.contains_key(&original.observations[1].0));
        for state in masked.unique_states {
            let tightest = expected
                .iter()
                .filter(|(observed, _)| *observed == state)
                .map(|(_, value)| *value)
                .fold(f32::INFINITY, f32::min);
            assert_eq!(masked.upper[&state], tightest);
        }
    }
}
