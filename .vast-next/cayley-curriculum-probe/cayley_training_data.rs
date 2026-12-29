use super::puzzle::{moves, Puzzle, Split, State};
use super::random_walk_data;
use std::collections::{HashMap, HashSet};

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
        Self::generate_policy(walks, max_steps, seed, held_out, false)
    }

    pub(super) fn generate_policy(
        walks: usize,
        max_steps: u8,
        seed: u64,
        held_out: &HashSet<State>,
        non_backtracking: bool,
    ) -> Result<Self, String> {
        let mut observations = Vec::new();
        let mut upper = HashMap::<State, f32>::new();
        for walk in random_walk_data::generate_policy(walks, max_steps, seed, non_backtracking)? {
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
        Ok(Self {
            observations,
            upper,
            unique_states,
        })
    }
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
