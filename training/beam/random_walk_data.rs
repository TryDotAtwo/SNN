use crate::puzzle::{apply_move, State, GOAL, INVERSE_MOVES, MOVES};
use std::collections::HashSet;

#[derive(Debug, PartialEq, Eq)]
pub struct Walk {
    pub states: Vec<State>,
    pub first_steps: Vec<Option<u8>>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn legal_move(&mut self) -> u8 {
        // Reject the incomplete remainder bucket before taking the modulus.
        let count = MOVES as u64;
        let limit = u64::MAX - u64::MAX % count;
        loop {
            let value = self.next();
            if value < limit {
                return (value % count) as u8;
            }
        }
    }
}

pub fn generate(count: usize, max_steps: u8, seed: u64) -> Result<Vec<Walk>, String> {
    generate_policy(count, max_steps, seed, false)
}

pub fn generate_policy(
    count: usize,
    max_steps: u8,
    seed: u64,
    non_backtracking: bool,
) -> Result<Vec<Walk>, String> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|error| format!("cannot reserve {count} random walks: {error}"))?;
    let mut rng = SplitMix64(seed);
    let observations = usize::from(max_steps) + 1;
    let mut seen = HashSet::with_capacity(observations);
    for _ in 0..count {
        seen.clear();
        let mut state = GOAL;
        let mut states = Vec::with_capacity(observations);
        let mut first_steps = Vec::with_capacity(observations);
        seen.insert(state);
        states.push(state);
        first_steps.push(Some(0));
        let mut inverse = None;
        for step in 1..=max_steps {
            let action = loop {
                let action = rng.legal_move();
                if Some(action) != inverse {
                    break action;
                }
            };
            if non_backtracking {
                inverse = Some(INVERSE_MOVES[usize::from(action)]);
            }
            state = apply_move(state, action);
            states.push(state);
            first_steps.push(seen.insert(state).then_some(step));
        }
        result.push(Walk {
            states,
            first_steps,
        });
    }
    Ok(result)
}
