use super::frontier_training::{held_out_states, WIDTH};
use super::{frontier_replay, puzzle, Result, MASKED_TARGET};
use puzzle::{Distances, Puzzle, Split, State, MOVES};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

pub(super) const CHILDREN: usize = 24;
const PREFIX: usize = CHILDREN - MOVES;
const TRAIN_EPISODES: usize = 8;
const TEST_EPISODES: usize = 12;

pub(super) struct TrainingEpisode {
    pub(super) puzzle: State,
    pub(super) states: Vec<State>,
    pub(super) targets: Vec<u8>,
}

pub(super) struct HistoryCase {
    pub(super) puzzle: State,
    pub(super) alternate_puzzle: State,
    pub(super) parent: State,
    pub(super) a: Vec<State>,
    pub(super) b: Vec<State>,
    pub(super) target: [u8; MOVES],
}

pub(super) struct Panel {
    pub(super) train: Vec<TrainingEpisode>,
    pub(super) train_history: Vec<HistoryCase>,
    pub(super) held_out: Vec<HistoryCase>,
}

struct Episode {
    puzzle: State,
    states: Vec<State>,
    parents: Vec<State>,
    distances: Vec<u8>,
}

fn read_episodes(
    path: &Path,
    exact: &Distances,
    puzzles: &[Puzzle],
    split: Split,
) -> Result<Vec<Episode>> {
    let expected: HashSet<_> = puzzles
        .iter()
        .filter(|puzzle| puzzle.split == split)
        .map(|puzzle| puzzle.state)
        .collect();
    let trace = fs::read_to_string(path)?;
    let (_, layers) = frontier_replay::parse_layers(&trace)?;
    let mut seen = HashSet::new();
    let mut episodes: Vec<Episode> = Vec::with_capacity(expected.len());
    for layer in layers {
        if layer.width != WIDTH {
            return Err("sibling history panel requires width-8 teacher frontiers".into());
        }
        if layer.number == 0 {
            if !expected.contains(&layer.puzzle)
                || !seen.insert(layer.puzzle)
                || layer.children.len() != MOVES
                || layer.children[0].parent != layer.puzzle
            {
                return Err("unexpected opening in the sibling history panel".into());
            }
            episodes.push(Episode {
                puzzle: layer.puzzle,
                states: Vec::with_capacity(CHILDREN),
                parents: Vec::with_capacity(CHILDREN / MOVES),
                distances: Vec::with_capacity(CHILDREN),
            });
        }
        let episode = episodes.last_mut().ok_or("missing opening frontier")?;
        let take = layer.children.len().min(CHILDREN - episode.states.len());
        for (tri, target) in layer.children[..take]
            .chunks_exact(MOVES)
            .zip(layer.distances[..take].chunks_exact(MOVES))
        {
            for (child, &distance) in tri.iter().zip(target) {
                if exact.get(child.state) != distance {
                    return Err("history panel frontier differs from exact reverse BFS".into());
                }
                episode.states.push(child.state);
                episode.distances.push(distance);
            }
            episode.parents.push(tri[0].parent);
        }
    }
    if seen != expected {
        return Err("incomplete teacher split in sibling history panel".into());
    }
    episodes.retain(|episode| episode.states.len() == CHILDREN);
    Ok(episodes)
}

fn has_order(distances: &[u8]) -> bool {
    distances.iter().any(|&distance| distance != distances[0])
}

fn history_cases(episodes: &[&Episode]) -> Result<Vec<HistoryCase>> {
    let mut cases = Vec::with_capacity(episodes.len());
    for (index, episode) in episodes.iter().enumerate() {
        let alternate = episodes[(index + 1) % episodes.len()];
        let mut b = alternate.states[..PREFIX].to_vec();
        b.extend_from_slice(&episode.states[PREFIX..]);
        cases.push(HistoryCase {
            puzzle: episode.puzzle,
            alternate_puzzle: alternate.puzzle,
            parent: episode.parents[PREFIX / MOVES],
            a: episode.states.clone(),
            b,
            target: episode.distances[PREFIX..].try_into()?,
        });
    }
    Ok(cases)
}

pub(super) fn load(teacher: &Path) -> Result<Panel> {
    let exact = Distances::new();
    let puzzles = puzzle::dataset(&exact);
    let masked = held_out_states(&puzzles);
    let train_source = read_episodes(
        &teacher.join("train_frontiers.csv"),
        &exact,
        &puzzles,
        Split::Train,
    )?;
    let train_selected: Vec<_> = train_source
        .iter()
        .filter(|episode| {
            has_order(&episode.distances[PREFIX..])
                && episode.states[PREFIX..]
                    .iter()
                    .all(|state| !masked.contains(state))
        })
        .take(TRAIN_EPISODES)
        .collect();
    let train: Vec<_> = train_selected
        .iter()
        .map(|episode| {
            let mut targets = episode.distances.clone();
            for (siblings, labels) in episode
                .states
                .chunks_exact(MOVES)
                .zip(targets.chunks_exact_mut(MOVES))
            {
                if siblings.iter().any(|state| masked.contains(state)) {
                    labels.fill(MASKED_TARGET);
                }
            }
            TrainingEpisode {
                puzzle: episode.puzzle,
                states: episode.states.clone(),
                targets,
            }
        })
        .collect();
    let supervised: HashSet<_> = train
        .iter()
        .flat_map(|episode| episode.states.iter().zip(&episode.targets))
        .filter_map(|(&state, &target)| (target != MASKED_TARGET).then_some(state))
        .collect();
    let test_source = read_episodes(
        &teacher.join("test_frontiers.csv"),
        &exact,
        &puzzles,
        Split::Test,
    )?;
    let mut test_parents = HashSet::new();
    let test_selected: Vec<_> = test_source
        .iter()
        .filter(|episode| {
            has_order(&episode.distances[PREFIX..])
                && episode.states[PREFIX..]
                    .iter()
                    .all(|state| !supervised.contains(state))
                && test_parents.insert(episode.parents[PREFIX / MOVES])
        })
        .take(TEST_EPISODES)
        .collect();
    if (train_selected.len(), test_selected.len()) != (TRAIN_EPISODES, TEST_EPISODES) {
        return Err(
            "too few distinct ordered train or held-out triples at the panel cutoff".into(),
        );
    }
    Ok(Panel {
        train,
        train_history: history_cases(&train_selected)?,
        held_out: history_cases(&test_selected)?,
    })
}
