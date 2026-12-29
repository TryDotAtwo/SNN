//! rustc --edition=2021 -O training/beam/cube_learn_moves.rs
//! ./cube_learn_moves OUTPUT.bin
//! Each byte [action * 48 + destination] is the learned source sticker.
#[allow(dead_code)]
mod cube_pilot_graph;

use cube_pilot_graph::{panel, turn, walk_stream, MOVES};
use std::{env, fs, io};

const SEED: u64 = 1;
const WALKS: usize = 2048;
const DEPTH: usize = 8;
const STICKERS: usize = 48;

fn main() -> io::Result<()> {
    let output = env::args_os()
        .nth(1)
        .ok_or_else(|| io::Error::other("usage: cube_learn_moves OUTPUT.bin"))?;
    let (mut held, test) = panel(SEED);
    assert_eq!((held.len(), test.len()), (20, 20));
    held.extend(test);
    let data = walk_stream(SEED, WALKS, DEPTH, &held).next().unwrap();
    assert_eq!(data.len(), WALKS * DEPTH);

    // Only adjacent observations within the same walk. No synthetic first
    // transition from the solved cube and no transitions between walks.
    let mut errors = vec![[[0u32; STICKERS]; STICKERS]; MOVES];
    let mut seen = [0usize; MOVES];
    for walk in data.chunks_exact(DEPTH) {
        for pair in walk.windows(2) {
            let before = pair[0].board;
            let after = pair[1].board;
            let a = usize::from(turn::between(before, after));
            assert!(a < MOVES, "missing action for observed transition");
            seen[a] += 1;
            for (dst, &target) in after.iter().enumerate() {
                let row = &mut errors[a][dst];
                for (cost, &color) in row.iter_mut().zip(&before) {
                    *cost += u32::from(color != target);
                }
            }
        }
    }

    let mut gather = Vec::with_capacity(MOVES * STICKERS);
    let mut missed = [0usize; MOVES];
    let mut min_gap = u32::MAX;
    for (a, rows) in errors.iter().enumerate() {
        assert!(seen[a] > 0, "no observations for action {a}");
        let mut used = [false; STICKERS];
        for (dst, row) in rows.iter().enumerate() {
            let (src, &best) = row.iter().enumerate().min_by_key(|&(_, x)| x).unwrap();
            let runner_up = row
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (i != src).then_some(x))
                .min()
                .unwrap();
            assert!(
                best < runner_up,
                "action {a}, destination {dst} has tied sources"
            );
            assert!(!used[src], "action {a} uses source {src} twice");
            used[src] = true;
            min_gap = min_gap.min(runner_up - best);
            missed[a] += best as usize;
            gather.push(src as u8);
        }
    }
    let events = seen.iter().sum::<usize>();
    let total = events * STICKERS;
    let wrong = missed.iter().sum::<usize>();
    fs::write(&output, &gather)?;
    println!("observations_by_action={seen:?} color_errors_by_action={missed:?}");
    println!(
        "seed={SEED} epoch=1 walks={WALKS} depth={DEPTH} events={events} coverage={MOVES}/{MOVES} unique_bijections={MOVES} min_error_gap={min_gap} correct={}/{total} fit={:.6}% bytes={}",
        total - wrong, 100. * (total - wrong) as f64 / total as f64, gather.len()
    );
    Ok(())
}
