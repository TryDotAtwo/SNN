// All steps of new nonbacktracking scrambles. Reusing a short prefix in a
// different walk is intentional. k is an observation, not the true distance.
pub const HORIZON: usize = if MOVES == 18 { 26 } else { 45 };
pub fn extended_stream(
    seed: u64,
    walks: usize,
    length: usize,
    held: &[Task],
) -> impl Iterator<Item = Vec<Sample>> {
    let n = walks * length;
    assert_eq!(n % HORIZON, 0);
    assert_eq!(validation_starts().len(), 150);
    let mut excluded = HashSet::from([GOAL]);
    for task in held {
        excluded.insert(task.state);
        excluded.extend(moves(task.state).map(|(_, s)| s));
    }
    for file in ["hard", "validation"] {
        let csv = std::fs::read_to_string(format!("out/{file}{MOVES}.csv")).unwrap();
        for line in csv.lines().skip(1) {
            let a: State = line
                .split(',')
                .nth(2)
                .unwrap()
                .as_bytes()
                .try_into()
                .unwrap();
            let s = a.map(|x| x - b'0');
            excluded.insert(s);
            excluded.extend(moves(s).map(|(_, s)| s));
        }
    }
    let mut rng = WalkRng(seed ^ 0xe6211b264c6bc07d);
    let mut epoch = 24;
    let mut ends = HashSet::new();
    std::iter::repeat_with(move || {
        epoch += 1;
        let mut rows = Vec::with_capacity(n);
        let mut fingerprint = 0xcbf29ce484222325u64;
        let mut path = Vec::with_capacity(HORIZON);
        while rows.len() < n {
            path.clear();
            let mut prev = None;
            let mut s = GOAL;
            for _ in 0..HORIZON {
                let a = rng.step(prev);
                s = apply_move(s, a);
                if excluded.contains(&s) || path.iter().any(|&(b, _)| b == s) {
                    break;
                }
                path.push((s, a));
                prev = Some(a);
            }
            if path.len() != HORIZON || !ends.insert(s) {
                continue;
            }
            for (i, &(board, a)) in path.iter().enumerate() {
                let mut targets = [None; MOVES];
                let action = (a / 3 * 3 + [1u8, 0, 2][a as usize % 3]) as usize;
                targets[action] = Some(i as f32);
                for b in board {
                    fingerprint = (fingerprint ^ b as u64).wrapping_mul(0x100000001b3);
                }
                rows.push(Sample {
                    board,
                    label: (i + 1) as f32,
                    targets,
                });
            }
        }
        println!(
            "extended_epoch={epoch} horizon={HORIZON} walks={} n={n} order={fingerprint:016x}",
            n / HORIZON
        );
        rows
    })
}
