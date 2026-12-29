// Uncertified random-walk starts. Preserve a scramble witness for every
// published start. No two successive moves of the same axis use the
// same slice until a noncommuting axis intervenes.
pub fn hard_starts() -> Vec<Task> {
    let file = format!("out/hard{MOVES}.csv");
    if let Ok(csv) = std::fs::read_to_string(&file) {
        return csv
            .lines()
            .skip(1)
            .map(|l| {
                let r = l.split(',').collect::<Vec<_>>();
                let depth = r[1].parse().unwrap();
                let digits: State = r[2].as_bytes().try_into().unwrap();
                Task {
                    state: digits.map(|c| c - b'0'),
                    depth,
                }
            })
            .collect();
    }
    let (v, t) = panel(super::SEED);
    let held = v.iter().chain(&t).copied().collect::<Vec<_>>();
    let mut banned = held.iter().map(|t| t.state).collect::<HashSet<_>>();
    for batch in
        walk_stream(super::SEED, super::WALKS, super::DEPTH, &held).take(super::BASE_EPOCHS)
    {
        banned.extend(batch.into_iter().map(|s| s.board));
    }
    banned.insert(GOAL);
    let mut rng = WalkRng(super::SEED ^ 0x99818bb612567faf);
    let mut starts = vec![];
    let mut text = String::from("id,scramble_length,state,scramble_moves\n");
    for d in [10, 15, 25, 50] {
        for _ in 0..50 {
            'candidate: loop {
                let mut state = GOAL;
                let mut path = Vec::new();
                let mut seen = HashSet::from([GOAL]);
                let mut axis = usize::MAX;
                let mut used = 0u16;
                while path.len() < d {
                    let a = rng.step(path.last().copied());
                    let layer = usize::from(a) / 3;
                    let incoming = layer / (MOVES / 9);
                    if incoming != axis {
                        used = 0;
                        axis = incoming;
                    }
                    if used & (1 << layer) != 0 {
                        continue;
                    }
                    used |= 1 << layer;
                    path.push(a);
                    state = apply_move(state, a);
                    if !seen.insert(state) {
                        continue 'candidate;
                    }
                }
                if !banned.insert(state) {
                    continue;
                }
                let digits: String = state.iter().map(|&x| char::from(b'0' + x)).collect();
                let turns = path.iter().map(u8::to_string).collect::<Vec<_>>().join(" ");
                text += &format!("{},{d},{digits},{turns}\n", starts.len());
                starts.push(Task { state, depth: d });
                break;
            }
        }
    }
    std::fs::write(file, text).unwrap();
    starts
}
