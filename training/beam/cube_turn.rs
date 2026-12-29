//! Board-independent incoming turns. The first two bytes encode the HTM
//! action in base six. Each following color appears seven or eight times.
use super::{moves, State, MOVES};

/// Infer the forward action between two real, consecutive cube states.
/// Never call this across a trajectory boundary or on an encoded turn.
pub fn between(before: State, after: State) -> u8 {
    moves(before)
        .find(|(_, child)| *child == after)
        .expect("turn requires adjacent cube positions")
        .0
}

const fn codebook() -> [State; MOVES] {
    let mut rows = [[0u8; 48]; MOVES];
    let mut rng = 0x3adf_07c1_5824_b9e6u64;
    let mut a = 0;
    while a < MOVES {
        rows[a][0] = (a % 6) as u8;
        rows[a][1] = (a / 6) as u8;
        // Shuffle the balanced tail at compile time, independently of any
        // training, walk or search RNG. Rotate which four colors occur eight times.
        let mut i = 2;
        while i < 48 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = 2 + (rng % (i - 1) as u64) as usize;
            rows[a][i] = rows[a][j];
            rows[a][j] = ((a + i - 2) % 6) as u8;
            i += 1;
        }
        a += 1;
    }
    rows
}

const CODES: [State; MOVES] = codebook();

#[inline]
pub fn code(action: u8) -> State {
    CODES[action as usize]
}

#[cfg(cube_frontier)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Input {
    Board,
    Turn,
    Blind,
}

#[cfg(cube_frontier)]
impl Input {
    pub fn from_env() -> Self {
        if std::env::var("CUBE_TURN").as_deref() != Ok("1") {
            Self::Board
        } else if std::env::var("CUBE_BLIND_TURN").as_deref() == Ok("1") {
            Self::Blind
        } else {
            Self::Turn
        }
    }

    #[inline]
    pub fn child(self, board: State, action: u8) -> State {
        match self {
            Self::Board => board,
            Self::Turn => code(action),
            Self::Blind => code(0),
        }
    }
}

/// Replay only recorded shortest solutions. Rank the prescribed action,
/// even if a different action could also lie on a shortest path.
#[cfg(all(cube_frontier, cube_path))]
pub fn scripted(
    file: &std::path::Path,
    input: Input,
    mut score: impl FnMut(State, bool) -> [f32; MOVES],
) -> String {
    use std::{collections::BTreeMap, fmt::Write};
    let csv = std::fs::read_to_string(file).unwrap();
    let mut rows = csv.lines();
    assert_eq!(
        rows.next(),
        Some("id,state,depth,length,expanded,ms,actions")
    );
    let mut stats = BTreeMap::<(usize, usize), [usize; 4]>::new();
    for row in rows {
        let fields: Vec<_> = row.split(',').collect();
        let depth: usize = fields[2].parse().unwrap();
        if fields[3].parse::<usize>().ok() != Some(depth) {
            continue;
        }
        let digits: State = fields[1].as_bytes().try_into().unwrap();
        assert!(digits.iter().all(|c| (b'0'..=b'5').contains(c)));
        let mut board = digits.map(|c| c - b'0');
        let mut payload = board;
        let actions = fields[6].split_ascii_whitespace();
        assert_eq!(actions.clone().count(), depth);
        for (step, text) in actions.enumerate() {
            // No future action or length is fed to the model.
            let costs = score(payload, step == 0);
            assert!(costs.iter().all(|x| x.is_finite()));
            let a: usize = text.parse().unwrap();
            let rank = 1
                + (0..MOVES)
                    .filter(|&i| costs[i].total_cmp(&costs[a]).then(i.cmp(&a)).is_lt())
                    .count();
            let totals = stats.entry((depth, step)).or_default();
            totals[0] += 1;
            totals[1] += usize::from(rank == 1);
            totals[2] += usize::from(rank <= 8);
            totals[3] += rank;
            board = super::apply_move(board, a as u8);
            payload = input.child(board, a as u8);
        }
        assert_eq!(
            board,
            super::GOAL,
            "script does not solve row {}",
            fields[0]
        );
    }
    assert!(!stats.is_empty(), "no recorded shortest solutions");
    let mut out = String::from("root_depth,step,remaining,n,top1_hits,top8_hits,mean_rank\n");
    for ((depth, step), [n, top1, top8, sum]) in stats {
        writeln!(
            out,
            "{depth},{step},{},{n},{top1},{top8},{:.6}",
            depth - step,
            sum as f64 / n as f64
        )
        .unwrap();
    }
    out
}
