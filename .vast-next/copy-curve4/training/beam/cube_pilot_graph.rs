//! Rubik 3×3×3 pilot. Only panel construction can access exact distances.
use std::collections::{HashMap, HashSet};

#[path = "cube_turn.rs"]
pub mod turn;

// CayleyPy rubik_cube_htm(4). U F R B L D row-major. A turn of one
// of 12 individual layers costs one step, including its inverse or half.
pub type State=[u8;96];
pub const MOVES:usize=36;
pub const GOAL:State={
    let mut g=[0;96];let mut i=0;
    while i<96 {g[i]=(i/16)as u8;i+=1;}g
};
fn tables()->[[u8;96];MOVES]{
    let id:State=std::array::from_fn(|i|i as u8);
    let mut out=[id;MOVES];
    let pos=|f:usize,r:usize,c:usize|16*f+4*r+c;
    for layer in 0..12 {
        let axis=layer/4;let s=layer%4;let mut p=id;
        for i in 0..4{
            let ring=match axis{
               0=>[pos(4,3-i,3-s),pos(5,s,3-i),pos(2,i,s),pos(0,3-s,i)],
               1=>[pos(0,i,s),pos(1,i,s),pos(5,i,s),pos(3,3-i,3-s)],
               _=>[pos(1,3-s,i),pos(4,3-s,i),pos(3,3-s,i),pos(2,3-s,i)]
            };
            for j in 0..4 {p[ring[j]]=ring[(j+1)%4] as u8;}
        }
        if s==0||s==3 {
            let face=[[1,3],[4,2],[5,0]][axis][s/3];
            let rev=if axis==1{s==3}else{s==0};
            for r in 0..4{for c in 0..4 {
                p[pos(face,r,c)]=if rev{pos(face,3-c,r)}else{pos(face,c,3-r)} as u8;
            }}
        }
        let mut inv=id;
        for (i,&j) in p.iter().enumerate(){inv[j as usize]=i as u8;}
        assert!(p.iter().enumerate().all(|(i,&j)|inv[j as usize] as usize==i));
        out[layer*3]=p;
        out[layer*3+1]=inv;
        out[layer*3+2]=p.map(|i|p[i as usize]);
        assert_eq!(out[layer*3+2].map(|i|out[layer*3+2][i as usize]),id);
    }
    out
}
#[inline] pub fn apply_move(board:State,action:u8)->State{
    static PERM:std::sync::OnceLock<[[u8;96];MOVES]>=std::sync::OnceLock::new();
    PERM.get_or_init(tables)[action as usize].map(|i|board[i as usize])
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
            None => (z % 36) as u8,
            Some(p) => {
                let a = (z % 33) as u8;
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

// Walk-length witnesses only. All scored parents are unique across epochs.
// Short prefixes remain useful for labels even after exhausting shallow shells.
pub fn panel(seed: u64) -> (Vec<Task>, Vec<Task>) {
    let cache = format!("out/panel-{MOVES}-{seed}.bin");
    const VALID: usize = 80;
    const TEST: usize = 300;
    if let Ok(blob) = std::fs::read(&cache) {
        let all = blob.chunks_exact(GOAL.len()+1).map(|r| Task{
            state:r[1..].try_into().unwrap(),depth:r[0] as usize
        }).collect::<Vec<_>>();
        assert_eq!(all.len(),4*(VALID+TEST));
        return (all[..4*VALID].to_vec(),all[4*VALID..].to_vec());
    }
    let mut rng = WalkRng(seed ^ 0x77624a59d73be914);
    let near = ball(GOAL,3);
    let mut taken = HashSet::new();
    let mut bytes = vec![];
    let mut split = |n| {
        let mut v=vec![];
        for depth in 4..=7 {
            for _ in 0..n { loop {
                let state = rng.walk(depth).last().unwrap();
                if taken.contains(&state) || moves(state).any(|(_,s)|taken.contains(&s)) ||
                    !near.is_disjoint(&ball(state,depth-4)) {continue;}
                taken.insert(state);
                taken.extend(moves(state).map(|(_,s)|s));
                v.push(Task{state,depth});
                bytes.push(depth as u8);
                bytes.extend(state);
                break;
            }}
        }
        v
    };
    let pair=(split(VALID),split(TEST));
    std::fs::write(&cache,bytes).unwrap();
    pair
}

pub fn samples(seed:u64, walks:usize, max_depth:usize, held:&[Task])->Vec<Sample>{
    walk_stream(seed,walks,max_depth,held).next().unwrap()
}

#[derive(Clone,Debug)]
pub struct Sample{
    pub board:State, pub label:f32, pub targets:[Option<f32>;MOVES]
}

pub fn walk_stream(seed:u64, walks:usize, length:usize, held:&[Task])->impl Iterator<Item=Vec<Sample>>{
    let mut rng=WalkRng(seed^0x4291288116d7f317);
    let mut excluded=HashSet::from([GOAL]);
    for task in held{
        excluded.insert(task.state);
        excluded.extend(moves(task.state).map(|(_,s)|s));
    }
    let mut scored=HashSet::new();
    let mut epoch=0;
    std::iter::repeat_with(move || {
        epoch+=1;
        let mut witnesses=HashMap::from([(GOAL,0usize)]);
        let mut data=Vec::with_capacity(walks*length);
        let mut hist=[0;21];
        let mut fingerprint=0xcbf29ce484222325u64;
        for _ in 0..walks {
            let mut path=Vec::with_capacity(20);
            'draw: loop {
                path.clear();
                let mut run=0;
                for s in rng.walk(20) {
                    if excluded.contains(&s) || path.contains(&s) {continue 'draw;}
                    path.push(s);
                    if scored.contains(&s){run=0;}else{run+=1;}
                    if run==length { break 'draw; }
                }
            }
            for (i,&b) in path.iter().enumerate(){
                let entry=witnesses.entry(b).or_insert(i+1);
                *entry=(*entry).min(i+1);
            }
            for &b in &path[path.len()-length..] {
                assert!(scored.insert(b));
                data.push(b);
            }
        }
        let rows=data.into_iter().map(|board|{
            let mut targets=[None;MOVES];
            for (a,child) in moves(board){targets[a as usize]=witnesses.get(&child).map(|&x|x as f32);}
            hist[witnesses[&board]]+=1;
            for b in board {fingerprint=(fingerprint^b as u64).wrapping_mul(0x100000001b3);}
            Sample{board,label:witnesses[&board] as f32,targets}
        }).collect();
        println!("fresh_epoch={epoch} unique_total={} order={fingerprint:016x} label_hist={hist:?}",scored.len());
        rows
    })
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
    const SLOTS: usize = 256;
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
    for _level in 0..budget {
        if frontier.is_empty(){break;}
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
