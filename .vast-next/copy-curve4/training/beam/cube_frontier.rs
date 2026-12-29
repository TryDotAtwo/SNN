//! Batched evaluation with one call per layer and no work past the budget.
use super::*;
#[path = "cube_route_panel.rs"]
pub(super) mod route_panel;

// Replay full, actually visited beam layers. Ignore action scores and all
// distance columns, so each model sees exactly the same input boards.
fn replay(
    trace: &Path, dir: &Path, name: &str, mut score: impl FnMut(&[State]) -> Vec<Scores>,
) {
    let mut boards = Vec::<State>::new();
    for line in fs::read_to_string(trace).unwrap().lines().skip(1) {
        let mut fields = line.split(',');
        if fields.nth(2).unwrap() == "0" { continue; }
        let board: State = fields.next().unwrap().as_bytes().try_into().unwrap();
        boards.push(board.map(|c| c - b'0'));
    }
    assert!(!boards.is_empty() && boards.len() % WIDTH == 0);
    let mut rows = String::from("model,batch,boards,calls,total_s,us_per_call,us_per_board\n");
    for n in [1,2,4,8] {
        let mut chunks = boards.chunks_exact(n);
        std::hint::black_box(score(&boards[..n]));
        let calls = chunks.len();
        let start = std::time::Instant::now();
        for batch in &mut chunks {
            std::hint::black_box(score(batch));
        }
        let seconds = start.elapsed().as_secs_f64();
        rows += &format!("{name},{n},{},{calls},{seconds:.7},{:.4},{:.4}\n",
            boards.len(),seconds*1e6/calls as f64,seconds*1e6/boards.len() as f64);
    }
    print!("{rows}");
    fs::write(dir.join(format!("{name}_replay.csv")),rows).unwrap();
}

fn evaluate(
    dir: &Path,
    name: &str,
    val: &[Task],
    hold: &[Task],
    mut score: impl FnMut(&[State]) -> Vec<Scores>,
) {
    if let Some(path) = std::env::var_os("CUBE_REPLAY_TRACE") {
        return replay(Path::new(&path),dir,name,score);
    }
    let warm: [State; BATCH] = std::array::from_fn(|i| val[i].state);
    if std::env::var("CUBE_GRAPH").as_deref() == Ok("1") {
        for n in 1..BATCH { assert_eq!(score(&warm[..n]).len(), n); }
    }
    assert_eq!(score(&warm).len(), BATCH);
    let rep = evaluate_scorer_batched(hold, &mut score);
    let (opt, solved, Reverse(excess)) = rep.quality;
    let summary=format!("mode,n,optimal,solved,excess,parents,total_s,ms_per_puzzle,us_per_parent\n{name},{},{opt},{solved},{excess},{},{:.7},{:.5},{:.4}\n",hold.len(),rep.expanded,rep.seconds,rep.seconds*1e3/hold.len() as f64,rep.seconds*1e6/rep.expanded as f64);
    print!("{summary}");
    fs::write(dir.join(format!("{name}_test.csv")), rep.rows).unwrap();
    fs::write(dir.join(format!("{name}_trace.csv")), rep.trace).unwrap();
    fs::write(dir.join(format!("{name}_summary.csv")), summary).unwrap();
}

pub(super) fn run(dir: &Path, name: &str) {
    let (val, hold) = route_panel::select();
    if name.starts_with("trans") {
        #[cfg(matched_cube)]
        evaluate(dir, name, &val, &hold, matched::frontier_scorer(dir));
        #[cfg(not(matched_cube))]
        panic!("Transformer frontier needs --cfg matched_cube");
    } else {
        let mut p = Pure::new();
        p.load(dir, "final");
        p.native.cube_bind(&p.input.w, &p.readout.w);
        evaluate(dir, name, &val, &hold, |boards| {
            p.native
                .cube_many(boards)
                .into_iter()
                .map(|h| {
                    let logits: Scores = h[..MOVES].try_into().unwrap();
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let z = logits.iter().map(|s| (s - max).exp()).sum::<f32>().ln();
                    let v = 0.45 + VALUE_SCALE * h[MOVES];
                    logits.map(|s| LENGTH * v - POLICY_WEIGHT * (s - max - z))
                })
                .collect()
        });
    }
}
