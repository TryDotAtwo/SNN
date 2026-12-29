//! Replay fixed first moves, independent of which children the policy keeps.
//! The root is a real cube. CUBE_TURN=1 sends only the incoming turn thereafter.
use super::*;
use cube_pilot_graph::turn;
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn board(digits: &str) -> State {
    let bytes: State = digits.as_bytes().try_into().expect("expected 48 stickers");
    assert!(bytes.iter().all(|c| (b'0'..=b'5').contains(c)));
    bytes.map(|c| c - b'0')
}

fn replay(
    output: &Path,
    changes: &Path,
    roots: &Path,
    policy: bool,
    input: turn::Input,
    mut values: impl FnMut(&[State], bool) -> Vec<(f64, Option<Scores>)>,
) {
    let mut tasks = BTreeMap::new();
    let roots_csv = fs::read_to_string(roots).unwrap();
    let mut lines = roots_csv.lines();
    assert!(lines.next().unwrap().starts_with("id,state,depth,"));
    for line in lines {
        let mut row = line.split(',');
        let id = row.next().unwrap().parse::<usize>().unwrap();
        let root = board(row.next().unwrap());
        let depth = row.next().unwrap().parse::<usize>().unwrap();
        assert!(tasks.insert(id, (root, depth, Vec::new())).is_none());
    }
    let changes_csv = fs::read_to_string(changes).unwrap();
    let mut lines = changes_csv.lines();
    assert!(lines.next().unwrap().starts_with("id,depth,state,closer"));
    for line in lines {
        let mut row = line.split(',');
        let id = row.next().unwrap().parse::<usize>().unwrap();
        let (root, depth, children) = tasks.get_mut(&id).expect("missing root");
        assert_eq!(row.next().unwrap().parse::<usize>().unwrap(), *depth);
        let digits = row.next().unwrap();
        let child = board(digits);
        let action = turn::between(*root, child);
        let closer = row.next().unwrap().parse::<bool>().unwrap();
        // Preserve the actual child in the report, outside the model payload.
        children.push((input.child(child, action), digits, closer));
    }

    let mut csv = String::from("id,depth,state,closer,root_value,child_value,change");
    if policy {
        for a in 0..MOVES {
            write!(csv, ",logit_{a}").unwrap();
        }
    }
    csv.push('\n');
    let (mut n, mut good) = (0, 0);
    let mut times = Vec::new();
    // Warm every child batch size that may require a separate captured graph.
    let &(warm, _, ref children) = tasks.values().find(|(_, _, c)| !c.is_empty()).unwrap();
    let warm_child = if input == turn::Input::Board { warm } else { children[0].0 };
    for w in 1..=WIDTH {
        values(&[warm], true);
        values(&[warm_child; WIDTH][..w], false);
    }
    for (id, (root, depth, children)) in tasks {
        if children.is_empty() {
            continue;
        }
        assert!(children.len() <= WIDTH, "too many children for root {id}");
        let boards: Vec<_> = children.iter().map(|c| c.0).collect();
        let before = values(&[root], true)[0].0;
        let start = Instant::now();
        let after = values(&boards, false);
        times.push(start.elapsed().as_secs_f64()*1e6);
        assert_eq!(after.len(), children.len());
        for ((_, digits, closer), (v, logits)) in children.into_iter().zip(after) {
            let change = v - before;
            assert!(change.is_finite(), "nonfinite prediction for {id}");
            write!(
                csv,
                "{id},{depth},{digits},{closer},{before:.9},{v:.9},{change:.9}"
            )
            .unwrap();
            if policy {
                for s in logits.expect("missing raw policy logits") {
                    assert!(s.is_finite(), "nonfinite logit for {id}");
                    write!(csv, ",{s}").unwrap();
                }
            }
            csv.push('\n');
            n += 1;
            good += usize::from(closer);
        }
    }
    assert!(n > 0, "no moves to score");
    fs::write(output, csv).unwrap();
    times.sort_by(f64::total_cmp);
    let total=times.iter().sum::<f64>();
    fs::write(output.with_extension("time.csv"),format!(
        "calls,children,per_child_us,median_call_us,p95_call_us\n{},{n},{:.5},{:.5},{:.5}\n",
        times.len(),total/n as f64,times[(times.len()-1)/2],times[(95*times.len()-1)/100]
    )).unwrap();
    println!("moves={n} closer={good} output={}", output.display());
}

pub(super) fn run(dir: &Path, name: &str, changes: &Path, roots: &Path) {
    let output = dir.join(format!("{name}_probe.csv"));
    let mode = std::env::var("CUBE_PATH_MODE").unwrap_or_else(|_| "integral".into());
    println!("probe_mode={mode}");
    match mode.as_str() {
        #[cfg(matched_cube)]
        "trans" => {
            let mut score = matched::probe_heads(dir);
            let policy = std::env::var("CUBE_PROBE_POLICY").as_deref() == Ok("1");
            return replay(&output, changes, roots, policy, turn::Input::Board, |boards, root| {
                score(boards)
                    .iter()
                    .map(|row| {
                        let logits = (policy && !root).then(|| row[..MOVES].try_into().unwrap());
                        (f64::from(LENGTH * row[MOVES]), logits)
                    })
                    .collect()
            });
        }
        #[cfg(cube_path)]
        "integral" | "delta" => std::env::set_var("CUBE_PATH_MODE", &mode),
        // The path-enabled library reads this at bind and accepts only delta
        // or integral. Independent inference goes through cube_many instead.
        "reset" => std::env::remove_var("CUBE_PATH_MODE"),
        _ => panic!("unsupported probe mode {mode} in this build"),
    }
    let mut net = Pure::new();
    net.load(dir, "final");
    net.native.cube_bind(&net.input.w, &net.readout.w);
    let policy = std::env::var("CUBE_PROBE_POLICY").as_deref() == Ok("1");
    let input = turn::Input::from_env();
    replay(&output, changes, roots, policy, input, |boards, _root| {
        let heads = match mode.as_str() {
            #[cfg(cube_path)]
            "integral" | "delta" => {
                // All children inherit slot zero of the immediately preceding root.
                let mut heads = vec![[0.; MOVES + 1]; boards.len()];
                path::heads_into(
                    &mut net,
                    boards,
                    &[0; WIDTH][..boards.len()],
                    _root,
                    &mut heads,
                );
                heads
            }
            _ => net.native.cube_many(boards),
        };
        heads
            .iter()
            .map(|h| {
                let v = f64::from(LENGTH * (0.45 + VALUE_SCALE * h[MOVES]));
                let logits = (policy && !_root).then(|| h[..MOVES].try_into().unwrap());
                (v, logits)
            })
            .collect()
    });
}
