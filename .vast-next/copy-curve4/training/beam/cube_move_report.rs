//! Post hoc only. Usage: cube-move-report K5_probe.csv K10_probe.csv ...
//! Policy metrics are conditional on an optimal first move in the fixed panel.
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{ball, moves, State, GOAL, MOVES};
use std::{collections::BTreeMap, env, fs, path::Path};

type Logits = [f64; MOVES];
type Key = (usize, usize, State, bool);
type Rows = BTreeMap<Key, (f64, Logits)>;

fn read(file: &str) -> Rows {
    let text = fs::read_to_string(file).unwrap();
    let mut lines = text.lines();
    let mut columns = String::from("id,depth,state,closer,root_value,child_value,change");
    for a in 0..MOVES {
        columns.push_str(&format!(",logit_{a}"));
    }
    assert_eq!(
        lines.next().unwrap(),
        columns,
        "{file}: expected CUBE_PROBE_POLICY=1"
    );
    let mut rows = BTreeMap::new();
    for line in lines {
        let mut f = line.split(',');
        let id = f.next().unwrap().parse().unwrap();
        let depth = f.next().unwrap().parse().unwrap();
        let digits: State = f.next().unwrap().as_bytes().try_into().unwrap();
        let state = digits.map(|b| b - b'0');
        let closer = f.next().unwrap().parse().unwrap();
        let change: f64 = f.nth(2).unwrap().parse().unwrap();
        let logits: Logits = std::array::from_fn(|_| f.next().unwrap().parse().unwrap());
        assert!(change.is_finite() && logits.iter().all(|x| x.is_finite()));
        assert!(rows
            .insert((id, depth, state, closer), (change, logits))
            .is_none());
    }
    rows
}

// For a root of depth D, two moves cannot reach a distance below D-2.
// Finding any path of length <= D-2 therefore certifies an optimal second move.
fn targets(rows: &Rows) -> BTreeMap<Key, [bool; MOVES]> {
    let goals = [ball(GOAL, 2), ball(GOAL, 3)];
    let mut labels = BTreeMap::new();
    for &key @ (_, depth, child, closer) in rows.keys() {
        if !closer {
            continue;
        }
        assert!((4..=7).contains(&depth));
        let radius = depth - 2;
        let mut ok = [false; MOVES];
        for (a, state) in moves(child) {
            ok[a as usize] = if radius <= 3 {
                goals[radius - 2].contains(&state)
            } else {
                !goals[1].is_disjoint(&ball(state, radius - 3))
            };
        }
        assert!(
            ok.contains(&true),
            "missing optimal continuation for {key:?}"
        );
        labels.insert(key, ok);
    }
    labels
}

fn report(
    file: &str,
    rows: &Rows,
    labels: &BTreeMap<Key, [bool; MOVES]>,
    roots_csv: Option<&BTreeMap<usize, State>>,
) {
    let name = Path::new(file)
        .file_stem()
        .unwrap()
        .to_str()
        .unwrap()
        .trim_end_matches("_probe");
    let (mut good, mut other) = (0., 0.);
    let (mut hits, mut kept, mut ranks, mut mass) = (0, 0, 0, 0.);
    let mut groups = BTreeMap::<usize, [Vec<f64>; 2]>::new();
    let mut bins = BTreeMap::<usize, [usize; 3]>::new();
    for (&key @ (id, _, _, closer), &(change, logits)) in rows {
        let changed = roots_csv.map_or(0, |orig| {
            orig[&id].iter().zip(&key.2).filter(|(a, b)| a != b).count()
        });
        bins.entry(changed).or_default()[0] += 1;
        groups.entry(id).or_default()[usize::from(closer)].push(change);
        if !closer {
            other += change;
            continue;
        }
        good += change;
        let valid = &labels[&key];
        let mut actions: [usize; MOVES] = std::array::from_fn(|i| i);
        // Higher raw logits are better. Preserve move order on exact ties.
        actions.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let rank = 1 + actions.iter().position(|&a| valid[a]).unwrap();
        let bin = bins.get_mut(&changed).unwrap();
        bin[1] += 1;
        bin[2] += usize::from(rank == 1);
        hits += usize::from(rank == 1);
        kept += usize::from(rank <= 8);
        ranks += rank;
        let weights = logits.map(|x| (x - logits[actions[0]]).exp());
        let optimal: f64 = (0..MOVES).filter(|&a| valid[a]).map(|a| weights[a]).sum();
        mass += optimal / weights.iter().sum::<f64>();
    }
    if roots_csv.is_some() {
        for (k, [all, good, hits]) in bins {
            println!("{name},{k},{all},{good},{hits}");
        }
        return;
    }
    // Same weighting as cube_segment_report: half credit for a tie, one
    // vote per root with both types regardless of its number of children.
    let (mut roots, mut paired) = (0, 0.);
    for [b, a] in groups.values() {
        if a.is_empty() || b.is_empty() {
            continue;
        }
        let mut wins = 0.;
        for x in a {
            for y in b {
                wins += if x < y {
                    1.
                } else if x == y {
                    0.5
                } else {
                    0.
                };
            }
        }
        paired += wins / (a.len() * b.len()) as f64;
        roots += 1;
    }
    assert!(roots > 0, "no comparable first moves");
    let n = labels.len();
    let m = rows.len() - n;
    let count = n as f64;
    println!(
        "{name},{n},{m},{:.6},{:.6},{roots},{:.6},{hits},{kept},{:.6},{:.6},{:.6},{:.6}",
        good / count,
        other / m as f64,
        paired / roots as f64,
        hits as f64 / count,
        kept as f64 / count,
        ranks as f64 / count,
        mass / count
    );
}

fn correct(rows: &Rows, labels: &BTreeMap<Key, [bool; MOVES]>) -> Vec<bool> {
    labels
        .iter()
        .map(|(key, ok)| {
            let scores = &rows[key].1;
            let mut a = 0;
            for i in 1..MOVES {
                if scores[i] > scores[a] {
                    a = i;
                }
            }
            ok[a]
        })
        .collect()
}

fn main() {
    let mut files = env::args().skip(1);
    let first = files.next().expect("cube-move-report FILE_probe.csv ...");
    let reference = read(&first);
    let labels = targets(&reference);
    if env::var_os("CUBE_COMPARE_ENDPOINTS").is_some() {
        let early = correct(&reference, &labels);
        println!("early,late,both_correct,only_early,only_late,neither");
        let stem = |s: &str| {
            Path::new(s)
                .file_stem()
                .unwrap()
                .to_str()
                .unwrap()
                .trim_end_matches("_probe")
                .to_owned()
        };
        for file in files {
            let later = read(&file);
            assert!(later.keys().eq(reference.keys()));
            let mut n = [0; 4];
            for (&a, b) in early.iter().zip(correct(&later, &labels)) {
                n[2 * (a as usize) + (b as usize)] += 1;
            }
            println!(
                "{},{},{},{},{},{}",
                stem(&first),
                stem(&file),
                n[3],
                n[2],
                n[1],
                n[0]
            );
        }
        return;
    }
    let roots = env::var_os("CUBE_CHANGE_ROOTS").map(|file| {
        fs::read_to_string(file)
            .unwrap()
            .lines()
            .skip(1)
            .map(|line| {
                let mut row = line.split(',');
                let id = row.next().unwrap().parse::<usize>().unwrap();
                let digits: State = row.next().unwrap().as_bytes().try_into().unwrap();
                (id, digits.map(|d| d - b'0'))
            })
            .collect::<BTreeMap<_, _>>()
    });
    if roots.is_some() {
        println!("mode,changed_stickers,n,good,top1_hits");
    } else {
        println!("mode,good,other,mean_good,mean_other,n_roots_with_both,paired_rank_fraction,top1_hits,top8_hits,top1_fraction,top8_fraction,mean_best_rank,mean_optimal_mass");
    }
    report(&first, &reference, &labels, roots.as_ref());
    for file in files {
        let rows = read(&file);
        assert!(
            rows.keys().eq(reference.keys()),
            "{file}: fixed moves differ"
        );
        report(&file, &rows, &labels, roots.as_ref());
    }
}
