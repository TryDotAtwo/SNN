//! Rubik HTM. Learn a policy and a value from goal walks. The native SNN
//! contributes an additive correction, so disabling it preserves the same base.
#[cfg(native_snn)]
mod cube_native;
mod cube_pilot_graph;
#[cfg(pure_cube)]
mod cube_pure;
mod cube_transformer;
#[cfg(native_snn)]
use cube_native::Native;
use cube_pilot_graph::{panel, samples, search, Sample, State, Task, MOVES};
use cube_transformer::{Correction, CubeNet, Encoded};
use std::{cmp::Reverse, fs, io::Write, path::Path, time::Instant};

const SEED: u64 = 1;
const WALKS: usize = 2048;
const DEPTH: usize = 8;
const WIDTH: usize = 8;
fn beam_width()->usize {
    let w=std::env::var("CUBE_WIDTH").map_or(8,|w|w.parse().unwrap());
    assert!((1..=256).contains(&w));w
}
const BUDGET: usize = 128;
const BATCH: usize = 32;
const VALUE_WEIGHT: f32 = 8.0;
const LENGTH: f32 = 10.;
const POLICY_WEIGHT: f32 = 0.70;
const BASE_EPOCHS: usize = 24;
const BASE_RATE: f32 = 0.001;
const CORR_RATE: f32 = 0.001;
const CORR_EPOCHS: usize = 2;
type Scores = [f32; MOVES];
type Quality = (usize, usize, Reverse<usize>);

#[cfg(not(native_snn))]
struct Native;
#[cfg(not(native_snn))]
impl Native {
    fn forward(&mut self, _: &[f32], _: bool) -> [f32; 3992] {
        unreachable!()
    }
    fn backward(&mut self, _: &[f32]) -> [f32; 998] {
        unreachable!()
    }
    fn save(&self, _: &Path) {
        unreachable!()
    }
}

fn shuffle(order: &mut [usize], epoch: usize) {
    let mut x = SEED + epoch as u64;
    for i in (1..order.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        order.swap(i, (x % (i + 1) as u64) as usize);
    }
}

struct Prediction {
    encoded: Encoded,
    correction: Option<Correction>,
    logp: Scores,
    value: f32,
}
fn predict(net: &CubeNet, native: Option<&mut Native>, state: &State, train: bool) -> Prediction {
    let encoded = net.encode(state, native.is_some());
    let correction = native.map(|model| {
        let f = model.forward(&encoded.drive, train);
        net.residual(&encoded, &f[..1996])
    });
    let mut logits = encoded.scores;
    let mut value = encoded.value;
    if let Some(c) = &correction {
        value += c.value;
        for (s, d) in logits.iter_mut().zip(c.scores) {
            *s += d;
        }
    }
    let max = logits.into_iter().fold(f32::NEG_INFINITY, f32::max);
    let z = logits.iter().map(|s| (s - max).exp()).sum::<f32>().ln();
    Prediction {
        encoded,
        correction,
        logp: logits.map(|s| s - max - z),
        value,
    }
}

fn ranked(p: &Prediction) -> Scores {
    p.logp.map(|logp| LENGTH * p.value - POLICY_WEIGHT * logp)
}
#[derive(Default)]
struct Loss {
    cross_entropy: f64,
    squared: f64,
    hit: usize,
}
fn train(
    net: &mut CubeNet,
    mut native: Option<&mut Native>,
    data: &[Sample],
    epoch: usize,
) -> Loss {
    let mut order: Vec<_> = (0..data.len()).collect();
    shuffle(&mut order, epoch);
    let mut stats = Loss::default();
    for (i, indices) in order.chunks(BATCH).enumerate() {
        net.zero_grad();
        for &idx in indices {
            let x = &data[idx];
            let p = predict(net, native.as_deref_mut(), &x.board, true);
            // Uniform over all children with a shorter witnessed route.
            // Unknown actions are not assigned a fabricated distance.
            let toward = x.targets.map(|t| t.is_some_and(|d| d < x.label));
            let count = toward.iter().filter(|&&b| b).count();
            assert!(count > 0);
            let best = (0..MOVES)
                .max_by(|&i, &j| p.logp[i].total_cmp(&p.logp[j]))
                .unwrap();
            stats.hit += toward[best] as usize;
            let gs = std::array::from_fn(|j| {
                let target = if toward[j] { 1. / count as f32 } else { 0. };
                stats.cross_entropy -= f64::from(target * p.logp[j]);
                p.logp[j].exp() - target
            });
            let err = p.value - x.label / LENGTH;
            stats.squared += f64::from(err * LENGTH).powi(2);
            let gv = VALUE_WEIGHT * err;
            match (&p.correction, native.as_deref_mut()) {
                (Some(c), Some(model)) => {
                    let g = net.backward_residual(&p.encoded, c, gs, gv);
                    let drive_grad = model.backward(&g);
                    net.backward_drive(&p.encoded, &drive_grad);
                }
                (None, None) => net.backward_base(&p.encoded, gs, gv),
                _ => unreachable!(),
            }
        }
        net.step(
            if native.is_some() {
                CORR_RATE
            } else {
                BASE_RATE
            },
            1. / indices.len() as f32,
        );
        if native.is_some() && (i + 1) * BATCH % 4096 == 0 {
            println!(
                "epoch {epoch}, SNN train {}/{}",
                (i + 1) * BATCH,
                data.len()
            );
        }
    }
    stats
}

struct Report {
    quality: Quality,
    expanded: usize,
    seconds: f64,
    rows: String,
    trace: String,
}
fn evaluate(net: &CubeNet, mut native: Option<&mut Native>, tasks: &[Task]) -> Report {
    evaluate_scorer(tasks, |s| {
        ranked(&predict(net, native.as_deref_mut(), s, false))
    })
}

fn evaluate_scorer(tasks: &[Task], mut scorer: impl FnMut(&State) -> Scores) -> Report {
    evaluate_search(tasks, |task, seen| {
        search(task, WIDTH, BUDGET, |s| {
            let scores = scorer(s);
            seen.push((*s, scores));
            scores
        })
    })
}

#[cfg(cube_frontier)]
fn evaluate_scorer_batched(
    tasks: &[Task],
    mut scorer: impl FnMut(&[State]) -> Vec<Scores>,
) -> Report {
    evaluate_search(tasks, |task, seen| {
        cube_pilot_graph::search_batched(task, beam_width(), BUDGET, |boards| {
            let scores = scorer(boards);
            let _ = &seen;
            scores
        })
    })
}

fn evaluate_search(
    tasks: &[Task],
    mut solve: impl FnMut(&Task, &mut Vec<(State, Scores)>) -> (Option<Vec<u8>>, usize),
) -> Report {
    let mut quality = (0, 0, Reverse(0));
    let mut expanded = 0;
    let mut seconds = 0.;
    let mut rows = String::from("id,state,depth,length,expanded,ms,actions\n");
    let mut trace = String::from("id,depth,layer,state,scores\n");
    for (i, task) in tasks.iter().enumerate() {
        let mut seen = Vec::with_capacity(BUDGET);
        let start = Instant::now();
        let (path, n) = solve(task, &mut seen);
        let elapsed = start.elapsed().as_secs_f64();
        seconds += elapsed;
        expanded += n;
        // No oracle in search. The root is followed by complete layers of
        // WIDTH parents up to depth 7, well before the budget truncation.
        for (j, (board, scores)) in seen.iter().take(0).enumerate() {
            let layer = if j == 0 { 0 } else { 1 + (j - 1) / WIDTH };
            let digits: String = board.iter().map(|&x| char::from(b'0' + x)).collect();
            let scores = scores
                .iter()
                .map(f32::to_string)
                .collect::<Vec<_>>()
                .join(" ");
            trace += &format!("{i},{},{layer},{digits},{scores}\n", task.depth);
        }
        if let Some(path) = &path {
            assert!(path.len() >= task.depth);
            quality.0 += usize::from(path.len() == task.depth);
            quality.1 += 1;
            quality.2 .0 += path.len() - task.depth;
        }
        let state: String = task.state.iter().map(|&c| char::from(b'0' + c)).collect();
        let length = path
            .as_ref()
            .map(|p| p.len().to_string())
            .unwrap_or_default();
        let actions = path
            .unwrap_or_default()
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(" ");
        rows += &format!(
            "{i},{state},{},{length},{n},{:.6},{actions}\n",
            task.depth,
            elapsed * 1000.
        );
    }
    Report {
        quality,
        expanded,
        seconds,
        rows,
        trace,
    }
}

fn fit(
    net: &mut CubeNet,
    mut native: Option<&mut Native>,
    out: &Path,
    datasets: impl Iterator<Item = Vec<Sample>>,
    val: &[Task],
    start_epoch: usize,
) {
    let (name, epochs) = if native.is_some() {
        ("residual", CORR_EPOCHS)
    } else {
        ("direct", BASE_EPOCHS)
    };
    let mut history = fs::File::create(out.join(format!("{name}_epochs.csv"))).unwrap();
    writeln!(history,"epoch,n,train_s,policy_ce,value_rmse,train_top1,valid_optimal,solved,excess,expanded,search_s").unwrap();
    let mut best: Option<Quality> = None;
    let mut selected = 0;
    for (offset, data) in datasets.take(epochs).enumerate() {
        let epoch = start_epoch + offset + 1;
        let start = Instant::now();
        let loss = train(net, native.as_deref_mut(), &data, epoch);
        let elapsed = start.elapsed().as_secs_f64();
        let rep = evaluate(net, native.as_deref_mut(), val);
        let (opt, solved, Reverse(excess)) = rep.quality;
        let n = data.len() as f64;
        let row = format!(
            "{epoch},{n},{elapsed:.4},{:.6},{:.6},{:.5},{opt},{solved},{excess},{},{:.5}",
            loss.cross_entropy / n,
            (loss.squared / n).sqrt(),
            loss.hit as f64 / n,
            rep.expanded,
            rep.seconds
        );
        println!("{name} {row}");
        writeln!(history, "{row}").unwrap();
        if best.map_or(true, |q| rep.quality > q) {
            net.save(&out.join(format!("{name}.bin"))).unwrap();
            if let Some(snn) = native.as_deref() {
                snn.save(&out.join("native.f32le"));
            }
            fs::write(out.join(format!("{name}_valid.csv")), rep.rows).unwrap();
            fs::write(out.join(format!("{name}_valid_trace.csv")), rep.trace).unwrap();
            best = Some(rep.quality);
            selected = epoch;
        }
    }
    fs::write(
        out.join(format!("{name}_selected.txt")),
        format!("epoch={selected}\n"),
    )
    .unwrap();
    println!("{name} selected {selected}");
}

#[cfg(native_snn)]
fn compare(net: &CubeNet, snn: &mut Native, out: &Path, val: &[Task], test: &[Task]) {
    let mut summary = fs::File::create(out.join("test.csv")).unwrap();
    writeln!(
        summary,
        "mode,n,optimal,solved,excess,parents,ticks,total_s,ms_per_puzzle,us_per_parent"
    )
    .unwrap();
    for name in ["direct", "residual"] {
        let mut native = if name == "direct" {
            None
        } else {
            Some(&mut *snn)
        };
        let _ = predict(net, native.as_deref_mut(), &val[0].state, false);
        let rep = evaluate(net, native.as_deref_mut(), test);
        let ticks = if native.is_some() {
            rep.expanded * cube_native::TICKS as usize
        } else {
            0
        };
        let (opt, solved, Reverse(excess)) = rep.quality;
        let row = format!(
            "{name},{},{opt},{solved},{excess},{},{ticks},{:.6},{:.5},{:.4}",
            test.len(),
            rep.expanded,
            rep.seconds,
            1e3 * rep.seconds / test.len() as f64,
            1e6 * rep.seconds / rep.expanded as f64
        );
        println!("test {row}");
        writeln!(summary, "{row}").unwrap();
        fs::write(out.join(format!("{name}_test.csv")), rep.rows).unwrap();
        fs::write(out.join(format!("{name}_test_trace.csv")), rep.trace).unwrap();
    }
}

// Inference never constructs a panel or a training walk. Only the facelets
// reach the predictor. The caller is responsible for cubie legality.
fn solve(dir: &Path, mode: &str, facelets: &str) {
    let mut state = [0u8; 96];
    assert!(
        facelets.len() == 96 && facelets.bytes().all(|b| (b'0'..=b'5').contains(&b)),
        "expected 48 digits, 0..5 in UFRBLD order, centers omitted"
    );
    for (out, digit) in state.iter_mut().zip(facelets.bytes()) {
        *out = digit - b'0';
    }
    for color in 0..6 {
        assert_eq!(state.iter().filter(|&&x| x == color).count(), 16);
    }
    let mut net = CubeNet::new(SEED);
    let mut native: Option<Native> = match mode {
        "direct" => None,
        #[cfg(native_snn)]
        "residual" => Some(Native::new(SEED, &dir.join("native.f32le"))),
        _ => panic!("use direct or residual (requires --cfg native_snn)"),
    };
    net.load(&dir.join(format!("{mode}.bin"))).unwrap();
    // Depth is not consulted by beam search.
    let (path, n) = search(&Task { state, depth: 0 }, WIDTH, BUDGET, |s| {
        ranked(&predict(&net, native.as_mut(), s, false))
    });
    match path {
        Some(actions) => println!("expanded={n} length={} actions={actions:?}", actions.len()),
        None => println!("expanded={n} no solution within budget"),
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    #[cfg(pure_cube)]
    if args[1].starts_with("pure-") {
        return cube_pure::run(&args);
    }
    let out = Path::new(&args[2]);
    if args[1] == "solve" {
        solve(out, &args[3], &args[4]);
        return;
    }
    fs::create_dir_all(out).unwrap();
    let (val, test) = panel(SEED);
    let held: Vec<_> = val.iter().chain(&test).copied().collect();
    let mut net = CubeNet::new(SEED);
    let fresh = args[1] == "base-fresh";
    let mut stream = cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held);
    #[cfg(native_snn)]
    if args[1] == "holdout" {
        let frozen = Path::new(&args[3]);
        let epoch: usize = fs::read_to_string(frozen.join("residual_selected.txt"))
            .unwrap()
            .trim()
            .strip_prefix("epoch=")
            .unwrap()
            .parse()
            .unwrap();
        let mut trained = std::collections::HashSet::new();
        for batch in stream.take(epoch) {
            trained.extend(batch.into_iter().map(|x| x.board));
        }
        let (_, _, starts) = cube_pilot_graph::panels(SEED, 50, &trained);
        let adjacent = starts
            .iter()
            .filter(|t| cube_pilot_graph::moves(t.state).any(|(_, c)| trained.contains(&c)))
            .count();
        println!(
            "n={} adjacent_to_training={adjacent} train_unique={} epochs={epoch}",
            starts.len(),
            trained.len()
        );
        net.load(&frozen.join("residual.bin")).unwrap();
        let mut snn = Native::new(SEED, &frozen.join("native.f32le"));
        compare(&net, &mut snn, out, &val, &starts);
        return;
    }
    #[cfg(native_snn)]
    if args[1] == "hybrid-next" {
        let selected = fs::read_to_string(out.join("direct_selected.txt")).unwrap();
        let epoch: usize = selected
            .trim()
            .strip_prefix("epoch=")
            .unwrap()
            .parse()
            .unwrap();
        assert!(fs::read_to_string(out.join("protocol.txt"))
            .unwrap()
            .contains("sampling=fresh_per_epoch"));
        // Generate exactly the next block of the same RNG stream. No new seed.
        let mut prior = std::collections::HashSet::new();
        for batch in stream.by_ref().take(epoch) {
            prior.extend(batch.into_iter().map(|s| s.board));
        }
        let block = stream.next().unwrap();
        let unseen = block.iter().filter(|x| !prior.contains(&x.board)).count();
        net.load(&out.join("direct.bin")).unwrap();
        let mut snn = Native::new(SEED, Path::new(&args[3]));
        println!(
            "epoch={} rows={} unseen_rows={unseen} native_rate={} ticks={} warm={}",
            epoch + 1,
            block.len(),
            cube_native::RATE,
            cube_native::TICKS,
            args[3]
        );
        let _ = predict(&net, None, &val[0].state, false);
        let base = evaluate(&net, None, &val);
        println!(
            "direct validation {:?} parents={} seconds={:.6}",
            base.quality, base.expanded, base.seconds
        );
        fs::write(out.join("direct_valid_trace.csv"), base.trace).unwrap();
        fs::write(out.join("direct_host_valid.csv"), base.rows).unwrap();
        fit(
            &mut net,
            Some(&mut snn),
            out,
            std::iter::once(block),
            &val,
            epoch,
        );
        return;
    }
    let data = if fresh {
        stream.next().unwrap()
    } else {
        samples(SEED, WALKS, DEPTH, &held)
    };
    let unique = data
        .iter()
        .map(|s| s.board)
        .collect::<std::collections::HashSet<_>>()
        .len();
    println!(
        "seed={SEED} walks={WALKS} depth={DEPTH} rows={} unique={unique} W={WIDTH} B={BUDGET} H=2",
        data.len()
    );
    match args[1].as_str() {
        "base" | "base-fresh" => {
            fs::write(out.join("protocol.txt"), format!("seed={SEED}\nwalks={WALKS}\ndepth={DEPTH}\nparents={}\nunique={unique}\nwidth={WIDTH}\nbudget={BUDGET}\nhistory=2\nbatch={BATCH}\nvalue_weight={VALUE_WEIGHT}\npolicy_cost={POLICY_WEIGHT}\nbase_lr={BASE_RATE}\ncorrection_lr={CORR_RATE}\n",data.len())).unwrap();
            if fresh {
                writeln!(
                    fs::OpenOptions::new()
                        .append(true)
                        .open(out.join("protocol.txt"))
                        .unwrap(),
                    "sampling=fresh_per_epoch\nunique_scope=first_epoch\nselection=validation_only"
                )
                .unwrap();
                fit(
                    &mut net,
                    None,
                    out,
                    std::iter::once(data).chain(stream),
                    &val,
                    0,
                );
            } else {
                fit(&mut net, None, out, std::iter::repeat(data), &val, 0);
            }
        }
        #[cfg(native_snn)]
        "hybrid" => {
            net.load(&out.join("direct.bin")).unwrap();
            let mut snn = Native::new(SEED, Path::new(&args[3]));
            println!(
                "native_rate={} ticks={} start={}",
                cube_native::RATE,
                cube_native::TICKS,
                args[3]
            );
            fit(
                &mut net,
                Some(&mut snn),
                out,
                std::iter::repeat(data),
                &val,
                0,
            );
            net.load(&out.join("residual.bin")).unwrap();
            snn.restore(&out.join("native.f32le"));
            compare(&net, &mut snn, out, &val, &test);
        }
        _ => panic!("expected base DIR or hybrid DIR WARM_CHECKPOINT (requires --cfg native_snn)"),
    }
}
