//! Pure 25-tick SNN. One affine input synapse bank maps active facelet events
//! to ROI currents. There is no token encoder, skip path or hidden decoder.
use super::*;
#[cfg(cube_batch)]
#[path="cube_batch.rs"]
mod batch;
#[cfg(cube_frontier)]
#[path="cube_frontier.rs"]
mod frontier;
#[cfg(all(cube_path, cube_frontier))]
#[path = "cube_path.rs"]
mod path;
#[cfg(cube_frontier)]
#[path = "cube_move_probe.rs"]
mod move_probe;
#[cfg(matched_cube)]
#[path = "cube_matched.rs"]
mod matched;
use std::{collections::HashSet, io::BufWriter};
const R: usize = 998;
const F: usize = 2 * R;
const IN: usize = 96 * 6 * R;
const OUT: usize = (MOVES + 1) * F;
const CENTER: f32 = 1.6;
const NATIVE_LR: f32 = 0.0003;
const VALUE_SCALE: f32 = 0.1;

#[cfg(any(cube_batch, matched_cube))]
fn epoch_order(n: usize, epoch: usize, by_walk: bool) -> Vec<usize> {
    if !by_walk {
        let mut order: Vec<_> = (0..n).collect();
        shuffle(&mut order, epoch);
        return order;
    }
    // walk_stream emits complete paths in the direction away from the goal.
    // Reverse each path separately so the move that just entered the board
    // does not itself reveal the direction back to the goal.
    const _: () = assert!(DEPTH == 8 && BATCH == 4 * DEPTH);
    assert_eq!(n, WALKS * DEPTH);
    let mut walks: Vec<_> = (0..WALKS).collect();
    shuffle(&mut walks, epoch);
    walks.into_iter().flat_map(|walk| {
        let start = walk * DEPTH;
        (start..start + DEPTH).rev()
    }).collect()
}

struct Bank {
    w: Vec<f32>,
    g: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}
impl Bank {
    fn new(n: usize) -> Self {
        Self {
            w: vec![0.; n],
            g: vec![0.; n],
            m: vec![0.; n],
            v: vec![0.; n],
        }
    }
    fn step(&mut self, t: i32, n: usize) {
        let c1 = BASE_RATE / (1. - 0.9_f32.powi(t));
        let c2 = 1. / (1. - 0.999_f32.powi(t));
        for i in 0..self.w.len() {
            let g = self.g[i] / n as f32;
            self.m[i] = 0.9 * self.m[i] + 0.1 * g;
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g;
            self.w[i] -= c1 * self.m[i] / ((c2 * self.v[i]).sqrt() + 1e-8);
            self.g[i] = 0.;
        }
    }
}
struct Pure {
    input: Bank,
    readout: Bank,
    native: Native,
}
struct Response {
    current: [f32; R],
    pooled: [f32; 4 * R],
    logp: Scores,
    value: f32,
}
impl Response {
    fn scores(&self) -> Scores {
        self.logp.map(|s| LENGTH * self.value - POLICY_WEIGHT * s)
    }
}
fn indices(b: &State) -> impl Iterator<Item = usize> + '_ {
    b.iter().enumerate().map(|(i, &c)| (6 * i + c as usize) * R)
}
fn target(s: &Sample) -> Scores {
    let mask = s.targets.map(|d| d.is_some_and(|v| v < s.label));
    let count = mask.iter().filter(|&&v| v).count();
    assert!(count > 0);
    mask.map(|p| if p { 1. / count as f32 } else { 0. })
}
impl Pure {
    fn new() -> Self {
        let mut seed = SEED;
        let mut random = || {
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            (((z ^ (z >> 31)) >> 40) as f32 / 8388608.) - 1.
        };
        let mut input = Bank::new(IN + R);
        for w in &mut input.w[..IN] {
            *w = random() * (0.22 / 2f32.sqrt());
        }
        input.w[IN..].fill(-0.56);
        let mut readout = Bank::new(OUT + MOVES + 1);
        for w in &mut readout.w[..OUT] {
            *w = random() * 0.012;
        }
        Self {
            input,
            readout,
            native: Native::random(SEED),
        }
    }
    fn save(&self, dir: &Path, name: &str) {
        self.native.save(&dir.join(format!("{name}.f32le")));
        let mut w = BufWriter::new(fs::File::create(dir.join(format!("{name}.io"))).unwrap());
        w.write_all(b"PUREC001").unwrap();
        for &x in self.input.w.iter().chain(&self.readout.w) {
            w.write_all(&x.to_le_bytes()).unwrap();
        }
        w.flush().unwrap();
    }
    fn load(&mut self, dir: &Path, name: &str) {
        self.native.restore(&dir.join(format!("{name}.f32le")));
        let buf = fs::read(dir.join(format!("{name}.io"))).unwrap();
        assert_eq!(&buf[..8], b"PUREC001");
        assert_eq!(
            buf.len(),
            8 + 4 * (self.input.w.len() + self.readout.w.len())
        );
        for (v, c) in self
            .input
            .w
            .iter_mut()
            .chain(&mut self.readout.w)
            .zip(buf[8..].chunks_exact(4))
        {
            *v = f32::from_le_bytes(c.try_into().unwrap());
        }
    }
    fn forward(&mut self, b: &State, train: bool) -> Response {
        self.forward_impl::<false>(b, train, &mut [0.; 3])
    }
    fn forward_impl<const PROFILE: bool>(&mut self, b: &State, train: bool, parts: &mut [f64;3]) -> Response {
        let time = || if PROFILE { Some(Instant::now()) } else { None };
        let start = time();
        let mut current: [f32; R] = self.input.w[IN..].try_into().unwrap();
        for i in indices(b) {
            for (x, &w) in current.iter_mut().zip(&self.input.w[i..i + R]) {
                *x += w;
            }
        }
        let native = time();
        let pooled = self.native.forward(&current, train);
        let readout = time();
        let mut heads = [0.; MOVES + 1];
        for (a, h) in heads.iter_mut().enumerate() {
            let row = &self.readout.w[a * F..(a + 1) * F];
            *h = self.readout.w[OUT + a]
                + row
                    .iter()
                    .zip(&pooled)
                    .map(|(w, x)| w * (x - CENTER))
                    .sum::<f32>();
        }
        let logits: Scores = heads[..MOVES].try_into().unwrap();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z = logits.iter().map(|s| (s - max).exp()).sum::<f32>().ln();
        let logp = logits.map(|x| x - max - z);
        let value = 0.45 + VALUE_SCALE * heads[MOVES];
        if PROFILE {
            parts[0] += native.unwrap().duration_since(start.unwrap()).as_secs_f64();
            parts[1] += readout.unwrap().duration_since(native.unwrap()).as_secs_f64();
            parts[2] += readout.unwrap().elapsed().as_secs_f64();
        }
        Response {
            current,
            pooled,
            logp,
            value,
        }
    }
    fn train_row(
        &mut self,
        s: &Sample,
        pos: usize,
        n: usize,
        rate: f32,
        l: &mut Loss,
    ) -> (f64, f64) {
        let f = self.forward(&s.board, true);
        let y = target(s);
        let best = (0..MOVES)
            .max_by(|&i, &j| f.logp[i].total_cmp(&f.logp[j]))
            .unwrap();
        l.hit += usize::from(y[best] > 0.);
        let err = f.value - s.label / LENGTH;
        l.squared += f64::from(err * LENGTH).powi(2);
        let mut g = [0.; F];
        for a in 0..=MOVES {
            let grad = if a == MOVES {
                VALUE_WEIGHT * err * VALUE_SCALE
            } else {
                l.cross_entropy -= f64::from(y[a] * f.logp[a]);
                f.logp[a].exp() - y[a]
            };
            self.readout.g[OUT + a] += grad;
            let row = &mut self.readout.g[a * F..(a + 1) * F];
            let w = &self.readout.w[a * F..(a + 1) * F];
            for i in 0..F {
                row[i] += grad * (f.pooled[i] - CENTER);
                g[i] += grad * w[i];
            }
        }
        let d = self.native.backward_batch(&g, rate, pos, n);
        for i in indices(&s.board).chain(std::iter::once(IN)) {
            for (v, &x) in self.input.g[i..i + R].iter_mut().zip(&d) {
                *v += x;
            }
        }
        (
            f.pooled[..F].iter().sum::<f32>() as f64 / (8 * F) as f64,
            d.iter().map(|x| x * x).sum::<f32>() as f64 / R as f64,
        )
    }
}
fn split() -> (Vec<Task>, Vec<Task>, Vec<Task>, HashSet<State>) {
    let (val, test) = panel(SEED);
    let held = val.iter().chain(&test).copied().collect::<Vec<_>>();
    let seen = cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held)
        .take(BASE_EPOCHS)
        .flatten()
        .map(|s| s.board)
        .collect::<HashSet<_>>();
    let (_, _, hold) = cube_pilot_graph::panels(SEED, 50, &seen);
    (val, held, hold, seen)
}
fn fit_pure(dir: &Path, frozen: bool) {
    let prefix = std::env::var("CUBE_STEPS").ok().map(|s|s.parse::<usize>().unwrap());
    let (val, test) = panel(SEED);
    let held = val.iter().chain(&test).copied().collect::<Vec<_>>();
    let rate = if frozen { 0. } else { NATIVE_LR };
    let mut net = Pure::new();
    net.save(dir, "initial");
    println!("seed={SEED} fresh={WALKS} depth={DEPTH} batch={BATCH} ticks={} native_lr={rate} lr={BASE_RATE}",cube_native::TICKS);
    let mut file = fs::File::create(dir.join("epochs.csv")).unwrap();
    writeln!(file,"epoch,n,train_s,policy_ce,value_rmse,train_top1,valid_optimal,solved,excess,expanded,search_s,mean_rate,drive_gradient_rms").unwrap();
    let mut best = None;
    for (offset, ds) in cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held)
        .take(BASE_EPOCHS)
        .enumerate()
    {
        let epoch = offset + 1;
        let start = Instant::now();
        let mut order: Vec<_> = (0..ds.len()).collect();
        shuffle(&mut order, epoch);
        let mut l = Loss::default();
        let (mut spikes, mut gradient) = (0., 0.);
        for (i, batch) in order.chunks(BATCH).take(prefix.unwrap_or(usize::MAX)).enumerate() {
            for (pos, &id) in batch.iter().enumerate() {
                let (r, g) = net.train_row(&ds[id], pos, batch.len(), rate, &mut l);
                spikes += r;
                gradient += g;
            }
            let t = (offset * ds.len().div_ceil(BATCH) + i + 1) as i32;
            net.input.step(t, batch.len());
            net.readout.step(t, batch.len());
            if epoch == 1 && (i + 1) % 128 == 0 {
                println!(
                    "first epoch {}/{} elapsed={:.2}s",
                    (i + 1) * BATCH,
                    ds.len(),
                    start.elapsed().as_secs_f64()
                );
            }
        }
        let secs = start.elapsed().as_secs_f64();
        if let Some(steps) = prefix {
            let n = (steps*BATCH).min(ds.len()) as f64;
            println!("serial n={n} seconds={secs:.6} ce={:.6} rmse={:.6} top1={:.6} parents_per_s={:.2}",l.cross_entropy/n,(l.squared/n).sqrt(),l.hit as f64/n,n/secs);
            return;
        }
        let n = ds.len() as f64;
        let rep = evaluate_scorer(&val, |s| net.forward(s, false).scores());
        let (opt, solved, Reverse(excess)) = rep.quality;
        let row = format!(
            "{epoch},{n},{secs:.5},{:.6},{:.6},{:.6},{opt},{solved},{excess},{},{:.5},{:.6},{:.9}",
            l.cross_entropy / n,
            (l.squared / n).sqrt(),
            l.hit as f64 / n,
            rep.expanded,
            rep.seconds,
            spikes / n,
            (gradient / n).sqrt()
        );
        println!("{row}");
        writeln!(file, "{row}").unwrap();
        if best.map_or(true, |q| rep.quality > q) {
            net.save(dir, "best");
            best = Some(rep.quality);
            fs::write(dir.join("best_epoch.txt"), epoch.to_string()).unwrap();
        }
        net.save(dir, "final");
    }
}

fn eval_into(
    dir: &Path,
    name: &str,
    val: &[Task],
    hold: &[Task],
    mut score: impl FnMut(&State) -> Scores,
) {
    let _ = score(&val[0].state);
    let rep = evaluate_scorer(hold, &mut score);
    save_evaluation(dir, name, hold, rep);
}

fn save_evaluation(dir: &Path, name: &str, hold: &[Task], rep: Report) {
    let (opt, solved, Reverse(excess)) = rep.quality;
    let summary=format!("mode,n,optimal,solved,excess,parents,total_s,ms_per_puzzle,us_per_parent\n{name},{},{opt},{solved},{excess},{},{:.7},{:.5},{:.4}\n",hold.len(),rep.expanded,rep.seconds,rep.seconds*1e3/hold.len() as f64,rep.seconds*1e6/rep.expanded as f64);
    print!("{summary}");
    fs::write(dir.join(format!("{name}_test.csv")), rep.rows).unwrap();
    fs::write(dir.join(format!("{name}_trace.csv")), rep.trace).unwrap();
    fs::write(dir.join(format!("{name}_summary.csv")), summary).unwrap();
}
fn direct(dir: &Path) {
    let (val, held, hold, _) = split();
    let mut net = CubeNet::new(SEED);
    // Identical stream, training order and score objective. Use the final
    // checkpoint regardless of validation quality in both arms.
    fit(
        &mut net,
        None,
        dir,
        cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held),
        &val,
        0,
    );
    net.save(&dir.join("transformer10.bin")).unwrap();
    eval_into(dir, "transformer", &val, &hold, |b| {
        ranked(&predict(&net, None, b, false))
    });
}
fn diagnostic(dir: &Path, net: &mut Pure) {
    let (_, held, hold, seen) = split();
    let mut stream = cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held);
    let mut used: HashSet<State> = hold.iter().map(|s| s.state).collect();
    let mut train = Vec::new();
    let mut test = Vec::new();
    for i in 0..=BASE_EPOCHS {
        let batch = stream.next().unwrap();
        if i != BASE_EPOCHS - 1 && i != BASE_EPOCHS {
            continue;
        }
        let (rows, quota) = if i == BASE_EPOCHS {
            (&mut test, 128)
        } else {
            (&mut train, 256)
        };
        let mut counts = [0; 4];
        for s in batch {
            let d = s.label as usize;
            if !(4..=7).contains(&d)
                || counts[d - 4] >= quota
                || (i == BASE_EPOCHS && seen.contains(&s.board))
                || !used.insert(s.board)
            {
                continue;
            }
            rows.push(s);
            counts[d - 4] += 1;
        }
        assert_eq!(counts, [quota; 4]);
    }
    let mut f = BufWriter::new(fs::File::create(dir.join("spikes.bin")).unwrap());
    let (mut hits, mut top8, mut rmse) = (0, 0, 0.);
    for (i, s) in train.iter().chain(&test).chain(&test[..64]).enumerate() {
        let pred = net.forward(&s.board, false);
        let y = target(s);
        if (1024..1536).contains(&i) {
            let mut order: Vec<_> = (0..MOVES).collect();
            order.sort_by(|&a, &b| pred.logp[b].total_cmp(&pred.logp[a]));
            hits += usize::from(y[order[0]] > 0.);
            top8 += usize::from(order[..8].iter().any(|&j| y[j] > 0.));
            rmse += f64::from(LENGTH * pred.value - s.label).powi(2);
        }
        f.write_all(&s.board).unwrap();
        for x in std::iter::once(&s.label)
            .chain(&y)
            .chain(&pred.current)
            .chain(&pred.pooled[..F])
        {
            f.write_all(&x.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
    let row = format!(
        "n,walk_top1_hits,walk_top8_hits,walk_rmse\n512,{hits},{top8},{:.5}\n",
        (rmse / 512.).sqrt()
    );
    fs::write(dir.join("trained_head.csv"), row).unwrap();
}
fn evaluate_only(dir: &Path, name: &str) {
    let (val, _, hold, _) = split();
    let mut p = Pure::new();
    p.load(dir, "final");
    if std::env::var_os("CUBE_PROFILE").is_some() {
        let mut us = [0.; 3];
        let _ = p.forward(&val[0].state, false);
        for q in &hold {
            std::hint::black_box(p.forward_impl::<true>(&q.state, false, &mut us).scores());
        }
        let [input, native, head] = us.map(|s| s * 1e6 / hold.len() as f64);
        println!("cpu_profile n={} mean_us input={input:.3} native={native:.3} head={head:.3}",hold.len());
        return;
    }
    eval_into(dir, name, &val, &hold, |b| p.forward(b, false).scores());
}

pub(super) fn run(args: &[String]) {
    let dir = Path::new(&args[2]);
    fs::create_dir_all(dir).unwrap();
    match args[1].as_str() {
        #[cfg(cube_batch)]
        "pure-batch" => batch::fit(dir, false),
        #[cfg(all(cube_batch, cube_path))]
        "pure-path-fit" => batch::fit(dir, true),
        #[cfg(all(cube_frontier, cube_path))]
        "pure-path-eval" => path::run(dir, &args[3]),
        #[cfg(all(cube_frontier, cube_path))]
        "pure-path-calibrate" => path::calibrate(dir, Path::new(&args[3])),
        #[cfg(cube_frontier)]
        "pure-frontier" => frontier::run(dir,&args[3]),
        #[cfg(cube_gpu_io)]
        "pure-gpu-eval" => {
            let (val, _, hold, _) = split();
            let mut p = Pure::new();
            p.load(dir, "final");
            p.native.cube_bind(&p.input.w, &p.readout.w);
            eval_into(dir, &args[3], &val, &hold, |b| {
                let h = p.native.cube_score(b);
                let logits: Scores = h[..MOVES].try_into().unwrap();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let z = logits.iter().map(|s| (s-max).exp()).sum::<f32>().ln();
                let v = 0.45 + VALUE_SCALE * h[MOVES];
                logits.map(|s| LENGTH*v - POLICY_WEIGHT*(s-max-z))
            });
        }
        #[cfg(matched_cube)]
        "pure-big-fit" | "pure-big-eval" => matched::run(dir,args[1]=="pure-big-fit"),
        "pure-fit" => fit_pure(dir, false),
        "pure-frozen" => fit_pure(dir, true),
        "pure-direct" => direct(dir),
        "pure-eval" => evaluate_only(dir, &args[3]),
        #[cfg(cube_frontier)]
        "pure-probe" if args.len() > 3 => {
            assert_eq!(args.len(), 6, "pure-probe DIR NAME CHANGES_CSV ROOTS_CSV");
            move_probe::run(dir, &args[3], Path::new(&args[4]), Path::new(&args[5]));
        }
        "pure-probe" => {
            let mut net = Pure::new();
            net.load(dir, "final");
            diagnostic(dir, &mut net);
        }
        "pure-solve" => {
            let mut p = Pure::new();
            p.load(dir, "final");
            let s = &args[3];
            assert!(s.len() == 48 && s.bytes().all(|x| (b'0'..=b'5').contains(&x)));
            let state: State = std::array::from_fn(|i| s.as_bytes()[i] - b'0');
            let (path, n) = search(&Task { state, depth: 0 }, WIDTH, BUDGET, |s| {
                p.forward(s, false).scores()
            });
            println!("expanded={n} actions={path:?}");
        }
        _ => panic!("unknown pure mode"),
    }
}
