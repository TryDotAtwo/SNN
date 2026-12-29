//! Size-matched CUDA Transformer. Use the same stream, labels, search and
//! metric code as pure SNN. Only the model's forward/backward path differs.
use super::*;
use std::ffi::{c_char, c_void, CString};

const OUTPUTS: usize = MOVES + 1;
type Row = [f32; OUTPUTS];
const _: () = assert!(BATCH == 32 && MOVES == 36);

extern "C" {
    fn cube_big_create(seed: u32) -> *mut c_void;
    fn cube_big_count(model: *mut c_void) -> usize;
    fn cube_big_destroy(model: *mut c_void);
    fn cube_big_check(model: *mut c_void, boards: *const u8, targets: *const f32) -> i32;
    fn cube_big_train(
        model: *mut c_void,
        boards: *const u8,
        targets: *const f32,
        scores: *mut f32,
    ) -> i32;
    fn cube_big_predict(model: *mut c_void, board: *const u8, scores: *mut f32) -> i32;
    #[cfg(cube_frontier)]
    fn cube_big_many(model: *mut c_void, boards: *const u8, scores: *mut f32, n: i32) -> i32;
    fn cube_big_save(model: *mut c_void, path: *const c_char) -> i32;
    fn cube_big_load(model: *mut c_void, path: *const c_char) -> i32;
}

#[cfg(cube_frontier)]
pub(super) fn probe_heads(dir: &Path) -> impl FnMut(&[State]) -> Vec<Row> {
    let mut net = TransformerGpu::new();
    net.checkpoint(&dir.join("final.bin"), false);
    move |boards| net.heads_many(boards)[..boards.len()].to_vec()
}

#[cfg(cube_frontier)]
pub(super) fn frontier_scorer(dir: &Path) -> impl FnMut(&[State]) -> Vec<Scores> {
    let mut net = TransformerGpu::new();
    net.checkpoint(&dir.join("final.bin"), false);
    // Invoke a method on the owning object so its CUDA handle stays live
    // for the full duration of the returned closure.
    move |boards| boards.chunks(BATCH).flat_map(|c|net.scores_many(c)).collect()
}

struct TransformerGpu(*mut c_void);
impl Drop for TransformerGpu {
    fn drop(&mut self) {
        unsafe { cube_big_destroy(self.0) }
    }
}

fn decode(scores: &Row) -> (Scores, f32) {
    let logits: Scores = scores[..MOVES].try_into().unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z = logits.iter().map(|s| (s - max).exp()).sum::<f32>().ln();
    assert!(
        z.is_finite() && scores[MOVES].is_finite(),
        "nonfinite Transformer output"
    );
    (logits.map(|x| x - max - z), scores[MOVES])
}

impl TransformerGpu {
    fn new() -> Self {
        let model = unsafe { cube_big_create(SEED as u32) };
        assert!(!model.is_null(), "cube_big_create failed");
        println!("matched_parameters={}", unsafe { cube_big_count(model) });
        Self(model)
    }
    fn checkpoint(&mut self, path: &Path, save: bool) {
        let cpath = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let op = if save { cube_big_save } else { cube_big_load };
        assert_eq!(
            unsafe { op(self.0, cpath.as_ptr()) },
            0,
            "checkpoint {}",
            path.display()
        );
    }
    fn scores(&mut self, board: &State) -> Scores {
        let mut scores = [0.; OUTPUTS];
        assert_eq!(
            unsafe { cube_big_predict(self.0, board.as_ptr(), scores.as_mut_ptr()) },
            0,
            "cube_big_predict"
        );
        let (logp, v) = decode(&scores);
        logp.map(|s| LENGTH * v - POLICY_WEIGHT * s)
    }
    #[cfg(cube_frontier)]
    fn heads_many(&mut self, boards: &[State]) -> [Row; BATCH] {
        assert!((1..=BATCH).contains(&boards.len()));
        let mut logits = [[0.; OUTPUTS]; BATCH];
        assert_eq!(
            unsafe {
                cube_big_many(
                    self.0,
                    boards.as_ptr().cast(),
                    logits.as_mut_ptr().cast(),
                    boards.len() as i32,
                )
            },
            0,
            "cube_big_many"
        );
        logits
    }
    #[cfg(cube_frontier)]
    fn scores_many(&mut self, boards: &[State]) -> Vec<Scores> {
        self.heads_many(boards)[..boards.len()]
            .iter()
            .map(|row| {
                let (logp, v) = decode(row);
                logp.map(|s| LENGTH * v - POLICY_WEIGHT * s)
            })
            .collect()
    }
    fn fit(&mut self, dir: &Path) {
        let (val, test) = panel(SEED);
        let held: Vec<_> = val.iter().chain(&test).copied().collect();
        println!(
            "seed={SEED} fresh={WALKS} depth={DEPTH} batch={BATCH} io_lr={BASE_RATE} fp32=true"
        );
        let mut file = fs::File::create(dir.join("epochs.csv")).unwrap();
        writeln!(file,"epoch,n,train_s,policy_ce,value_rmse,train_top1,valid_optimal,solved,excess,expanded,search_s").unwrap();
        let mut boundary_rng = SEED ^ 0x35a18ef4759102bb;
        let mut boards = [[0u8; 96]; BATCH];
        let mut targets = [[0.; OUTPUTS]; BATCH];
        let mut scores = [[0.; OUTPUTS]; BATCH];
        for (offset, ds) in cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held)
            .take(BASE_EPOCHS)
            .enumerate()
        {
            let epoch = offset + 1;
            let start = Instant::now();
            let mut check_s = 0.;
            let by_walk = std::env::var("CUBE_PATH_ORDER").as_deref() == Ok("1");
            let mut order = epoch_order(ds.len(), epoch, by_walk);
            for batch in order.chunks_exact_mut(BATCH){segment_batch(batch,&mut boundary_rng,true);}
            assert_eq!(ds.len() % BATCH, 0, "CUDA training uses complete batches");
            let mut l = Loss::default();
            for (i, batch) in order.chunks_exact(BATCH).enumerate() {
                for (j, &id) in batch.iter().enumerate() {
                    let sample = &ds[id];
                    boards[j] = sample.board;
                    targets[j][..MOVES].copy_from_slice(&target(sample));
                    targets[j][MOVES] = sample.label / LENGTH;
                }
                let x = boards.as_ptr().cast::<u8>();
                let y = targets.as_ptr().cast::<f32>();
                if epoch == 1 && i == 0 {
                    // No optimizer step, restores the exact initial weights.
                    let before = Instant::now();
                    assert_eq!(unsafe { cube_big_check(self.0, x, y) }, 0, "cube_big_check");
                    check_s = before.elapsed().as_secs_f64();
                    println!("first_batch_gradient_check_s={check_s:.5}");
                }
                assert_eq!(
                    unsafe { cube_big_train(self.0, x, y, scores.as_mut_ptr().cast::<f32>()) },
                    0,
                    "cube_big_train"
                );
                for (pred, t) in scores.iter().zip(&targets) {
                    let (logp, v) = decode(pred);
                    let chosen = (0..MOVES)
                        .max_by(|&a, &b| logp[a].total_cmp(&logp[b]))
                        .unwrap();
                    l.hit += usize::from(t[chosen] > 0.);
                    l.squared += f64::from((v - t[MOVES]) * LENGTH).powi(2);
                    for a in 0..MOVES {
                        l.cross_entropy -= f64::from(t[a] * logp[a]);
                    }
                }
            }
            let secs = start.elapsed().as_secs_f64() - check_s;
            let n = ds.len() as f64;
            let row=format!("{epoch},{n},{secs:.6},{:.6},{:.6},{:.6},,,,,",l.cross_entropy/n,(l.squared/n).sqrt(),l.hit as f64/n);
            writeln!(file,"{row}").unwrap();println!("{row}");
            if [1,2,4,6,8,10,12,16,20,24].contains(&epoch){
                let d=dir.join(format!("e{epoch}"));fs::create_dir_all(&d).unwrap();
                self.checkpoint(&d.join("final.bin"),true);
            }
            self.checkpoint(&dir.join("final.bin"), true);
        }
    }
}

pub(super) fn run(dir: &Path, fit: bool) {
    let mut net = TransformerGpu::new();
    if fit {
        net.fit(dir);
    } else {
        let (val, _, hold, _) = split();
        net.checkpoint(&dir.join("final.bin"), false);
        eval_into(dir, "matched", &val, &hold, |s| net.scores(s));
    }
}
fn segment_batch(batch: &mut [usize], rng: &mut u64, mixed: bool) -> u32 {
    let mut draw = || {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng >> 62
    };
    let mut starts = 0u32;
    for (i, walk) in batch.chunks_exact_mut(DEPTH).enumerate() {
        let mut begin = 0;
        for end in 1..=DEPTH {
            if end == DEPTH || draw() == 0 {
                starts |= 1u32 << (i * DEPTH + begin);
                if draw() == 0 && mixed {
                    walk[begin..end].reverse();
                }
                begin = end;
            }
        }
    }
    starts
}

