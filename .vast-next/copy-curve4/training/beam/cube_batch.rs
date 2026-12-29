//! GPU-resident 32-board training. The host owns the same sampler, shuffling,
//! witness targets, validation search and checkpoint format as fit_pure.
use super::*;
use std::ffi::{c_char, c_void, CStr};

const WIDTH_OUT: usize = MOVES + 1;
const _: () = assert!(BATCH == 32 && WIDTH_OUT == 37);
type Heads = [f32; WIDTH_OUT];

extern "C" {
    #[cfg(cube_path)]
    fn beam_cube_next_labels(model: *mut c_void, colors: *const u8) -> i32;
    fn beam_cube_train_bind(model: *mut c_void, input: *const f32, readout: *const f32) -> i32;
    fn beam_cube_train32(
        model: *mut c_void,
        boards: *const u8,
        targets: *const f32,
        heads: *mut f32,
        core_lr: f32,
        io_lr: f32,
    ) -> i32;
    fn beam_cube_train_export(model: *mut c_void, input: *mut f32, readout: *mut f32) -> i32;
    #[cfg(cube_path)]
    fn beam_cube_segments32(
        model: *mut c_void,
        boards: *const u8,
        targets: *const f32,
        heads: *mut f32,
        core_lr: f32,
        io_lr: f32,
        starts: u32,
    ) -> i32;
    fn shd_error() -> *const c_char;
}

fn check(rc: i32) {
    if rc != 0 {
        let msg = unsafe { shd_error() };
        assert!(!msg.is_null(), "cube batch CUDA error {rc}");
        panic!(
            "cube batch CUDA error {rc}: {}",
            unsafe { CStr::from_ptr(msg) }.to_string_lossy()
        );
    }
}

fn positive_env(key: &str) -> Option<usize> {
    std::env::var_os(key).map(|s| {
        s.to_str()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| panic!("{key} must be a positive integer"))
    })
}

fn record(loss: &mut Loss, heads: &Heads, targets: &Heads) {
    let logits: Scores = heads[..MOVES].try_into().unwrap();
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z = logits.iter().map(|x| (x - max).exp()).sum::<f32>().ln();
    assert!(
        z.is_finite() && heads[MOVES].is_finite(),
        "non-finite batch output"
    );
    let logp = logits.map(|x| x - max - z);
    let best = (0..MOVES)
        .max_by(|&i, &j| logp[i].total_cmp(&logp[j]))
        .unwrap();
    loss.hit += usize::from(targets[best] > 0.);
    // The native API already returns normalized v in the final column.
    loss.squared += f64::from((heads[MOVES] - targets[MOVES]) * LENGTH).powi(2);
    for a in 0..MOVES {
        loss.cross_entropy -= f64::from(targets[a] * logp[a]);
    }
}

// The boundary stream is identical for cuts and mixed, independently of the
// shuffle used to group walks into updates. Reverse whole segments only.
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

pub(super) fn fit(dir: &Path, inherited: bool) {
    // The CUDA trainer reads its mode at bind time, before the first batch.
    #[cfg(cube_path)]
    std::env::set_var("CUBE_PATH_TRAIN", if inherited { "1" } else { "0" });
    let by_walk = inherited || std::env::var("CUBE_PATH_ORDER").as_deref() == Ok("1");
    let segments = std::env::var("CUBE_SEGMENTS").unwrap_or_else(|_| "whole".into());
    let split = match segments.as_str() {
        "whole" => false,
        "cuts" | "mixed" if inherited && cfg!(cube_path) => true,
        _ => panic!("CUBE_SEGMENTS=cuts|mixed needs pure-path-fit"),
    };
    let turns = std::env::var("CUBE_TURN").as_deref() == Ok("1");
    assert!(!turns || inherited, "turns require trajectory training");
    let mut boundary_rng = SEED ^ 0x35a18ef4759102bb;
    if by_walk {
        let mode = if inherited {
            std::env::var("CUBE_PATH_MODE").unwrap_or_else(|_| "delta".into())
        } else {
            "independent".into()
        };
        println!(
            "path_mode={mode} segments={segments} walks_per_batch={}",
            BATCH / DEPTH
        );
    }
    let prefix = positive_env("CUBE_STEPS");
    let epochs = if prefix.is_some() {
        1
    } else {
        positive_env("CUBE_EPOCHS").unwrap_or(BASE_EPOCHS)
    };
    let (val, test) = panel(SEED);
    let held: Vec<_> = val.iter().chain(&test).copied().collect();
    let mut net = Pure::new();
    let gate_only = std::env::var_os("CUBE_EVENT_FIT");
    let joint = std::env::var("CUBE_EVENT_JOINT").as_deref() == Ok("1");
    let next_loss = std::env::var("CUBE_NEXT_WEIGHT").map_or(0., |s| s.parse::<f32>().unwrap());
    assert!(next_loss.is_finite() && next_loss >= 0. && (joint || next_loss == 0.));
    assert!(!joint || (turns && split && gate_only.is_none()), "joint training starts fresh on turn segments");
    if let Some(checkpoint) = &gate_only {
        assert!(turns && inherited, "event fitting requires turn input");
        net.load(Path::new(checkpoint), "final");
    }
    net.save(dir, "initial");
    check(unsafe {
        beam_cube_train_bind(
            net.native.handle(),
            net.input.w.as_ptr(),
            net.readout.w.as_ptr(),
        )
    });
    println!("seed={SEED} fresh={WALKS} depth={DEPTH} batch={BATCH} ticks={} native_lr={NATIVE_LR} lr={BASE_RATE} epochs={epochs} prefix_steps={prefix:?}",cube_native::TICKS);
    let mut file = fs::File::create(dir.join("epochs.csv")).unwrap();
    // The batch ABI exposes scores only. Leave unavailable measurements empty.
    writeln!(file,"epoch,n,train_s,policy_ce,value_rmse,train_top1,valid_optimal,solved,excess,expanded,search_s,mean_rate,drive_gradient_rms").unwrap();
    let mut best = None;
    let mut boards = [[0u8; 96]; BATCH];
    let mut targets = [[0.; WIDTH_OUT]; BATCH];
    let mut heads = [[0.; WIDTH_OUT]; BATCH];
    for (offset, ds) in cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held)
        .take(epochs)
        .enumerate()
    {
        let epoch = offset + 1;
        let start = Instant::now();
        assert_eq!(ds.len() % BATCH, 0, "cube batch requires complete batches");
        let steps = prefix.unwrap_or(usize::MAX).min(ds.len() / BATCH);
        // Shuffle the entire epoch before limiting to the benchmark prefix.
        let mut order = epoch_order(ds.len(), epoch, by_walk);
        let mut loss = Loss::default();
        let mut roots = [0usize; DEPTH];
        let mut changes = [0usize; 3];
        for (i, batch) in order.chunks_exact_mut(BATCH).take(steps).enumerate() {
            let starts = if split {
                segment_batch(batch, &mut boundary_rng, segments == "mixed")
            } else {
                0x01010101
            };
            for (j, &id) in batch.iter().enumerate() {
                let s = &ds[id];
                if split {
                    if starts & (1 << j) != 0 {
                        roots[id % DEPTH] += 1;
                    } else {
                        let prev = ds[batch[j - 1]].label;
                        changes[if s.label < prev {
                            0
                        } else if s.label == prev {
                            1
                        } else {
                            2
                        }] += 1;
                    }
                }
                boards[j] = if turns && starts & (1 << j) == 0 {
                    let a = cube_pilot_graph::turn::between(ds[batch[j-1]].board, s.board);
                    cube_pilot_graph::turn::code(a)
                } else { s.board };
                targets[j][..MOVES].copy_from_slice(&target(s));
                targets[j][MOVES] = s.label / LENGTH;
            }
            #[cfg(cube_path)]
            if next_loss > 0. {
                let labels: [[u8; 96]; BATCH] = std::array::from_fn(|j| ds[batch[j]].board);
                check(unsafe { beam_cube_next_labels(net.native.handle(), labels.as_ptr().cast()) });
            }
            check(unsafe {
                let (model, x, y, h) = (
                    net.native.handle(),
                    boards.as_ptr().cast(),
                    targets.as_ptr().cast(),
                    heads.as_mut_ptr().cast(),
                );
                #[cfg(cube_path)]
                if split {
                    beam_cube_segments32(model, x, y, h, NATIVE_LR, BASE_RATE, starts)
                } else {
                    beam_cube_train32(model, x, y, h, NATIVE_LR, BASE_RATE)
                }
                #[cfg(not(cube_path))]
                beam_cube_train32(model, x, y, h, NATIVE_LR, BASE_RATE)
            });
            for (h, y) in heads.iter().zip(&targets) {
                record(&mut loss, h, y);
            }
            if epoch == 1 && (i + 1) % 128 == 0 {
                println!(
                    "first epoch {}/{} elapsed={:.2}s",
                    (i + 1) * BATCH,
                    steps * BATCH,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        let secs = start.elapsed().as_secs_f64();
        if split {
            println!("segments epoch={epoch} start_walk_index={roots:?} witness_down_flat_up={changes:?}");
        }
        let n = (steps * BATCH) as f64;
        // Export once, outside training time. Pure::save and the validation
        // path both consume the refreshed host banks and current native core.
        check(unsafe {
            beam_cube_train_export(
                net.native.handle(),
                net.input.w.as_mut_ptr(),
                net.readout.w.as_mut_ptr(),
            )
        });
        // A single-board validation scorer has no access to branch state.
        // Evaluate the fixed final inherited checkpoint with pure-path-eval.
        let val_metrics = if prefix.is_none() && !inherited {
            let rep = evaluate_scorer(&val, |s| net.forward(s, false).scores());
            let (opt, solved, Reverse(excess)) = rep.quality;
            if best.map_or(true, |q| rep.quality > q) {
                net.save(dir, "best");
                best = Some(rep.quality);
                fs::write(dir.join("best_epoch.txt"), epoch.to_string()).unwrap();
            }
            format!(
                "{opt},{solved},{excess},{},{:.5}",
                rep.expanded, rep.seconds
            )
        } else {
            ",,,,".to_owned()
        };
        let row = format!(
            "{epoch},{n},{secs:.6},{:.6},{:.6},{:.6},{val_metrics},,",
            loss.cross_entropy / n,
            (loss.squared / n).sqrt(),
            loss.hit as f64 / n
        );
        println!("{row}");
        println!(
            "batch32 steps={steps} parents_per_s={:.2} ms_per_step={:.4}",
            n / secs,
            secs * 1e3 / steps as f64
        );
        writeln!(file, "{row}").unwrap();
        if gate_only.is_none() {
            net.save(dir,"final");
            if [1,2,4,6,8,10,12,16,20,24].contains(&epoch){
                let d=dir.join(format!("e{epoch}"));
                fs::create_dir_all(&d).unwrap();
                for f in ["final.f32le","final.io","weights.bin"]{fs::copy(dir.join(f),d.join(f)).unwrap();}
            }
        }
    }
}
