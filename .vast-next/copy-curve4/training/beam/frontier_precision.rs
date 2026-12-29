use super::frontier_training::{test_frontiers, BUDGET, WIDTH};
use super::{
    evaluate, puzzle, random_walk_experiment::score_children, read_weights, write_summary, Model,
    Result, SEED,
};
use puzzle::{Distances, Split, MOVES};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const TICKS: u32 = 100;
const NATIVE_LATTICE: u32 = 0;
const FP32_LATTICE: u32 = 1;
const FP32_MASTER: u32 = 2;

extern "C" {
    fn beam_create_eval_sequence(
        seed: u32,
        ticks: u32,
        max_children: u32,
        weight_mode: u32,
    ) -> *mut c_void;
}

pub(super) fn run(args: &[String]) -> Result<()> {
    let [teacher, checkpoint, output] = args else {
        return Err("usage: beam_train frontier-eval-fp32 TEACHER_DIR CHECKPOINT OUTPUT".into());
    };
    let teacher = Path::new(teacher);
    let out = Path::new(output);
    fs::create_dir_all(out)?;
    let weights = read_weights(Path::new(checkpoint))?;
    let distances = Distances::new();
    let test: Vec<_> = puzzle::dataset(&distances)
        .into_iter()
        .filter(|row| row.split == Split::Test)
        .collect();
    let mut reports = Vec::new();
    let mut run = File::create(out.join("run.txt"))?;
    writeln!(run, "seed={SEED}\nticks={TICKS}\nwidth={WIDTH}\nbudget={BUDGET}\ncheckpoint={checkpoint}\nreset=puzzle_only\nfp32_modes=fp32_local_weighted_sum\nstate=fp16\ntransport=existing")?;
    for (name, mode) in [
        ("lattice_native", NATIVE_LATTICE),
        ("lattice_fp32_math", FP32_LATTICE),
        ("master_fp32", FP32_MASTER),
    ] {
        let handle =
            unsafe { beam_create_eval_sequence(SEED, TICKS, (WIDTH * MOVES) as u32, mode) };
        if handle.is_null() {
            return Err(super::last_error().into());
        }
        let model = Model(handle);
        model.restore(&weights)?;
        let stats = evaluate(
            |children, reset| score_children(&model, children, reset),
            &test,
            &distances,
            WIDTH,
            BUDGET,
            BufWriter::new(File::create(out.join(format!("test_{name}.csv")))?),
        )?;
        println!(
            "{name}: solved={}/{} closest_sum={} elapsed={:.3}s",
            stats.solved,
            test.len(),
            stats.closest_sum,
            stats.seconds
        );
        test_frontiers(&model, teacher, out, name)?;
        reports.push((name, stats));
    }
    let rows = reports
        .iter()
        .map(|(name, stats)| (*name, stats))
        .collect::<Vec<_>>();
    write_summary(out, &rows, test.len())?;
    Ok(())
}
