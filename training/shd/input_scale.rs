//! Checkpoint-only amplitude sweep. The trainer's split #1 is an evaluation
//! buffer. Replace it with the official test only after validation selection.
use super::{cuda_check, measure, split_train, Config, Dataset, Result, Trainer};
use std::{env, ffi::c_void, fs, io::Write, path::Path};

extern "C" {
    fn shd_set_input_scale(
        handle: *mut c_void,
        weights: *const f32,
        count: usize,
        scale: f32,
    ) -> i32;
}

// Deliberately interleave small and large multipliers to avoid a monotone
// relationship between gain and card temperature. Units are percent.
const PERCENT: [u16; 10] = [75, 200, 90, 125, 100, 25, 150, 50, 400, 110];

pub(super) fn run(
    config: &Config,
    trainer: &Trainer,
    weights: &[f32],
    training_file: &Path,
    test: &Dataset,
    warmup: usize,
) -> Result<()> {
    let set_gain = |pct: u16| {
        let code = unsafe {
            shd_set_input_scale(
                trainer.0.as_ptr(),
                weights.as_ptr(),
                weights.len(),
                f32::from(pct) / 100.,
            )
        };
        cuda_check(code, "set the input multiplier")
    };
    let root = &config.output;
    fs::create_dir_all(root)?;
    let train = Dataset::read(training_file)?;
    if test.shape() != train.shape() {
        return Err("different train/test dimensions".into());
    }
    let (_, valid) = split_train(&train)?;
    trainer.upload(&train, 1)?;
    drop(train);
    let mut val = fs::File::create(root.join("validation.csv"))?;
    writeln!(val, "percent,samples,accuracy,loss")?;
    let mut best = None::<(u16, f64, f64)>;
    for pct in PERCENT {
        set_gain(pct)?;
        let m = trainer.infer(&valid)?;
        writeln!(val, "{pct},{},{:.9},{:.9}", m.samples, m.accuracy, m.loss)?;
        if best.map_or(true, |(old, acc, loss)| {
            m.accuracy > acc
                || (m.accuracy == acc
                    && (m.loss < loss || (m.loss == loss && pct.abs_diff(100) < old.abs_diff(100))))
        }) {
            best = Some((pct, m.accuracy, m.loss));
        }
    }
    let selected = best.unwrap().0;
    fs::write(root.join("selected_percent.txt"), format!("{selected}\n"))?;
    println!("validation_selected_percent={selected}");
    trainer.upload(test, 1)?;
    env::set_var("SNN_REPORT_SPIKES", "1");
    for pct in PERCENT {
        set_gain(pct)?;
        println!("test_percent={pct}");
        measure(
            config,
            trainer,
            test,
            test.samples,
            warmup,
            &root.join(format!("p{pct:03}")),
        )?;
    }
    Ok(())
}
