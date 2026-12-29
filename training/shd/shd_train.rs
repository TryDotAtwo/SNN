use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::time::Instant;

#[cfg(shd_native_inference)]
mod input_scale;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[repr(C)]
#[derive(Default)]
struct Metrics {
    loss: f64,
    accuracy: f64,
    seconds: f64,
    samples: u32,
    recurrent_updates: u32,
}

extern "C" {
    fn shd_create(
        model: *const c_char,
        hidden: i32,
        ticks: i32,
        features: i32,
        classes: i32,
        batch: i32,
        seed: u32,
    ) -> *mut c_void;
    fn shd_upload(
        handle: *mut c_void,
        frames: *const u8,
        labels: *const u8,
        samples: u32,
        split: i32,
    ) -> i32;
    fn shd_epoch(
        handle: *mut c_void,
        split: i32,
        indices: *const u32,
        count: u32,
        training: i32,
        lr: f32,
        out: *mut Metrics,
    ) -> i32;
    #[cfg(shd_native_inference)]
    fn shd_infer(
        handle: *mut c_void,
        split: i32,
        indices: *const u32,
        count: u32,
        out: *mut Metrics,
    ) -> i32;
    #[cfg(shd_native_inference)]
    fn shd_last_inference_kernel_seconds(handle: *mut c_void, out: *mut f64) -> i32;
    fn shd_weights(handle: *mut c_void, out: *mut f32, capacity: usize) -> usize;
    fn shd_restore(handle: *mut c_void, weights: *const f32, count: usize) -> i32;
    #[cfg(shd_native_inference)]
    fn shd_init_frozen_thresholds(handle: *mut c_void, checkpoint: *const f32, count: usize)
        -> i32;
    #[cfg(shd_native_inference)]
    fn shd_init_adaptive_checkpoint(handle: *mut c_void, weights: *const f32, count: usize) -> i32;
    fn shd_error() -> *const c_char;
    fn shd_destroy(handle: *mut c_void);
}

fn cuda_error(operation: &str) -> Box<dyn std::error::Error> {
    let error = unsafe { shd_error() };
    let message = if error.is_null() {
        "unknown CUDA error".into()
    } else {
        unsafe { CStr::from_ptr(error) }.to_string_lossy()
    };
    format!("{operation}: {message}").into()
}

fn cuda_check(code: i32, operation: &str) -> Result<()> {
    if code != 0 {
        return Err(cuda_error(operation));
    }
    Ok(())
}

struct Trainer(NonNull<c_void>);

impl Drop for Trainer {
    fn drop(&mut self) {
        unsafe { shd_destroy(self.0.as_ptr()) };
    }
}

impl Trainer {
    fn new(config: &Config, data: &Dataset) -> Result<Self> {
        let model = CString::new(config.native_model())?;
        let handle = unsafe {
            shd_create(
                model.as_ptr(),
                config.hidden,
                data.ticks.try_into()?,
                data.features.try_into()?,
                data.classes.try_into()?,
                config.batch,
                config.seed,
            )
        };
        NonNull::new(handle)
            .map(Self)
            .ok_or_else(|| cuda_error("create model"))
    }

    fn upload(&self, data: &Dataset, split: i32) -> Result<()> {
        let code = unsafe {
            shd_upload(
                self.0.as_ptr(),
                data.frames().as_ptr(),
                data.labels().as_ptr(),
                data.samples.try_into()?,
                split,
            )
        };
        cuda_check(code, "upload split")
    }

    fn epoch(&self, split: i32, indices: &[u32], learning_rate: Option<f32>) -> Result<Metrics> {
        let mut output = Metrics::default();
        let code = unsafe {
            shd_epoch(
                self.0.as_ptr(),
                split,
                indices.as_ptr(),
                indices.len().try_into()?,
                i32::from(learning_rate.is_some()),
                learning_rate.unwrap_or_default(),
                &mut output,
            )
        };
        cuda_check(code, "run epoch")?;
        Self::check_metrics(output, indices.len())
    }

    fn infer(&self, indices: &[u32]) -> Result<Metrics> {
        #[cfg(shd_native_inference)]
        {
            let mut output = Metrics::default();
            let code = unsafe {
                shd_infer(
                    self.0.as_ptr(),
                    1,
                    indices.as_ptr(),
                    indices.len().try_into()?,
                    &mut output,
                )
            };
            cuda_check(code, "run inference")?;
            Self::check_metrics(output, indices.len())
        }
        #[cfg(not(shd_native_inference))]
        self.epoch(1, indices, None)
    }

    fn recurrent_kernel_seconds(&self) -> Result<f64> {
        #[cfg(shd_native_inference)]
        {
            let mut seconds = 0.0_f64;
            let code = unsafe { shd_last_inference_kernel_seconds(self.0.as_ptr(), &mut seconds) };
            cuda_check(code, "read recurrent kernel time")?;
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("stream benchmark has no valid recurrent kernel time".into());
            }
            Ok(seconds)
        }
        #[cfg(not(shd_native_inference))]
        Err("recurrent kernel timing requires the native inference build".into())
    }

    fn check_metrics(output: Metrics, count: usize) -> Result<Metrics> {
        if output.samples as usize != count
            || !output.loss.is_finite()
            || !(0.0..=1.0).contains(&output.accuracy)
            || !output.seconds.is_finite()
            || output.seconds <= 0.0
        {
            return Err("epoch returned invalid metrics".into());
        }
        Ok(output)
    }

    fn weights(&self) -> Result<Vec<f32>> {
        let count = unsafe { shd_weights(self.0.as_ptr(), std::ptr::null_mut(), 0) };
        if count == 0 {
            return Err(cuda_error("count model weights"));
        }
        let mut weights = vec![0.0; count];
        let written = unsafe { shd_weights(self.0.as_ptr(), weights.as_mut_ptr(), count) };
        if written != count {
            return Err(cuda_error("download model weights"));
        }
        if weights.iter().any(|weight| !weight.is_finite()) {
            return Err("model contains non-finite weights".into());
        }
        Ok(weights)
    }

    fn restore(&self, weights: &[f32]) -> Result<()> {
        let code = unsafe { shd_restore(self.0.as_ptr(), weights.as_ptr(), weights.len()) };
        cuda_check(code, "restore selected checkpoint")
    }

    fn init_frozen_thresholds(&self, checkpoint: &Path) -> Result<()> {
        #[cfg(shd_native_inference)]
        {
            let weights = read_checkpoint(checkpoint)?;
            let code = unsafe {
                shd_init_frozen_thresholds(self.0.as_ptr(), weights.as_ptr(), weights.len())
            };
            cuda_check(code, "load frozen module thresholds")
        }
        #[cfg(not(shd_native_inference))]
        {
            let _ = checkpoint;
            Err("frozen module thresholds require the native inference build".into())
        }
    }

    fn init_adaptive_checkpoint(&self, checkpoint: &Path) -> Result<()> {
        #[cfg(shd_native_inference)]
        {
            let weights = read_checkpoint(checkpoint)?;
            let code = unsafe {
                shd_init_adaptive_checkpoint(self.0.as_ptr(), weights.as_ptr(), weights.len())
            };
            cuda_check(code, "warm-start the adaptive model")
        }
        #[cfg(not(shd_native_inference))]
        {
            let _ = checkpoint;
            Err("adaptive warm-start requires the native inference build".into())
        }
    }
}

struct Dataset {
    bytes: Vec<u8>,
    samples: usize,
    ticks: usize,
    features: usize,
    classes: usize,
}

impl Dataset {
    const HEADER: usize = 24;

    fn read(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < Self::HEADER || &bytes[..8] != b"SHDBIN01" {
            return Err(format!("invalid SHDBIN01 header in {}", path.display()).into());
        }
        let dimension =
            |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
        let (samples, ticks, features, classes) =
            (dimension(8), dimension(12), dimension(16), dimension(20));
        let expected = samples
            .checked_mul(ticks)
            .and_then(|v| v.checked_mul(features))
            .and_then(|v| v.checked_add(samples))
            .and_then(|v| v.checked_add(Self::HEADER));
        if expected != Some(bytes.len())
            || [samples, ticks, features, classes].contains(&0)
            || classes > 256
        {
            return Err(format!("invalid data size or shape in {}", path.display()).into());
        }
        let data = Self {
            bytes,
            samples,
            ticks,
            features,
            classes,
        };
        if data
            .labels()
            .iter()
            .any(|&label| usize::from(label) >= classes)
        {
            return Err(format!("class label outside header range in {}", path.display()).into());
        }
        Ok(data)
    }

    fn labels(&self) -> &[u8] {
        &self.bytes[Self::HEADER..Self::HEADER + self.samples]
    }

    fn frames(&self) -> &[u8] {
        &self.bytes[Self::HEADER + self.samples..]
    }

    fn shape(&self) -> (usize, usize, usize) {
        (self.ticks, self.features, self.classes)
    }
}

// SplitMix64 and Fisher-Yates keep splits and epoch orders stable across platforms.
fn shuffle<T>(values: &mut [T], state: &mut u64) {
    for tail in (1..values.len()).rev() {
        *state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^= value >> 31;
        values.swap(tail, (value % (tail + 1) as u64) as usize);
    }
}

fn split_train(data: &Dataset) -> Result<(Vec<u32>, Vec<u32>)> {
    // Subject-disjoint holdout, e.g. for overlapping smartphone windows.
    if let Some(path) = env::var_os("SNN_VALID_IDS") {
        let mut held = vec![false; data.samples];
        for row in fs::read_to_string(path)?.lines() {
            let i = row.parse::<usize>()?;
            if i >= held.len() || held[i] { return Err("invalid validation index".into()); }
            held[i] = true;
        }
        if held.iter().all(|x| *x) || !held.iter().any(|x| *x) {
            return Err("empty train or validation split".into());
        }
        return Ok((0..u32::try_from(data.samples)?).partition(|&i| !held[i as usize]));
    }
    let mut by_class = vec![Vec::new(); data.classes];
    for (index, &label) in data.labels().iter().enumerate() {
        by_class[usize::from(label)].push(u32::try_from(index)?);
    }
    let mut split_state = 20261203;
    let mut training = Vec::new();
    let mut validation = Vec::new();
    for rows in &mut by_class {
        if rows.len() < 2 {
            return Err("stratified split needs two samples of each class".into());
        }
        shuffle(rows, &mut split_state);
        let count = ((rows.len() + 5) / 10).max(1);
        validation.extend_from_slice(&rows[..count]);
        training.extend_from_slice(&rows[count..]);
    }
    validation.sort_unstable();
    Ok((training, validation))
}

struct Config {
    model: String,
    threshold_storage: Option<Storage>,
    leak_storage: Option<Storage>,
    frozen_thresholds: Option<PathBuf>,
    adaptive_checkpoint: Option<PathBuf>,
    workload: Workload,
    test: Option<PathBuf>,
    output: PathBuf,
    hidden: i32,
    batch: i32,
    epochs: u32,
    seed: u32,
    lr: f32,
}

enum Storage {
    Constant,
    Registers,
}

impl Storage {
    fn read(flag: &str, value: &str) -> Result<Self> {
        match value {
            "constant" => Ok(Self::Constant),
            "registers" => Ok(Self::Registers),
            _ => Err(format!("{flag} expects constant or registers").into()),
        }
    }
}

enum Workload {
    Train {
        data: PathBuf,
        pilot_samples: Option<usize>,
    },
    Benchmark {
        checkpoint: PathBuf,
        warmup: usize,
        limit: Option<usize>,
    },
}

const USAGE: &str = "shd_train --model hybrid|random|feedforward|full|full-readout|full-random --out DIR
  or --model full-threshold-shared|full-threshold-module --out DIR
  or --model full-leak-fixed|full-leak-shared|full-leak-module --out DIR
  or --model full-adaptive|full-adaptive-stream|full-adaptive-stream-lattice --train FILE --out DIR [--init-checkpoint FILE]
  --train FILE [--test FILE] [--hidden N] [--batch 64] [--epochs 12] [--seed 1] [--lr 0.001]
  --frozen-thresholds FILE (required when training a LEAK model, from full-threshold-module)
  (full-random requires --epochs 0, --pilot-samples N limits both train and validation without a test)
  or --benchmark-checkpoint FILE --test FILE [--benchmark-warmup 32] [--benchmark-samples N] [--seed 1]
  [--threshold-storage constant|registers] (module-threshold benchmark, defaults to registers)
  [--leak-storage constant|registers] (module-LEAK benchmark, defaults to constant)
  (streaming benchmarks time the whole stream and report throughput;
   other full-model benchmarks also report isolated sample latency)";

impl Config {
    fn is_streaming(&self) -> bool {
        self.model == "full-adaptive-stream" || self.is_lattice()
    }

    fn is_lattice(&self) -> bool {
        self.model == "full-adaptive-stream-lattice"
    }

    fn native_model(&self) -> &str {
        match (
            self.model.as_str(),
            &self.threshold_storage,
            &self.leak_storage,
        ) {
            ("full-threshold-module", Some(Storage::Constant), _) => {
                "full-threshold-module-constant"
            }
            ("full-threshold-module", Some(Storage::Registers), _) => {
                "full-threshold-module-registers"
            }
            ("full-leak-module", _, Some(Storage::Registers)) => "full-leak-module-registers",
            ("full-leak-module", _, _) => "full-leak-module-constant",
            (model, _, _) => model,
        }
    }

    fn read() -> Result<Option<Self>> {
        let mut args = env::args().skip(1);
        let (mut model, mut train, mut test, mut output) = (None, None, None, None);
        let (mut checkpoint, mut warmup, mut limit) = (None, 32, None);
        let mut threshold_storage = None;
        let mut leak_storage = None;
        let mut frozen_thresholds = None;
        let mut adaptive_checkpoint = None;
        let mut pilot_samples = None;
        let (mut hidden, mut batch, mut epochs, mut seed, mut lr) = (None, 64, 12, 1, 0.001_f32);
        while let Some(flag) = args.next() {
            if flag == "--help" || flag == "-h" {
                println!("{USAGE}");
                return Ok(None);
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {flag}"))?;
            match flag.as_str() {
                "--model" => model = Some(value),
                "--train" => train = Some(value.into()),
                "--test" => test = Some(value.into()),
                "--out" => output = Some(value.into()),
                "--hidden" => hidden = Some(value.parse()?),
                "--batch" => batch = value.parse()?,
                "--epochs" => epochs = value.parse()?,
                "--seed" => seed = value.parse()?,
                "--lr" => lr = value.parse()?,
                "--benchmark-checkpoint" => checkpoint = Some(value.into()),
                "--benchmark-warmup" => warmup = value.parse()?,
                "--benchmark-samples" => limit = Some(value.parse()?),
                "--threshold-storage" => threshold_storage = Some(Storage::read(&flag, &value)?),
                "--leak-storage" => leak_storage = Some(Storage::read(&flag, &value)?),
                "--frozen-thresholds" => frozen_thresholds = Some(value.into()),
                "--init-checkpoint" => adaptive_checkpoint = Some(value.into()),
                "--pilot-samples" => pilot_samples = Some(value.parse()?),
                _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
            }
        }
        let model = model.ok_or(USAGE)?;
        let adaptive_model = matches!(
            model.as_str(),
            "full-adaptive" | "full-adaptive-stream" | "full-adaptive-stream-lattice"
        );
        let leak_model =
            ["full-leak-fixed", "full-leak-shared", "full-leak-module"].contains(&model.as_str());
        let full_model = leak_model
            || adaptive_model
            || [
                "full",
                "full-readout",
                "full-random",
                "full-threshold-shared",
                "full-threshold-module",
            ]
            .contains(&model.as_str());
        let hidden = hidden.unwrap_or(if full_model { 1_059_840 } else { 640 });
        if !(full_model || ["hybrid", "random", "feedforward"].contains(&model.as_str()))
            || hidden <= 0
            || batch <= 0
            || !lr.is_finite()
            || lr <= 0.0
        {
            return Err(USAGE.into());
        }
        #[cfg(not(shd_native_inference))]
        if leak_model || adaptive_model {
            return Err("LEAK and adaptive models require the native inference build".into());
        }
        let workload = if let Some(checkpoint) = checkpoint {
            if train.is_some()
                || test.is_none()
                || !full_model
                || (cfg!(shd_native_inference) && hidden != 1_059_840)
                || warmup == 0
                || limit == Some(0)
                || pilot_samples.is_some()
                || frozen_thresholds.is_some()
                || adaptive_checkpoint.is_some()
                || (threshold_storage.is_some() && model != "full-threshold-module")
                || (leak_storage.is_some() && model != "full-leak-module")
            {
                return Err(USAGE.into());
            }
            if model == "full-threshold-module" && threshold_storage.is_none() {
                threshold_storage = Some(Storage::Registers);
            }
            #[cfg(not(shd_native_inference))]
            if threshold_storage.is_some() {
                return Err(
                    "threshold storage benchmarking requires the native inference build".into(),
                );
            }
            batch = 1;
            Workload::Benchmark {
                checkpoint,
                warmup,
                limit,
            }
        } else {
            if (epochs == 0) != (model == "full-random")
                || pilot_samples == Some(0)
                || pilot_samples.is_some() && test.is_some()
                || threshold_storage.is_some()
                || leak_storage.is_some()
                || (frozen_thresholds.is_some() != leak_model)
                || (!adaptive_model && adaptive_checkpoint.is_some())
            {
                return Err(USAGE.into());
            }
            Workload::Train {
                data: train.ok_or(USAGE)?,
                pilot_samples,
            }
        };
        Ok(Some(Self {
            model,
            threshold_storage,
            leak_storage,
            frozen_thresholds,
            adaptive_checkpoint,
            workload,
            test,
            output: output.ok_or(USAGE)?,
            hidden,
            batch,
            epochs,
            seed,
            lr,
        }))
    }
}

fn report(log: &mut BufWriter<File>, phase: &str, epoch: u32, metrics: &Metrics) -> Result<()> {
    let row = format!(
        "{phase},{epoch},{},{:.8},{:.8},{:.6},{:.3},{}",
        metrics.samples,
        metrics.loss,
        metrics.accuracy,
        metrics.seconds,
        f64::from(metrics.samples) / metrics.seconds,
        metrics.recurrent_updates
    );
    println!("{row}");
    writeln!(log, "{row}")?;
    log.flush()?;
    Ok(())
}

fn write_checkpoint(directory: &Path, weights: &[f32]) -> Result<()> {
    let pending = directory.join("weights.f32le.part");
    let mut checkpoint = BufWriter::new(File::create(&pending)?);
    for weight in weights {
        checkpoint.write_all(&weight.to_le_bytes())?;
    }
    checkpoint.flush()?;
    drop(checkpoint);
    fs::rename(pending, directory.join("weights.f32le"))?;
    Ok(())
}

fn read_checkpoint(path: &Path) -> Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(format!("invalid FP32 checkpoint length in {}", path.display()).into());
    }
    let weights: Vec<_> = bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    if weights.iter().any(|weight| !weight.is_finite()) {
        return Err(format!("non-finite weight in {}", path.display()).into());
    }
    Ok(weights)
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let position = fraction * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (position - lower as f64) * (sorted[upper] - sorted[lower])
}

fn benchmark_order(samples: usize) -> Result<Vec<u32>> {
    let mut indices: Vec<u32> = (0..u32::try_from(samples)?).collect();
    shuffle(&mut indices, &mut 0x5348445f494e4645);
    Ok(indices)
}

fn benchmark(
    config: &Config,
    checkpoint: &Path,
    warmup: usize,
    limit: Option<usize>,
) -> Result<()> {
    let test = Dataset::read(
        config
            .test
            .as_deref()
            .ok_or("benchmark requires official SHD test data")?,
    )?;
    // Each CUDA backend also validates the compiled class count and hidden size.
    if test.ticks != 100 || test.features != 140 {
        return Err("benchmark expects a 100 × 140 event grid".into());
    }
    let samples = limit.unwrap_or(test.samples);
    if samples > test.samples {
        return Err("benchmark sample count exceeds test data".into());
    }
    let trainer = Trainer::new(config, &test)?;
    let weights = read_checkpoint(checkpoint)?;
    trainer.restore(&weights)?;
    #[cfg(shd_native_inference)]
    if let Some(training_file) = env::var_os("SNN_GAIN_TRAIN") {
        if limit.is_some() || config.model != "full-adaptive" {
            return Err("input sweep requires full-adaptive and a complete test split".into());
        }
        return input_scale::run(config, &trainer, &weights, Path::new(&training_file), &test, warmup);
    }
    trainer.upload(&test, 1)?;
    measure(config, &trainer, &test, samples, warmup, &config.output)
}

fn measure(config: &Config, trainer: &Trainer, test: &Dataset, samples: usize, warmup: usize, output: &Path) -> Result<()> {
    // Dataset order is independent of initialization and is identical across models.
    let mut indices = benchmark_order(test.samples)?;
    let warmup = warmup.min(indices.len());
    trainer.infer(&indices[..warmup])?;
    indices.truncate(samples);

    // The evaluator downloads metrics synchronously before returning. Time both
    // per-request latency and the same requests with amortized host synchronization.
    let mut wall_ms = Vec::new();
    if !config.is_streaming() {
        wall_ms.reserve(samples);
        for &index in &indices {
            let start = Instant::now();
            trainer.infer(&[index])?;
            wall_ms.push(start.elapsed().as_secs_f64() * 1_000.0);
        }
    }
    let metrics = trainer.infer(&indices)?;
    let seconds = metrics.seconds;
    let examples_per_second = f64::from(metrics.samples) / seconds;
    let updates_per_example = i64::from(config.hidden) * test.ticks as i64;
    let end_to_end_updates = examples_per_second * updates_per_example as f64;
    let (kernel_columns, kernel_fields) = if config.is_streaming() {
        let kernel_seconds = trainer.recurrent_kernel_seconds()?;
        let kernel_updates = f64::from(metrics.samples) * updates_per_example as f64 / kernel_seconds;
        (
            ",recurrent_kernel_seconds,recurrent_kernel_updates_per_second",
            format!(",{kernel_seconds:.9},{kernel_updates:.0}"),
        )
    } else {
        ("", String::new())
    };

    fs::create_dir_all(output)?;
    // A separate pass keeps the counters and the extra synchronization out of
    // both the single-request latency series and the aggregate timing.
    if env::var_os("SNN_REPORT_SPIKES").is_some() && !config.is_streaming() {
        let path = output.join("activity.csv");
        env::set_var("SNN_SPIKE_CENSUS", &path);
        let census = trainer.infer(&indices);
        env::remove_var("SNN_SPIKE_CENSUS");
        let activity = census?;
        eprintln!("activity_pass_accuracy={:.8}", activity.accuracy);
        fs::write(output.join("census_accuracy.txt"), format!("{:.8}\n", activity.accuracy))?;
        if !path.is_file() {
            return Err("no spike census for this backend".into());
        }
    }
    let examples = File::options()
        .write(true)
        .create_new(true)
        .open(output.join("benchmark_examples.csv"))?;
    let mut examples = BufWriter::new(examples);
    writeln!(examples, "test_index,wall_ms")?;
    for (position, sample) in indices.iter().enumerate() {
        match wall_ms.get(position) {
            Some(ms) => writeln!(examples, "{sample},{ms:.6}")?,
            None => writeln!(examples, "{sample},")?,
        }
    }
    examples.flush()?;

    let latencies = if config.is_streaming() {
        // Whole-stream throughput is available, isolated clip latency changes
        // the recurrent dynamics and is deliberately absent.
        String::from(",,")
    } else {
        let mean = wall_ms.iter().sum::<f64>() / samples as f64;
        wall_ms.sort_unstable_by(f64::total_cmp);
        let p50 = percentile(&wall_ms, 0.50);
        let p95 = percentile(&wall_ms, 0.95);
        format!("{mean:.6},{p50:.6},{p95:.6}")
    };
    let columns = format!("model,seed,samples,warmup,batch,neurons,ticks,accuracy,loss,wall_ms_mean,wall_ms_p50,wall_ms_p95,end_to_end_seconds,examples_per_second,neuron_updates_per_example,end_to_end_neuron_updates_per_second{kernel_columns}");
    let row = format!("{},{},{samples},{warmup},1,{},{},{:.8},{:.8},{latencies},{seconds:.6},{examples_per_second:.3},{updates_per_example},{end_to_end_updates:.0}{kernel_fields}",
        config.native_model(), config.seed, config.hidden, test.ticks, metrics.accuracy, metrics.loss);
    let report = File::options()
        .write(true)
        .create_new(true)
        .open(output.join("benchmark.csv"))?;
    let mut report = BufWriter::new(report);
    writeln!(report, "{columns}\n{row}")?;
    report.flush()?;
    println!("{columns}\n{row}");
    Ok(())
}

fn run() -> Result<()> {
    let Some(config) = Config::read()? else {
        return Ok(());
    };
    let (train_path, pilot_samples) = match &config.workload {
        Workload::Train {
            data,
            pilot_samples,
        } => (data, *pilot_samples),
        Workload::Benchmark {
            checkpoint,
            warmup,
            limit,
        } => {
            return benchmark(&config, checkpoint, *warmup, *limit);
        }
    };
    let train = Dataset::read(train_path)?;
    let (mut training, mut validation) = split_train(&train)?;
    if let Some(limit) = pilot_samples {
        let mut pilot_state = 0x5348445f50494c54;
        shuffle(&mut training, &mut pilot_state);
        shuffle(&mut validation, &mut pilot_state);
        training.truncate(limit);
        validation.truncate(limit);
    }
    if config.is_streaming() {
        // The held-out sample IDs stay fixed. Avoid publisher-order runs of
        // related words supplying context that is absent from shuffled training.
        shuffle(&mut validation, &mut 0x5348445f56414c5f);
    }
    fs::create_dir_all(&config.output)?;
    let mut log = BufWriter::new(
        File::options()
            .write(true)
            .create_new(true)
            .open(config.output.join("epochs.csv"))?,
    );
    let columns = "phase,epoch,samples,loss,accuracy,seconds,samples_per_second,recurrent_updates";
    writeln!(log, "{columns}")?;
    println!("{columns}");
    let trainer = Trainer::new(&config, &train)?;
    if let Some(checkpoint) = &config.frozen_thresholds {
        trainer.init_frozen_thresholds(checkpoint)?;
    }
    if let Some(checkpoint) = &config.adaptive_checkpoint {
        trainer.init_adaptive_checkpoint(checkpoint)?;
    }
    trainer.upload(&train, 0)?;
    let mut best = None::<(u32, Metrics, Vec<f32>)>;
    let mut epoch_state = u64::from(config.seed);
    let mut training_seconds = 0.0;
    let mut cumulative_recurrent_updates = 0_u64;
    if config.epochs == 0 {
        let metrics = trainer.epoch(0, &validation, None)?;
        report(&mut log, "validation", 0, &metrics)?;
        let weights = trainer.weights()?;
        write_checkpoint(&config.output, &weights)?;
        best = Some((0, metrics, weights));
    }
    for epoch in 1..=config.epochs {
        shuffle(&mut training, &mut epoch_state);
        let metrics = trainer.epoch(0, &training, Some(config.lr))?;
        training_seconds += metrics.seconds;
        cumulative_recurrent_updates += u64::from(metrics.recurrent_updates);
        report(&mut log, "train", epoch, &metrics)?;
        let metrics = trainer.epoch(0, &validation, None)?;
        report(&mut log, "validation", epoch, &metrics)?;
        let improved = best.as_ref().map_or(true, |(_, last, _)| {
            metrics.accuracy > last.accuracy
                || (metrics.accuracy == last.accuracy && metrics.loss < last.loss)
        });
        if improved {
            let weights = trainer.weights()?;
            write_checkpoint(&config.output, &weights)?;
            best = Some((epoch, metrics, weights));
        }
    }
    let (best_epoch, best_metrics, best_weights) = best.ok_or("no validation checkpoint")?;
    trainer.restore(&best_weights)?;
    let mut summary = format!(
        "model={}\nhidden={}\nticks={}\nfeatures={}\nclasses={}\ntrain_samples={}\nvalidation_samples={}\nseed={}\nbatch={}\nlr={}\nepochs={}\nparameters={}\nbest_epoch={}\nbest_validation_accuracy={:.8}\ntraining_seconds={:.6}\ncumulative_recurrent_updates={}\n",
        config.model, config.hidden, train.ticks, train.features, train.classes, training.len(), validation.len(),
        config.seed, config.batch, config.lr, config.epochs, best_weights.len(), best_epoch, best_metrics.accuracy,
        training_seconds, cumulative_recurrent_updates);
    if config.model == "full-adaptive" || config.is_streaming() {
        summary.push_str(&format!(
            "warm_started={}\n",
            config.adaptive_checkpoint.is_some()
        ));
    }
    if config.is_streaming() {
        summary.push_str("state_carried_across_clips=true\n");
    }
    if config.is_lattice() {
        summary.push_str("recurrent_quantization=fixed_1_over_64\n");
    }
    if let Some(path) = &config.test {
        let test = Dataset::read(path)?;
        if test.shape() != train.shape() {
            return Err("train/test shapes differ".into());
        }
        trainer.upload(&test, 1)?;
        let indices = if config.is_streaming() {
            benchmark_order(test.samples)?
        } else {
            (0..u32::try_from(test.samples)?).collect()
        };
        let test_metrics = trainer.epoch(1, &indices, None)?;
        report(&mut log, "test", best_epoch, &test_metrics)?;
        summary.push_str(&format!(
            "test_samples={}\ntest_accuracy={:.8}\ntest_loss={:.8}\n",
            test_metrics.samples, test_metrics.accuracy, test_metrics.loss
        ));
    }
    fs::write(config.output.join("summary.txt"), &summary)?;
    print!("{summary}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
