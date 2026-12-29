use super::*;

pub(crate) fn run(mut args: impl Iterator<Item = OsString>) -> Result<()> {
    let checkpoint = args.next().ok_or("expected shared-local checkpoint")?;
    let mode = Mode::SharedLocal;
    let mut model = initial_model(mode);
    let bytes = fs::read(checkpoint)?;
    let count: usize = model.0.iter().map(|layer| layer.values.len()).sum();
    if bytes.len() != count * std::mem::size_of::<f32>() {
        return Err("wrong shared-local checkpoint size".into());
    }
    let values = model.0.iter_mut().flat_map(|layer| &mut layer.values);
    for (value, bytes) in values.zip(bytes.chunks_exact(4)) {
        *value = f32::from_le_bytes(bytes.try_into()?);
    }

    let distances = Distances::new();
    let panel = puzzle::dataset(&distances);
    let split = |kind| {
        panel
            .iter()
            .copied()
            .filter(|row| row.split == kind)
            .collect::<Vec<_>>()
    };
    println!("mode,split,puzzles,solved,optimal,expanded,seconds,closest_sum");
    for (label, kind) in [("validation", Split::Validation), ("test", Split::Test)] {
        let roots = split(kind);
        let started = Instant::now();
        let stats = search(&model, mode, &roots, &distances, |_| {}, io::sink())?;
        println!(
            "shared-local,{label},{},{},{},{},{:.9},{}",
            roots.len(),
            stats.solved,
            stats.optimal,
            stats.expanded,
            started.elapsed().as_secs_f64(),
            stats.closest_sum
        );
    }
    Ok(())
}
