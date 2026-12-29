//! Applied after scale/stage.rs in the disposable copy, before building the trainer.
use std::{fs, path::Path};
fn edit(file: &str, f: impl FnOnce(&mut String)) {
    let p = format!("training/{file}");
    let mut s = fs::read_to_string(&p).unwrap().replace("\r\n", "\n");
    f(&mut s);
    fs::write(p, s).unwrap();
}
fn sub(s: &mut String, a: &str, b: &str) {
    assert!(s.contains(a), "missing {a}");
    *s = s.replace(a, b);
}
fn main() {
    assert!(Path::new(".cube-experiment-copy").is_file());
    edit("beam/cube_pilot_graph.rs", |s| {
        s.push('\n');
        s.push_str(include_str!("deep.rs"));
        s.push_str(include_str!("validation.rs"));
    });
    edit("beam/cube_pilot.rs", |s| {
        sub(s, "WALKS: usize = 2048;", "WALKS: usize = 2340;")
    });
    for (file, joint) in [
        ("beam/cube_batch.rs", true),
        ("beam/cube_matched.rs", false),
    ] {
        edit(file, |s| {
            sub(
                s,
                "cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held)",
                "cube_pilot_graph::extended_stream(SEED, WALKS, DEPTH, &held)",
            );
            sub(s, "let epoch = offset + 1;", "let epoch = offset + 25;");
            sub(
                s,
                "[1,2,4,6,8,10,12,16,20,24].contains(&epoch)",
                "epoch%8==0",
            );
            // Each batch block was reversed by epoch_order. Split again
            // before the next independent path. Never carry across walks.
            sub(
                s,
                "if end == DEPTH || draw() == 0 {",
                "if end == DEPTH || walk[end-1]%cube_pilot_graph::HORIZON==0 || draw() == 0 {",
            );
            if joint {
                sub(
                    s,
                    "net.save(dir, \"initial\");",
                    "net.load(Path::new(\"base/joint\"),\"final\");",
                );
                sub(s, "epoch == 1 &&", "epoch == 25 &&");
            } else {
                sub(
                    s,
                    "fn fit(&mut self, dir: &Path) {",
                    r#"fn fit(&mut self, dir: &Path) {
                    self.checkpoint(Path::new("base/trans/final.bin"),false);
                    let extra:usize=std::env::var("CUBE_EPOCHS").unwrap().parse().unwrap();"#,
                );
                sub(s, ".take(BASE_EPOCHS)", ".take(extra)");
            }
        });
    }
    edit("shd/cube_path_driver.cuh", |s| {
        // The old format stores softmax probabilities. A shift of all logits
        // in a row has no effect on its probabilities or derivatives.
        sub(
            s,
            "gate_logits_.upload(w.data(),count);",
            r#"
        std::ifstream resume_gate("base/joint/weights.bin",std::ios::binary);
        if (!resume_gate.read(reinterpret_cast<char*>(w.data()),count*sizeof(float)) || resume_gate.peek()!=EOF)
            throw std::runtime_error("invalid e24 gate checkpoint");
        for (float& x:w) {
            if (!(x>0.f && x<=1.f)) throw std::runtime_error("invalid event probability");
            x=std::log(x);
        }
        gate_logits_.upload(w.data(),count);"#,
        );
    });
}
