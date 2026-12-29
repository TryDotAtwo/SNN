//! Prepare an experiment in a disposable copy of the training sources.
//! The base scripts and other experiments are not changed in the checkout.
use std::fs;
fn edit(file: &str, f: impl FnOnce(&mut String)) {
    let file = format!("training/{file}");
    let mut s = fs::read_to_string(&file).unwrap().replace("\r\n", "\n");
    f(&mut s);
    fs::write(file, s).unwrap();
}
fn sub(s: &mut String, a: &str, b: &str) {
    assert!(s.contains(a), "missing: {a}");
    *s = s.replace(a, b);
}
fn span(s: &mut String, a: &str, b: &str, src: &str) {
    let i = s.find(a).unwrap_or_else(|| panic!("missing {a}"));
    let j = i + s[i..].find(b).unwrap_or_else(|| panic!("missing {b}"));
    s.replace_range(i..j, src);
}
fn main() {
    assert!(std::path::Path::new(".cube-experiment-copy").is_file());
    // Dense parent slots are bytes and validated against path_width_ before launch.
    edit("shd/full_forward.cu", |s| {
        sub(s,
        "            for (unsigned i=0; i<carry.copies; ++i)\n                if (carry.parents[i] >= 8) return cudaErrorInvalidValue;",
        "            static_assert(sizeof(carry.parents[0])==1); // all 256 slots are allocated"
    )
    });
    edit("beam/cube_pilot_graph.rs", |s| {
        sub(s, "const SLOTS: usize = 8;", "const SLOTS: usize = 256;");
        sub(s,"    while expanded < budget && !frontier.is_empty() {\n        frontier.truncate(budget - expanded);",
            "    for _level in 0..budget {\n        if frontier.is_empty(){break;}");
    });
    edit("beam/cube_pilot.rs", |s| {
        sub(
            s,
            "const WIDTH: usize = 8;",
            r#"const WIDTH: usize = 8;
fn beam_width()->usize {
    let w=std::env::var("CUBE_WIDTH").map_or(8,|w|w.parse().unwrap());
    assert!((1..=256).contains(&w));w
}"#,
        );
        sub(
            s,
            "search_batched(task, WIDTH, BUDGET",
            "search_batched(task, beam_width(), BUDGET",
        );
        sub(
            s,
            "seen.extend(boards.iter().copied().zip(scores.iter().copied()));",
            "let _ = &seen;",
        );
    });
    edit("beam/cube_path.rs", |s| {
        sub(
            s,
            "search_inherited(task, WIDTH",
            "search_inherited(task, beam_width()",
        );
        sub(s, "0f32; MOVES + 1]; WIDTH", "0f32; MOVES + 1]; 256");
        sub(
            s,
            "seen.extend(boards.iter().copied().zip(scores.iter().copied()));",
            "let _ = (&boards,&seen);",
        );
        sub(s, "width={WIDTH}", "width={}");
        sub(
            s,
            "budget={BUDGET}\", cube_native::TICKS",
            "max_steps={BUDGET}\", cube_native::TICKS,beam_width()",
        );
    });
    edit("beam/cube_matched.rs", |s| {
        sub(
            s,
            "move |boards| net.scores_many(boards)",
            "move |boards| boards.chunks(BATCH).flat_map(|c|net.scores_many(c)).collect()",
        );
    });
    edit("beam/cube_matched.cu", |s| {
        sub(s, "int limit=8;", "int limit=32;")
    });
    edit("beam/cube_frontier.rs", |s| {
        sub(s, "[State; WIDTH]", "[State; BATCH]");
        sub(s, "in 1..WIDTH", "in 1..BATCH");
        sub(s, "score(&warm).len(), WIDTH", "score(&warm).len(), BATCH");
    });
    edit("beam/cube_route_panel.rs", |s| {
        sub(
            s,
            "{(v,t)}else",
            r#"{
          let n=std::env::var("CUBE_PER_DEPTH").map_or(50,|x|x.parse().unwrap());
          assert!(n<=300);
          (v,t.chunks_exact(300).flat_map(|q|q[..n].iter().copied()).collect())
        }else"#,
        );
    });
    edit("shd/cube_path.cuh", |s| {
        sub(s, "2*steps) : steps;", "2*steps) : 256;");
        sub(s, "boxes.resize(steps*", "boxes.resize(slots*");
        sub(s, "relay.resize(steps*", "relay.resize(slots*");
        sub(s, "activity.resize(steps*", "activity.resize(slots*");
    });
    edit("shd/cube_path_driver.cuh", |s| {
        // Retain every parent until the entire next layer is complete. No
        // coupling of winner selection to the eight-copy kernel tile.
        sub(
            s,
            "    auto& cur=path_layers_[path_layer_];",
            r#"    if(path_skip_ || !spike_seed_.get()) throw std::runtime_error("requires dense spike path");
    for(int off=0;off<n;off+=8)
        path_tile(boards+off*sizeof(CubeBoard),parents+off,scores+off*cube_outputs,std::min(n-off,8),root,off);
    path_width_=n;
    path_layer_=1-path_layer_;
}
void path_tile(const uint8_t* boards,const uint8_t* parents,float* scores,int n,bool root,int off){
    auto& cur=path_layers_[path_layer_];"#,
        );
        sub(s, "n>path25::steps ||", "n>256 ||");
        sub(s,"cur.activity.get(),cur.relay.get()};","cur.activity.get()+off*path25::n,cur.relay.get()+off*full_shd::native_forward_relay_words()};");
        sub(
            s,
            "cur.boxes.get(),cur.relay.get(),cur.activity.get());",
            "cur.boxes.get()+off*nb,cur.relay.get()+off*nr,cur.activity.get()+off*path25::n);",
        );
        sub(
            s,
            "carry.event_spikes=output.spikes.get();",
            "carry.event_spikes=output.spikes.get()+off*path25::s_words;",
        );
        sub(s,"cur.boxes.get(),output.voltage.get(),","cur.boxes.get()+off*full_shd::native_mailbox_words(),output.voltage.get()+off*path25::v_words,");
        sub(
            s,
            "output.spikes.get(),25,external_",
            "output.spikes.get()+off*path25::s_words,25,external_",
        );
        span(
            s,
            "    std::memcpy(&path_previous_",
            "}\n#endif\n\n#ifdef SHD_CUBE_TRAIN",
            "",
        );
    });
}
