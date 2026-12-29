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
// Applied after stage.rs to the same disposable copy. Ablate the drift
// of the starting random walk length, at 4096 new targets per epoch.
fn main() {
    assert!(std::path::Path::new(".cube-experiment-copy").is_file());
    edit("beam/cube_pilot_graph.rs", |s| {
        span(
            s,
            "                let mut run=0;",
            "            for (i,&b) in path",
            r#"                for s in rng.walk(length+3){
                    if excluded.contains(&s)||path.contains(&s)||(path.len()>=3 && scored.contains(&s)) {continue 'draw;}
                    path.push(s);
                }
                break 'draw;
            }
"#,
        );
        sub(
            s,
            "let mut hist=[0;21];",
            "let mut hist=[0;21];let mut depths=vec![];",
        );
        sub(
            s,
            "            for &b in &path[path.len()-length..] {",
            "            for (k,&b) in path[3..].iter().enumerate(){ depths.push(k+4);",
        );
        sub(
            s,
            "data.into_iter().map(|board|{",
            "data.into_iter().zip(depths).map(|(board,depth)|{",
        );
        sub(s, "hist[witnesses[&board]]+=1;", "hist[depth]+=1;");
        sub(
            s,
            "board,label:witnesses[&board] as f32",
            "board,label:depth as f32",
        );
    });
    edit("beam/cube_pilot.rs", |s| {
        sub(s, "WALKS: usize = 2048", "WALKS: usize = 512");
        sub(s, "BASE_EPOCHS: usize = 24", "BASE_EPOCHS: usize = 48");
    });
    for file in ["beam/cube_batch.rs", "beam/cube_matched.rs"] {
        edit(file, |s| {
            sub(s, "[1,2,4,6,8,10,12,16,20,24]", "[1,4,8,12,16,24,32,40,48]")
        });
    }
    edit("beam/cube_pilot_graph.rs", |s| {
        sub(s,"    while expanded < budget && !frontier.is_empty() {\n        frontier.truncate(budget - expanded);",
            "    for _level in 0..budget {\n        if frontier.is_empty(){break;}");
    });
    edit("beam/cube_route_panel.rs", |s| {
        sub(
            s,
            "{(v,t)}else",
            "{(v,t.chunks_exact(300).flat_map(|q|q[50..100].iter().copied()).collect())}else",
        );
    });
}
