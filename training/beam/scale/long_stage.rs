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
    edit("beam/cube_pilot_graph.rs", |s| {
        s.push_str(include_str!("long_panel.rs"))
    });
    edit("beam/cube_route_panel.rs", |s| {
        *s = r#"use super::{panel,Task,SEED,cube_pilot_graph};
pub(crate) fn select()->(Vec<Task>,Vec<Task>){
    (panel(SEED).0,cube_pilot_graph::hard_starts())
}"#
        .into()
    });
    edit("beam/cube_pilot.rs", |s| {
        // A witness gives only an upper bound. Never compare its length
        // to a solution as if it were a certified distance.
        sub(
            s,
            "id,state,depth,length,expanded,ms,actions",
            "id,state,scramble_length,length,expanded,ms,actions",
        );
        span(
            s,
            "            assert!(path.len() >= task.depth);",
            "        }\n        let state: String",
            "            quality.1 += 1;\n",
        );
    });
    for f in ["beam/cube_pure.rs", "beam/cube_frontier.rs"] {
        edit(f, |s| {
            sub(s, "{opt},{solved},{excess}", ",{solved},");
        });
    }
}
