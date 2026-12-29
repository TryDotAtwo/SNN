//! Apply after scale/{stage,wide,long_stage}. Only the dense, packed SNN
//! event path is used. Its source IDs address a layer, not the eight CTA copies.
use std::{fs, path::Path};

fn edit(name: &str, pairs: &[(&str, &str)]) {
    let path = format!("training/{name}");
    let mut s = fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
    for &(needle, replace) in pairs {
        assert!(s.contains(needle), "{name}: missing {needle}");
        s = s.replace(needle, replace);
    }
    fs::write(path, s).unwrap();
}
fn main() {
    assert!(Path::new(".cube-experiment-copy").is_file());
    let slots = std::env::var("CUBE_WIDTH").unwrap().parse::<u16>().unwrap();
    assert!(slots > 256);
    edit(
        "beam/cube_pilot_graph.rs",
        &[
            (
                "const SLOTS: usize = 256;",
                &format!("const SLOTS: usize = {slots};"),
            ),
            (
                "&[State], &[State], &[u8], bool",
                "&[State], &[State], &[u16], bool",
            ),
            ("&[u8; SLOTS]", "&[u16; SLOTS]"),
            ("[0u8; SLOTS]", "[0u16; SLOTS]"),
            (
                "parents[next.len()] = parent as u8;",
                "parents[next.len()] = u16::try_from(parent).unwrap();",
            ),
        ],
    );
    edit(
        "beam/cube_pilot.rs",
        &[
            (
                "(1..=256).contains(&w)",
                &format!("(1..={slots}).contains(&w)"),
            ),
            (
                "seconds += elapsed;\n        expanded += n;",
                r#"seconds += elapsed;
        expanded += n;
        if i==0 || (i+1)%10==0 {
            eprintln!("done={} solved={} elapsed_s={seconds:.3} parents={expanded}",
                i+1, quality.1+usize::from(path.is_some()));
        }"#,
            ),
        ],
    );
    edit(
        "beam/cube_path.rs",
        &[
            ("parents: *const u8", "parents: *const u16"),
            ("parents: &[u8]", "parents: &[u16]"),
            (
                "0f32; MOVES + 1]; 256",
                &format!("0f32; MOVES + 1]; {slots}"),
            ),
        ],
    );
    edit(
        "shd/shd_full_cuda.cu",
        &[("const uint8_t* parents,", "const uint16_t* parents,")],
    );
    edit(
        "shd/full_forward.cuh",
        &[("unsigned char parents[8]{}", "uint16_t parents[8]{}")],
    );
    edit(
        "shd/full_forward.cu",
        &[(
            "static_assert(sizeof(carry.parents[0])==1); // all 256 slots are allocated",
            "static_assert(sizeof(carry.parents[0])==2); // path_tile checks the previous width",
        )],
    );
    edit(
        "shd/cube_path.cuh",
        &[
            ("2*steps) : 256;", &format!("2*steps) : {slots};")),
            (", parent[steps];", "; uint16_t parent[steps];"),
            ("uint8_t parent[steps];", "uint16_t parent[steps];"),
        ],
    );
    edit("shd/cube_path_driver.cuh",&[
        ("const uint8_t* parents,", "const uint16_t* parents,"),
        ("n>256 ||",&format!("n>{slots} ||")),
        ("16*(path25::neuron_bytes+extras+(path_integrated_?0:4*path25::n))",
         &format!("2ull*({slots}ull*(path25::neuron_bytes+extras-(path_integrated_?4*path25::n:0))+path25::steps*4*path25::n)")),
        ("carry.parents[b]=events.parent[b]=src;", r#"carry.parents[b]=events.parent[b]=src;
        static bool logged_high_parent=false;
        if(!logged_high_parent && carry.parents[b]>255) {
            std::fprintf(stderr,"used parent %u of %d\n",unsigned(carry.parents[b]),path_width_);
            logged_high_parent=true;
        }"#)
    ]);
}
