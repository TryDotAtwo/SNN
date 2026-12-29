//! State belongs to each surviving path. CUDA keeps the previous layer alive
//! while the Rust beam chooses all predecessor slots for the next expansion.
use super::*;
use std::ffi::{c_char, c_void, CStr};

extern "C" {
    fn beam_cube_path_work(model: *mut c_void, work: *mut u64);
    fn beam_cube_path_many(
        model: *mut c_void,
        states: *const u8,
        parents: *const u8,
        scores: *mut f32,
        n: i32,
        reset: i32,
    ) -> i32;
    fn shd_error() -> *const c_char;
}

pub(super) fn heads_into(
    net: &mut Pure, boards: &[State], parents: &[u8], reset: bool,
    heads: &mut [[f32; MOVES + 1]],
) {
    assert_eq!(boards.len(), heads.len());
    assert_eq!(boards.len(), parents.len());
    let rc = unsafe {
        beam_cube_path_many(
            net.native.handle(),
            boards.as_ptr().cast(),
            parents.as_ptr(),
            heads.as_mut_ptr().cast(),
            boards.len() as i32,
            i32::from(reset),
        )
    };
    if rc != 0 {
        let msg = unsafe { shd_error() };
        assert!(!msg.is_null(), "beam_cube_path_many failed ({rc})");
        panic!("beam_cube_path_many: {}", unsafe { CStr::from_ptr(msg) }.to_string_lossy());
    }
}

fn score(net: &mut Pure, boards: &[State], parents: &[u8], reset: bool) -> Vec<Scores> {
    let mut heads = [[0f32; MOVES + 1]; WIDTH];
    let heads = &mut heads[..boards.len()];
    heads_into(net, boards, parents, reset, heads);
    heads.iter().map(|h| {
        let logits: Scores = h[..MOVES].try_into().unwrap();
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let z = logits.iter().map(|s| (s - max).exp()).sum::<f32>().ln();
        let v = 0.45 + VALUE_SCALE * h[MOVES];
        logits.map(|s| LENGTH * v - POLICY_WEIGHT * (s - max - z))
    }).collect()
}

// Calibrate only on the training stream. All boards here are standalone
// roots so that every region contributes an observed spike count.
pub(super) fn calibrate(dir: &Path, file: &Path) {
    assert!(!file.exists(), "use a fresh calibration output");
    std::env::set_var("CUBE_CALIBRATION_OUTPUT", file);
    let (val, test) = panel(SEED);
    let held = val.iter().chain(&test).copied().collect::<Vec<_>>();
    let data = cube_pilot_graph::walk_stream(SEED, WALKS, DEPTH, &held).next().unwrap();
    let mut net = Pure::new();
    net.load(dir, "final");
    net.native.cube_bind(&net.input.w, &net.readout.w);
    for s in &data[..8192] {
        heads_into(&mut net, &[s.board], &[0], true, &mut [[0.; MOVES+1]]);
    }
    assert_eq!(fs::metadata(file).unwrap().len(), (8192 * R * 12) as u64);
}

pub(super) fn run(dir: &Path, name: &str) {
    let input = cube_pilot_graph::turn::Input::from_env();
    let mut net = Pure::new();
    net.load(dir, "final");
    net.native.cube_bind(&net.input.w, &net.readout.w);
    let mode = std::env::var("CUBE_PATH_MODE").unwrap_or_else(|_| "delta".into());
    let child_ticks = std::env::var("CUBE_EVENT_TICKS").unwrap_or_else(|_| cube_native::TICKS.to_string());
    println!("path_mode={mode} root_ticks={} child_ticks={child_ticks} width={WIDTH} budget={BUDGET}", cube_native::TICKS);
    if let Some(script) = std::env::var_os("CUBE_TURN_SCRIPT") {
        let report = cube_pilot_graph::turn::scripted(Path::new(&script), input, |payload, root| {
            score(&mut net, &[payload], &[0], root)[0]
        });
        fs::write(dir.join(format!("{name}_script.csv")), report).unwrap();
        return;
    }
    let (val, hold) = frontier::route_panel::select();
    // Warm both root and inherited calls, including sibling fan-out.
    let _ = cube_pilot_graph::search_inherited(&val[0], WIDTH, BUDGET, input, |_, payload, p, reset| {
        score(&mut net, payload, p, reset)
    });
    unsafe { beam_cube_path_work(net.native.handle(),std::ptr::null_mut()); }
    let report = evaluate_search(&hold, |task, seen| {
        cube_pilot_graph::search_inherited(task, WIDTH, BUDGET, input, |boards, payload, parents, reset| {
            let scores = score(&mut net, payload, parents, reset);
            seen.extend(boards.iter().copied().zip(scores.iter().copied()));
            scores
        })
    });
    let mut work = [0u64; 3];
    unsafe { beam_cube_path_work(net.native.handle(),work.as_mut_ptr()); }
    let [roots, children, active] = work;
    std::fs::write(dir.join(format!("{name}_work.csv")),
        format!("roots,children,child_blocks,possible_child_blocks\n{roots},{children},{active},{}\n",46*children)).unwrap();
    save_evaluation(dir, name, &hold, report);
}
