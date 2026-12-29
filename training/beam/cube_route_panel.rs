//! Evaluation-only panels for pure-path-eval and pure-frontier. Returns
//! (warm-up tasks, measured tasks) before any GPU timers are started.
use super::{cube_pilot_graph, panel, split, Task, SEED};

pub(crate) fn select() -> (Vec<Task>, Vec<Task>) {
    let mode = std::env::var("CUBE_ROUTE_PANEL").unwrap_or_else(|_| "original".into());
    match mode.as_str() {
        "original" => {
            let (val, _, original, _) = split();
            (val, original)
        }
        "validation" => {
            // walk_stream excludes both 20-task panels and their immediate
            // neighbors from every training walk. Independent models may
            // have used val for epoch metrics, so it is not a fresh test.
            // Warm up on the other excluded panel, outside the timed search.
            let (val, test) = panel(SEED);
            (test, val)
        }
        "fresh" | "confirm" | "curve" | "large" => {
            // split() reconstructs exactly the ten original walk blocks.
            // Only now add the 200 old starts. Passing them to walk_stream
            // would reject different walks and change the training stream.
            let (val, _, original, mut excluded) = split();
            excluded.extend(original.iter().map(|task| task.state));
            // Reuse the same generator, depth certification and separation
            // within the panel. As in the original split, training exclusion
            // applies to roots; their neighbors can occur in training.
            let (_, _, fresh) = cube_pilot_graph::panels(SEED, 100, &excluded);
            assert!(fresh.iter().all(|task| !excluded.contains(&task.state)));
            if mode == "fresh" {
                (val, fresh)
            } else {
                // A follow-up hypothesis emerged from the first 400 cases.
                // Keep its confirmation roots out of both earlier panels.
                excluded.extend(fresh.iter().map(|task| task.state));
                let (_, _, confirm) = cube_pilot_graph::panels(SEED, 100, &excluded);
                assert!(confirm.iter().all(|task| !excluded.contains(&task.state)));
                if mode == "confirm" {
                    (val, confirm)
                } else {
                    excluded.extend(confirm.iter().map(|task| task.state));
                    let (_, _, curve) = cube_pilot_graph::panels(SEED, 100, &excluded);
                    assert!(curve.iter().all(|task| !excluded.contains(&task.state)));
                    if mode == "curve" {
                        (val, curve)
                    } else {
                        excluded.extend(curve.iter().map(|task| task.state));
                        let (_, _, large) = cube_pilot_graph::panels(SEED, 500, &excluded);
                        assert!(large.iter().all(|task| !excluded.contains(&task.state)));
                        (val, large)
                    }
                }
            }
        }
        _ => panic!("CUBE_ROUTE_PANEL expects original, validation, fresh, confirm, curve or large"),
    }
}
