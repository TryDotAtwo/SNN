//! CPU replay of path25::Router::select on the fixed first-move panel.
//! rustc --edition=2021 -O training/beam/cube_route_usage.rs -o .vast-next/route-usage.exe
//! .vast-next/route-usage.exe run1/final.gate run2/final.gate >usage.csv
#[allow(dead_code)]
mod cube_pilot_graph;
use cube_pilot_graph::{moves, State};
use std::collections::{HashMap, HashSet};
use std::{env, fs, path::Path};

const BLOCKS: usize = 46;
const COLORS: usize = 6;
const BANK: usize = 48 * COLORS;
const WEIGHTS: usize = 2 * BANK * BLOCKS;
const ROOTS: &str =
    include_str!("../../results/beam/cube3/path25/paired/out/integral/integral_test.csv");
const CHILDREN: &str = include_str!("../../results/beam/cube3/path25/paired/changes.csv");

struct Event {
    face: u8,
    features: Vec<usize>,
}

fn board(digits: &str) -> State {
    let bytes: State = digits.as_bytes().try_into().expect("expected 48 stickers");
    assert!(bytes.iter().all(|c| (b'0'..=b'5').contains(c)));
    bytes.map(|c| c - b'0')
}

fn panel() -> Vec<Event> {
    let mut roots = HashMap::new();
    for line in ROOTS.lines().skip(1) {
        let mut fields = line.split(',');
        let id = fields.next().unwrap();
        assert!(roots.insert(id, board(fields.next().unwrap())).is_none());
    }
    let mut events = Vec::new();
    for line in CHILDREN.lines().skip(1) {
        let mut fields = line.split(',');
        let before = roots[fields.next().unwrap()];
        let after = board(fields.nth(1).unwrap());
        // Face is used only to group pairs in the report.
        let (action, _) = moves(before)
            .find(|(_, b)| *b == after)
            .expect("bad first move");
        let mut features = Vec::new();
        for p in 0..48 {
            if before[p] != after[p] {
                features.push(COLORS * p + usize::from(before[p]));
                features.push(BANK + COLORS * p + usize::from(after[p]));
            }
        }
        events.push(Event {
            face: action / 3,
            features,
        });
    }
    assert_eq!(events.len(), 1090);
    events
}

fn top(logits: &[f32], k: usize) -> u64 {
    let mut indices: [usize; BLOCKS] = std::array::from_fn(|i| i);
    indices.select_nth_unstable_by(k, |&a, &b| {
        logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b))
    });
    indices[..k].iter().fold(0, |bits, &j| bits | (1u64 << j))
}

fn report(file: &Path, events: &[Event]) {
    let bytes = fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    assert_eq!(
        bytes.len(),
        4 * (3 + WEIGHTS + BLOCKS),
        "invalid .gate length"
    );
    let mut words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    assert_eq!(words.next(), Some(0x31525443), "invalid .gate header");
    let k = words.next().unwrap() as usize;
    assert!((1..BLOCKS).contains(&k));
    assert_eq!(words.next(), Some(WEIGHTS as u32));
    let data: Vec<_> = words.map(f32::from_bits).collect();
    assert!(data.iter().all(|w| w.is_finite()));
    let (weights, usage) = data.split_at(WEIGHTS);
    // Use the moving average stored during training, as in CUBE_ROUTE=static.
    let fixed = top(usage, k);
    let mut masks = Vec::with_capacity(events.len());
    let mut counts = [0usize; BLOCKS];
    let mut static_overlap = 0;
    for event in events {
        // Match the C++ host's FP32 summation order. Input.scale only affects training.
        let mut scores = [0f32; BLOCKS];
        for &id in &event.features {
            for j in 0..BLOCKS {
                scores[j] += weights[id * BLOCKS + j];
            }
        }
        let mask = top(&scores, k);
        masks.push(mask);
        static_overlap += (mask & fixed).count_ones();
        for (j, count) in counts.iter_mut().enumerate() {
            *count += ((mask >> j) & 1) as usize;
        }
    }
    // Unordered pairs of distinct input rows. Equal selected masks are valid.
    let mut overlap = [0u64; 2];
    let mut pairs = [0u64; 2];
    for i in 0..events.len() {
        for j in 0..i {
            let group = usize::from(events[i].face != events[j].face);
            overlap[group] += u64::from((masks[i] & masks[j]).count_ones());
            pairs[group] += 1;
        }
    }
    let n = events.len();
    let unique = masks.into_iter().collect::<HashSet<_>>().len();
    let min = *counts.iter().min().unwrap() as f64 / n as f64;
    let max = *counts.iter().max().unwrap() as f64 / n as f64;
    let mean = counts.iter().sum::<usize>() as f64 / (n * BLOCKS) as f64;
    let always = counts.iter().filter(|&&c| c == n).count();
    let never = counts.iter().filter(|&&c| c == 0).count();
    let path = file.to_string_lossy().replace('"', "\"\"");
    println!("\"{path}\",{n},{k},{unique},{min:.8},{max:.8},{mean:.8},{always},{never},{:.8},{:.8},{:.8},{:.8}",
        f64::from(static_overlap) / n as f64,
        overlap[0] as f64 / pairs[0] as f64,
        overlap[1] as f64 / pairs[1] as f64,
        (k * k) as f64 / BLOCKS as f64);
}

fn main() {
    let events = panel();
    let files = env::args_os().skip(1);
    assert!(
        files.len() > 0,
        "usage: route-usage FILE.gate [FILE.gate ...]"
    );
    println!("checkpoint,n,k,unique_masks,min_active_fraction,max_active_fraction,mean_active_fraction,always,never,mean_static_overlap,mean_same_face_overlap,mean_cross_face_overlap,random_overlap");
    for file in files {
        report(Path::new(&file), &events);
    }
}
