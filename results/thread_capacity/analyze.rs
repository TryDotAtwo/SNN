//! From the project root: cap-analyze shortlist [directory], then cap-analyze summary [directory].
//! The shortlist combines selectors by --capacity-edges. Use --resident-wave for both stages.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const HEADER: &str = "variant,neurons_per_warp,threads,neurons,warps,ticks,stimulus,shared_edges,registers,local_bytes,shared_bytes,resident_blocks_per_sm,resident_warps_per_sm,median_us,p95_us,G_updates_s,spike_count,samples";
const REG_GROUP: usize = 4;
const ANCHOR: &str = "skip:64:256";
type Manifest = BTreeMap<usize, BTreeSet<String>>;

struct Row {
    raw: String,
    selector: String,
    group: usize,
    size: usize,
    neurons: usize,
    resident_warps_per_sm: usize,
    shared_weights_per_neuron: usize,
    us_per_step: f64,
    registers_only: bool,
    local: usize,
    rate: f64,
}

#[derive(Default)]
struct Conditions {
    sm_count: Option<usize>,
    stimulus: Option<usize>,
    ticks: Option<usize>,
}

fn input(dir: &Path, stage: &str, group: usize, conditions: &mut Conditions) -> Vec<Row> {
    let path = dir.join(format!("{stage}_{group}.csv"));
    let csv = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut lines = csv.lines();
    assert_eq!(
        lines.next(),
        Some(HEADER),
        "unexpected header in {}",
        path.display()
    );
    let mut seen = BTreeSet::new();
    let mut rows = Vec::new();
    for (i, line) in lines.enumerate() {
        let loc = format!("{}:{}", path.display(), i + 2);
        let f: Vec<_> = line.split(',').collect();
        assert_eq!(f.len(), 18, "incomplete record at {loc}");
        let n = |index: usize| {
            f[index]
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("bad integer at {loc}, field {index}"))
        };
        let (size, threads, neurons, warps, ticks, stimulus, edges) =
            (n(1), n(2), n(3), n(4), n(5), n(6), n(7));
        let (local, shared, blocks_sm, warps_sm) = (n(9), n(10), n(11), n(12));
        assert!(
            size > 0 && size <= 512 && size % 32 == 0,
            "unknown warp packing at {loc}"
        );
        assert!(
            warps_sm > 0 && warps > 0 && warps % warps_sm == 0,
            "not a resident wave at {loc}"
        );
        assert_eq!(
            blocks_sm * threads,
            warps_sm * 32,
            "occupancy mismatch at {loc}"
        );
        let sms = warps / warps_sm;
        assert_eq!(
            neurons,
            sms * warps_sm * size,
            "neuron capacity mismatch at {loc}"
        );
        assert_eq!(
            *conditions.sm_count.get_or_insert(sms),
            sms,
            "SM count changed at {loc}"
        );
        assert_eq!(
            *conditions.stimulus.get_or_insert(stimulus),
            stimulus,
            "stimulus changed at {loc}"
        );
        assert_eq!(
            *conditions.ticks.get_or_insert(ticks),
            ticks,
            "duration changed at {loc}"
        );
        assert!(ticks > 0 && n(17) > 0, "invalid timing conditions at {loc}");
        assert!(
            (edges == 0 && shared == 0) || (edges == group && shared > 0),
            "shared-edge group mismatch at {loc}"
        );
        let median_us: f64 = f[13].parse().expect("invalid median duration");
        assert!(
            median_us.is_finite() && median_us > 0.0,
            "invalid median at {loc}"
        );
        let rate: f64 = f[15].parse().expect("invalid throughput");
        assert!(
            rate.is_finite() && rate > 0.0,
            "invalid throughput at {loc}"
        );
        let selector = format!("{}:{size}:{threads}", f[0]);
        assert!(seen.insert(selector.clone()), "duplicate selector at {loc}");
        assert!(
            edges > 0 || group == REG_GROUP || selector == ANCHOR,
            "unexpected repeated register-only run at {loc}"
        );
        rows.push(Row {
            raw: line.to_owned(),
            selector,
            group,
            size,
            neurons,
            resident_warps_per_sm: warps_sm,
            shared_weights_per_neuron: edges,
            us_per_step: median_us / ticks as f64,
            registers_only: shared == 0,
            local,
            rate,
        });
    }
    assert!(!rows.is_empty(), "empty input {}", path.display());
    rows
}

fn sizes() -> impl Iterator<Item = usize> {
    (1..=16).map(|slots| slots * 32)
}

// Only the fastest row at each distinct capacity can dominate rows at lower capacities.
fn pareto<'a>(rows: &[&'a Row]) -> Vec<&'a Row> {
    let mut sorted = rows.to_vec();
    sorted.sort_by(|a, b| b.neurons.cmp(&a.neurons).then(b.rate.total_cmp(&a.rate)));
    let mut best_above = 0.0;
    let mut points = Vec::new();
    for at_capacity in sorted.chunk_by(|a, b| a.neurons == b.neurons) {
        let rate = at_capacity[0].rate;
        if rate > best_above {
            points.extend(at_capacity.iter().copied().take_while(|r| r.rate == rate));
            best_above = rate;
        }
    }
    points
}

// Highest capacity first, then highest throughput. Input order breaks equal-rate ties.
fn ranked<'a>(rows: &[&'a Row], size: usize, registers_only: bool) -> Vec<&'a Row> {
    let mut selected: Vec<_> = rows
        .iter()
        .copied()
        .filter(|r| r.size == size && (!registers_only || r.registers_only))
        .collect();
    selected.sort_by(|a, b| b.neurons.cmp(&a.neurons).then(b.rate.total_cmp(&a.rate)));
    selected
}

fn fastest<'a>(rows: &[&'a Row]) -> Option<&'a Row> {
    rows.iter()
        .copied()
        .reduce(|a, b| if b.rate > a.rate { b } else { a })
}

fn save(dir: &Path, name: &str, content: String) {
    fs::write(dir.join(name), content).unwrap_or_else(|e| panic!("{name}: {e}"));
}

fn shortlist(dir: &Path) {
    let mut conditions = Conditions::default();
    let mut data = Vec::new();
    for group in 1..=13 {
        let group_rows = input(dir, "sweep", group, &mut conditions);
        for size in sizes() {
            assert!(
                group_rows.iter().any(|r| r.size == size),
                "sweep_{group} missing {size}-neuron kernels"
            );
        }
        data.extend(group_rows);
    }
    let rows: Vec<_> = data
        .iter()
        .filter(|r| r.local == 0 && (!r.registers_only || r.group == REG_GROUP))
        .collect();
    let mut manifest = Manifest::new();
    let mut add = |r: &Row| {
        manifest
            .entry(r.group)
            .or_default()
            .insert(r.selector.clone());
    };
    for size in sizes() {
        let all = ranked(&rows, size, false);
        let first = all
            .first()
            .unwrap_or_else(|| panic!("no on-chip configuration for size {size}"));
        for &row in all
            .iter()
            .take_while(|r| r.neurons == first.neurons)
            .take(2)
        {
            add(row);
        }
        add(fastest(&all).unwrap());
        let regs = ranked(&rows, size, true);
        if let Some(&first) = regs.first() {
            add(first);
            add(fastest(&regs).unwrap());
        }
    }
    for row in pareto(&rows) {
        add(row);
    }
    let anchor = rows
        .iter()
        .find(|r| r.selector == ANCHOR)
        .expect("missing register-only timing anchor");
    add(anchor);
    for selectors in manifest.values_mut() {
        selectors.insert(ANCHOR.into());
    }
    let mut output = String::new();
    for (group, selectors) in manifest {
        let list = selectors.into_iter().collect::<Vec<_>>().join(",");
        output.push_str(&format!("{group} {list}\n"));
    }
    save(dir, "shortlist.txt", output);
}

fn summary(dir: &Path) {
    let manifest = fs::read_to_string(dir.join("shortlist.txt")).expect("read shortlist.txt");
    let mut conditions = Conditions::default();
    let mut data = Vec::new();
    let mut groups = BTreeSet::new();
    for line in manifest.lines() {
        let (group, selectors) = line
            .split_once(' ')
            .expect("expected group and comma-separated selectors");
        let group: usize = group.parse().expect("expected an edge group");
        assert!(
            (1..=13).contains(&group) && groups.insert(group),
            "invalid or duplicate group {group}"
        );
        let group_rows = input(dir, "long", group, &mut conditions);
        let expected: BTreeSet<_> = selectors.split(',').collect();
        let actual: BTreeSet<_> = group_rows.iter().map(|r| r.selector.as_str()).collect();
        assert_eq!(
            expected, actual,
            "long_{group} coverage differs from shortlist"
        );
        assert!(
            group_rows.iter().all(|r| r.local == 0),
            "spill in long_{group}"
        );
        // The same anchor is run in every edge group. Only its canonical run enters the ranking.
        data.extend(
            group_rows
                .into_iter()
                .filter(|r| !r.registers_only || group == REG_GROUP),
        );
    }
    assert!(groups.contains(&REG_GROUP), "missing register-only group");
    let rows: Vec<_> = data.iter().collect();
    let mut table = String::from(
        "neurons_per_warp,max_resident_neurons,G_updates_s,variant_selector,edge_group,reg_max_resident_neurons,reg_max_capacity_G_updates_s,reg_max_capacity_selector,reg_fastest_G_updates_s,reg_fastest_resident_neurons,reg_fastest_selector,fastest_G_updates_s,fastest_resident_neurons,fastest_selector,fastest_edge_group,neurons_per_thread,resident_warps_per_sm,shared_weights_per_neuron,us_per_step\n",
    );
    for size in sizes() {
        let all = ranked(&rows, size, false);
        let best = all
            .first()
            .unwrap_or_else(|| panic!("long stage missing size {size}"));
        let fast = fastest(&all).unwrap();
        let regs = ranked(&rows, size, true);
        let reg_fields = if let Some(top) = regs.first() {
            let f = fastest(&regs).unwrap();
            format!(
                "{},{:.3},{},{:.3},{},{}",
                top.neurons, top.rate, top.selector, f.rate, f.neurons, f.selector
            )
        } else {
            ",,,,,".into()
        };
        table.push_str(&format!(
            "{size},{},{:.3},{},{},{reg_fields},{:.3},{},{},{},{},{},{},{:.6}\n",
            best.neurons,
            best.rate,
            best.selector,
            best.group,
            fast.rate,
            fast.neurons,
            fast.selector,
            fast.group,
            size / 32,
            best.resident_warps_per_sm,
            best.shared_weights_per_neuron,
            best.us_per_step
        ));
    }
    let mut frontier = format!("edge_group,{HEADER}\n");
    for r in pareto(&rows) {
        frontier.push_str(&format!("{},{}\n", r.group, r.raw));
    }
    save(dir, "summary.csv", table);
    save(dir, "pareto.csv", frontier);
    eprintln!(
        "{} SMs, {} ticks, stimulus {}",
        conditions.sm_count.unwrap(),
        conditions.ticks.unwrap(),
        conditions.stimulus.unwrap()
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .expect("usage: cap-analyze shortlist|summary [directory]");
    let dir = PathBuf::from(
        args.next()
            .unwrap_or_else(|| "results/thread_capacity".into()),
    );
    assert!(args.next().is_none(), "unexpected argument");
    match mode.as_str() {
        "shortlist" => shortlist(&dir),
        "summary" => summary(&dir),
        _ => panic!("usage: cap-analyze shortlist|summary [directory]"),
    }
}
