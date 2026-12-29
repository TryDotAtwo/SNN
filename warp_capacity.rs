use super::block_scale::{attribute, cuFuncSetAttribute, device_attribute, option_value};
use super::*;
use std::collections::{BTreeMap, BTreeSet};

#[path = "warp_capacity_graph.rs"]
mod capacity_graph;
#[path = "warp_async.rs"]
pub(crate) mod asynchronous;

const MODES: [&str; 8] = [
    "skip",
    "eager",
    "serial",
    "cached",
    "legacy",
    "modular",
    "modcache",
    "skipcache",
];
const RING_MODES: [&str; 5] = ["modcache", "modself", "modring", "modlaneself", "modlane"];
const CSV_HEADER: &str = "variant,neurons_per_warp,threads,neurons,warps,ticks,stimulus,shared_edges,registers,local_bytes,shared_bytes,resident_blocks_per_sm,resident_warps_per_sm,median_us,p95_us,G_updates_s,spike_count,samples";

fn caches_weights(mode: &str) -> bool {
    matches!(
        mode,
        "cached" | "modcache" | "skipcache" | "modself" | "modring" | "modlane" | "modlaneself"
        | "modasync" | "modasyncevent" | "modasynctrace" | "modasynceventtrace"
    )
}

fn connects_warps(mode: &str) -> bool {
    matches!(mode, "modring" | "modlane")
}

struct Kernel {
    mode: &'static str,
    size: usize,
    threads: u32,
    shared: u32,
    active_blocks: i32,
    registers: i32,
    local_bytes: i32,
    function: Handle,
}

impl Kernel {
    fn launch(&self, weights: &Buffer, output: &Buffer, neurons: usize, ticks: u32, stimulus: u32) {
        launch_sized(
            self.function,
            weights,
            output,
            (neurons / self.size) as u32,
            self.threads,
            ticks,
            stimulus,
            self.shared,
        );
    }
}

fn source(cache_edges: u32, sizes: &[usize], block_ring: bool) -> String {
    let mut definitions = format!("#define CAP_CACHE_EDGES {cache_edges}\n");
    if block_ring {
        definitions.push_str("#define CAP_BLOCK_RING 1\n");
    }
    let entries = sizes
        .iter()
        .map(|&size| format!("X({},{size})", size / LANES))
        .collect::<Vec<_>>()
        .join(" ");
    writeln!(definitions, "#define CAP_EACH_SIZE(X) {entries}").unwrap();
    for &size in sizes {
        let slots = size / LANES;
        let moves = capacity_graph::moves(slots)
            .map(|m| m.to_string())
            .join(",");
        writeln!(definitions, "#define MOVES_{slots} {moves}").unwrap();
    }
    definitions.push_str(&configured_source(concat!(
        include_str!("warp_capacity.cu"),
        "\n",
        include_str!("warp_capacity_modular.cuh"),
        "\n",
        include_str!("warp_snn_resident.cu")
    )));
    definitions
}

fn selected<'a>(
    filter: Option<&'a str>,
    modes: &[&str],
    threads: &[u32],
    min_size: usize,
) -> Vec<[&'a str; 3]> {
    let list = filter.unwrap_or("*:*:*");
    list.split(',')
        .map(|entry| {
            let fields: [&str; 3] = entry
                .split(':')
                .collect::<Vec<_>>()
                .try_into()
                .expect("expected variant:neurons:threads");
            assert!(
                fields[0] == "*" || modes.contains(&fields[0]),
                "unknown variant in {entry}"
            );
            assert!(
                fields[1] == "*"
                    || fields[1].parse::<usize>().is_ok_and(|n| n >= min_size
                        && n <= CAPACITY_MAX_SLOTS * LANES
                        && n % LANES == 0),
                "unsupported neuron count in {entry}"
            );
            assert!(
                fields[2] == "*"
                    || threads.contains(&fields[2].parse().expect("invalid thread count")),
                "unsupported block in {entry}"
            );
            fields
        })
        .collect()
}

fn kernels(
    module: &Module,
    device: i32,
    configs: &[(usize, &'static str, u32)],
    cache_edges: u32,
) -> Vec<Kernel> {
    let default_limit = device_attribute(device, 8);
    let opt_limit = device_attribute(device, 97);
    let mut result = Vec::new();
    for group in configs.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let (size, mode, _) = group[0];
        let symbol = if mode == "legacy" {
            "warp_ballot_skip".to_string()
        } else {
            format!("cap_{mode}_{size}")
        };
        let symbol = CString::new(symbol).unwrap();
        let mut function = ptr::null_mut();
        checked(
            unsafe { cuModuleGetFunction(&mut function, module.0, symbol.as_ptr()) },
            "capacity function",
        );
        let static_shared = attribute(function, 1);
        let max_threads = attribute(function, 0);
        let registers = attribute(function, 4);
        let local_bytes = attribute(function, 3);
        for &(_, _, threads) in group {
            let slots = (size / LANES) as u32;
            let cache_bytes = if caches_weights(mode) {
                threads * slots * cache_edges * size_of::<f32>() as u32
            } else {
                0
            };
            let words_per_warp = match mode {
                "modself" | "modring" => MASK_PAGES as u32 * slots,
                "modlaneself" | "modlane" => MASK_PAGES as u32 * (LANES / 2) as u32,
                "modasync" | "modasyncevent" | "modasynctrace" | "modasynceventtrace" => slots,
                _ => 0,
            };
            let mask_bytes = (threads / LANES as u32)
                * words_per_warp
                * size_of::<u32>() as u32;
            let shared = cache_bytes + mask_bytes;
            let total = shared as i32 + static_shared;
            if total > opt_limit.max(default_limit) || threads as i32 > max_threads {
                continue;
            }
            if total > default_limit {
                checked(
                    unsafe { cuFuncSetAttribute(function, 8, shared as i32) },
                    "capacity shared opt-in",
                );
            }
            let mut active_blocks = 0;
            checked(
                unsafe {
                    cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        &mut active_blocks,
                        function,
                        threads as i32,
                        shared as usize,
                    )
                },
                "capacity occupancy",
            );
            if active_blocks > 0 {
                result.push(Kernel {
                    mode,
                    size,
                    threads,
                    shared,
                    active_blocks,
                    registers,
                    local_bytes,
                    function,
                });
            }
        }
    }
    result
}

// Keep all fourteen incoming weights for global neuron i identical across packings.
// The canonical layout matches the earlier 128-neuron benchmark.
fn weights(size: usize, neurons: usize, signed_check: bool) -> Vec<f32> {
    (0..neurons * MOVES.len())
        .map(|index| {
            let row = index / size;
            let edge = row % MOVES.len();
            let neuron = (row / MOVES.len()) * size + index % size;
            let canonical = (neuron / N * MOVES.len() + edge) * N + neuron % N;
            if signed_check {
                let mut h = (canonical as u32 + 1).wrapping_mul(0x9e37_79b9);
                h ^= h >> 16;
                h = h.wrapping_mul(0x7feb_352d);
                h ^= h >> 15;
                f32::from_bits((h & 0x807f_ffff) | ((122 + ((h >> 24) & 3)) << 23))
            } else {
                weight(canonical)
            }
        })
        .collect()
}

fn cpu(
    size: usize,
    weights: &[f32],
    routes: &[[usize; MOVES.len()]],
    ticks: u32,
    stimulus: u32,
) -> Vec<u32> {
    cpu_with_trace(size, weights, routes, ticks, stimulus, None)
}

fn cpu_with_trace(
    size: usize,
    weights: &[f32],
    routes: &[[usize; MOVES.len()]],
    ticks: u32,
    stimulus: u32,
    consumed: Option<&[u32]>,
) -> Vec<u32> {
    let neurons = weights.len() / MOVES.len();
    if let Some(words) = consumed { assert_eq!(words.len(), ticks as usize * neurons / LANES); }
    let mut voltages = vec![0.0; neurons];
    let mut previous = vec![false; neurons];
    let mut next = previous.clone();
    let mut counts = vec![0u32; neurons];
    for tick in 0..ticks {
        for node in 0..neurons {
            let (warp, local) = (node / size, node % size);
            let network_node = node % routes.len();
            let base = node - network_node;
            let mut current = if stimulus_active(node, tick, stimulus) {
                PULSE
            } else {
                0.0
            };
            for (edge, &src) in routes[network_node].iter().enumerate() {
                let global_source = base + src;
                let fired = match consumed {
                    Some(words) if global_source / size != warp => {
                        let word = words[tick as usize * (neurons / LANES) + node / LANES];
                        word & (1 << (global_source % LANES)) != 0
                    }
                    _ => previous[global_source],
                };
                if fired {
                    current += weights[(warp * MOVES.len() + edge) * size + local];
                }
            }
            let v = LEAK.mul_add(voltages[node], current);
            next[node] = v >= THRESHOLD;
            counts[node] += u32::from(next[node]);
            voltages[node] = v - f32::from(next[node]);
        }
        std::mem::swap(&mut previous, &mut next);
    }
    voltages
        .into_iter()
        .zip(counts)
        .flat_map(|(v, c)| [v.to_bits(), c])
        .collect()
}

fn check(kernels: &[Kernel], sizes: &[usize], block_ring: bool) {
    for &size in sizes {
        let cases: Vec<_> = kernels.iter().filter(|k| k.size == size).collect();
        if cases.is_empty() {
            continue;
        }
        capacity_graph::validate(size / LANES);
        let check_neurons = |k: &Kernel| {
            if block_ring {
                CAPACITY_RING_CHECK_BLOCKS * k.threads as usize / LANES * size
            } else {
                // The independent kernels also accept a partial final block.
                CAPACITY_CHECK_GROUPS * size
            }
        };
        let neurons = cases.iter().map(|k| check_neurons(k)).max().unwrap();
        let host = weights(size, neurons, true);
        let input = Buffer::upload(&host);
        let out = Buffer::new(neurons * 2 * size_of::<u32>());
        let slots = size / LANES;
        let moves = capacity_graph::moves(slots);
        let warp_routes: Vec<_> = (0..size)
            .map(|node| moves.map(|code| capacity_graph::source(slots, node, code)))
            .collect();
        let ring_threads: BTreeSet<_> = cases
            .iter()
            .filter(|k| connects_warps(k.mode))
            .map(|k| k.threads)
            .collect();
        let ring_routes: BTreeMap<_, _> = ring_threads
            .into_iter()
            .map(|threads| {
                let width = threads as usize / LANES;
                capacity_graph::validate_ring(slots, width);
                (threads, capacity_graph::ring_rows(slots, width, true))
            })
            .collect();
        let mut distinguished = BTreeSet::new();
        for &(ticks, stimulus) in CHECK_CASES {
            let independent = cpu(size, &host, &warp_routes, ticks, stimulus);
            let connected: BTreeMap<_, _> = ring_routes
                .iter()
                .map(|(&threads, routes)| {
                    let n = CAPACITY_RING_CHECK_BLOCKS * routes.len();
                    let values = cpu(size, &host[..n * MOVES.len()], routes, ticks, stimulus);
                    if values != independent[..n * 2] {
                        distinguished.insert(threads);
                    }
                    (threads, values)
                })
                .collect();
            for &k in &cases {
                let n = check_neurons(k);
                let expected = if connects_warps(k.mode) {
                    &connected[&k.threads][..]
                } else {
                    &independent[..n * 2]
                };
                k.launch(&input, &out, n, ticks, stimulus);
                let actual = read_words(&out, n * 2);
                if let Some(i) = actual.iter().zip(expected).position(|(x, y)| x != y) {
                    panic!(
                        "capacity {} {size}/{} ticks={ticks} stimulus={stimulus} word={i}: GPU={} CPU={}",
                        k.mode, k.threads, actual[i], expected[i]
                    );
                }
            }
        }
        assert_eq!(
            distinguished.len(),
            ring_routes.len(),
            "signed tests did not distinguish peer routing for every block width"
        );
        eprintln!("capacity={size}: signed FP32 CPU check and graph validation passed");
    }
}

pub(crate) fn run(arch: &CString, device: i32) {
    let cache_edges = workload_option("--capacity-edges").unwrap_or(CAPACITY_SHARED_EDGES);
    assert!(cache_edges > 0 && (cache_edges as usize) < MOVES.len());
    let single_warp = std::env::args().any(|a| a == "--single-warp");
    let block_ring = std::env::args().any(|a| a == "--block-ring");
    let dynamics = std::env::args().any(|a| a == "--ring-dynamics");
    assert!(
        !(block_ring && single_warp),
        "block ring needs at least two warps per block"
    );
    let total = workload_option("--capacity-neurons");
    assert!(
        !dynamics || (block_ring && total.is_some()),
        "--ring-dynamics requires --block-ring and a fixed --capacity-neurons"
    );
    let resident_wave =
        std::env::args().any(|a| a == "--resident-wave") || (block_ring && total.is_none());
    assert!(!(single_warp && resident_wave), "choose one launch size");
    assert!(
        (!single_warp && !resident_wave) || total.is_none(),
        "automatic launch sizing fixes the neuron count per launch"
    );
    let modes: &[&str] = if block_ring { &RING_MODES } else { &MODES };
    let thread_counts = if block_ring {
        CAPACITY_RING_WARPS.map(|w| w * LANES as u32).collect()
    } else {
        CAPACITY_WAVE_THREADS.to_vec()
    };
    let min_size = if block_ring { 2 * LANES } else { LANES };
    let filter = option_value("--capacity-select");
    let selectors = selected(filter.as_deref(), modes, &thread_counts, min_size);
    let mut configs = Vec::new();
    for slots in 1..=CAPACITY_MAX_SLOTS {
        let size = slots * LANES;
        if size < min_size {
            continue;
        }
        for &mode in modes {
            if mode == "legacy" && size != N {
                continue;
            }
            for &threads in &thread_counts {
                if single_warp && threads != LANES as u32 {
                    continue;
                }
                let matches = selectors.iter().any(|&[m, s, t]| {
                    let default_size = if block_ring {
                        CAPACITY_RING_SIZES.contains(&size)
                    } else {
                        single_warp || resident_wave || CAPACITY_SIZES.contains(&size)
                    };
                    let default_threads = block_ring
                        || single_warp
                        || resident_wave
                        || CAPACITY_THREADS.contains(&threads);
                    (m == "*" || m == mode)
                        && ((s == "*" && default_size) || s.parse() == Ok(size))
                        && ((t == "*" && default_threads) || t.parse() == Ok(threads))
                });
                if matches {
                    configs.push((size, mode, threads));
                }
            }
        }
    }
    let mut sizes: Vec<_> = configs.iter().map(|&(size, _, _)| size).collect();
    sizes.dedup();
    assert!(
        !sizes.is_empty(),
        "capacity selection cannot be launched with this sizing mode"
    );
    let image = compile(source(cache_edges, &sizes, block_ring), arch);
    if let Some(path) = std::env::var_os("SNN_CAPACITY_CUBIN") {
        std::fs::write(path, &image).unwrap();
    }
    let mut module = Module(ptr::null_mut());
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "capacity module",
    );
    let all = kernels(&module, device, &configs, cache_edges);
    let profile = std::env::args().any(|a| a == "--profile");
    let check_only = std::env::args().any(|a| a == "--check-only");
    assert!(!(profile && check_only));
    assert!(
        !dynamics || (!profile && !check_only),
        "--ring-dynamics requires a measured run"
    );
    if all.is_empty() && block_ring {
        eprintln!("no block-ring selection fits device occupancy, shared memory and thread limits");
        if !profile && !check_only {
            println!("{CSV_HEADER}");
        }
        return;
    }
    assert!(!all.is_empty(), "no runnable capacity configurations");
    if dynamics {
        for &size in &sizes {
            assert!(
                all.iter().any(|k| k.size == size && k.mode == "modcache")
                    && all.iter().any(|k| k.size == size && connects_warps(k.mode)),
                "--ring-dynamics needs a runnable modcache and a peer kernel at {size} neurons/warp"
            );
        }
    }
    const MULTIPROCESSOR_COUNT: i32 = 16;
    let sm_count = device_attribute(device, MULTIPROCESSOR_COUNT) as usize;
    let neurons_for = |k: &Kernel| {
        if single_warp {
            k.size
        } else if resident_wave {
            sm_count * k.active_blocks as usize * (k.threads as usize / LANES) * k.size
        } else {
            total.map_or(CAPACITY_NEURONS, |n| n as usize)
        }
    };
    let ticks = workload_option("--profile-ticks").unwrap_or(CASES[0].0);
    let stimulus = workload_option("--profile-stimulus").unwrap_or(CASES[0].1);
    let rounds = workload_option("--capacity-samples").unwrap_or(CAPACITY_SAMPLES as u32) as usize;
    if !profile {
        check(&all, &sizes, block_ring);
    }
    if check_only {
        return;
    }
    for k in &all {
        let unit = if block_ring {
            k.size * k.threads as usize / LANES
        } else {
            k.size
        };
        assert!(
            neurons_for(k) > 0 && neurons_for(k) % unit == 0,
            "N={} requires a multiple of {unit} neurons for {}/{}/{}",
            neurons_for(k),
            k.mode,
            k.size,
            k.threads
        );
    }
    assert!(ticks > 0 && stimulus <= STIMULUS_LEVELS && rounds > 0);
    let by_size: BTreeMap<_, _> = sizes
        .into_iter()
        .filter_map(|s| {
            let largest = all.iter().filter(|k| k.size == s).map(neurons_for).max()?;
            Some((s, Buffer::upload(&weights(s, largest, false))))
        })
        .collect();
    let max_neurons = all.iter().map(neurons_for).max().unwrap();
    let out = Buffer::new(max_neurons * 2 * size_of::<u32>());
    let launch = |k: &Kernel| k.launch(&by_size[&k.size], &out, neurons_for(k), ticks, stimulus);
    let mut references: BTreeMap<(usize, u32), Vec<u32>> = BTreeMap::new();
    let mut spikes = Vec::new();
    for k in &all {
        launch(k);
        if !profile {
            let actual = read_words(&out, neurons_for(k) * 2);
            spikes.push(
                actual
                    .iter()
                    .skip(1)
                    .step_by(2)
                    .map(|&v| u64::from(v))
                    .sum::<u64>(),
            );
            let ring_width = if connects_warps(k.mode) {
                k.threads / LANES as u32
            } else {
                0
            };
            let expected = references.entry((k.size, ring_width)).or_default();
            if !expected.is_empty() {
                let overlap = actual.len().min(expected.len());
                assert!(
                    actual[..overlap] == expected[..overlap],
                    "GPU output mismatch {}/{}/{}",
                    k.mode,
                    k.size,
                    k.threads
                );
            }
            if actual.len() > expected.len() {
                *expected = actual;
            }
        }
    }
    if profile {
        let completed = Event::new();
        completed.record();
        completed.wait();
        return;
    }
    if dynamics {
        // Independent and self controls agree bitwise; both ring implementations
        // also agree at the same width. Report each distinct peer topology once.
        for (&(size, width), peer) in &references {
            if width == 0 {
                continue;
            }
            let independent = &references[&(size, 0)];
            assert_eq!(independent.len(), peer.len());
            let mut voltage_changed = 0usize;
            let mut count_changed = 0usize;
            let mut independent_spikes = 0u64;
            let mut peer_spikes = 0u64;
            for (a, b) in independent.chunks_exact(2).zip(peer.chunks_exact(2)) {
                voltage_changed += usize::from(a[0] != b[0]);
                count_changed += usize::from(a[1] != b[1]);
                independent_spikes += u64::from(a[1]);
                peer_spikes += u64::from(b[1]);
            }
            eprintln!(
                "ring_dynamics neurons_per_warp={size} warps_per_block={width} neurons={} ticks={ticks} stimulus={stimulus} voltage_changed={voltage_changed} count_changed={count_changed} independent_spikes={independent_spikes} peer_spikes={peer_spikes}",
                peer.len() / 2
            );
        }
    }
    drop(references);
    for _ in 0..CAPACITY_WARMUPS {
        for k in &all {
            launch(k);
        }
    }
    let begin = Event::new();
    let end = Event::new();
    let mut times = vec![Vec::with_capacity(rounds); all.len()];
    for r in 0..rounds {
        let first = r * all.len() / rounds + r / all.len();
        for j in 0..all.len() {
            let i = (first + j) % all.len();
            times[i].push(sample_us(&begin, &end, 1, || launch(&all[i])));
        }
    }
    println!("{CSV_HEADER}");
    for (i, k) in all.iter().enumerate() {
        let neurons = neurons_for(k);
        let (us, p95) = percentiles(&mut times[i]);
        let edges = if caches_weights(k.mode) {
            cache_edges
        } else {
            0
        };
        println!(
            "{},{},{},{neurons},{},{ticks},{stimulus},{edges},{},{},{},{},{},{us:.3},{p95:.3},{:.3},{},{rounds}",
            k.mode,
            k.size,
            k.threads,
            neurons / k.size,
            k.registers,
            k.local_bytes,
            k.shared,
            k.active_blocks,
            k.active_blocks * k.threads as i32 / LANES as i32,
            (neurons as f64) * f64::from(ticks) / us / 1000.0,
            spikes[i]
        );
    }
}
