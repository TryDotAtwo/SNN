use super::*;
use std::collections::BTreeMap;

#[link(name = "cuda")]
unsafe extern "system" {
    pub(super) fn cuFuncSetAttribute(kernel: Handle, attribute: i32, value: i32) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Route {
    Independent,
    SelfRead,
    Peer,
    Packed,
    Eager,
    SharedWeights,
    Compact,
    Lane,
    LanePadded,
    LanePair,
    CompactIndependent,
    CompactSelf,
    Resident,
    ResidentDual,
}

impl Route {
    const ALL: [Self; 14] = [
        Self::Independent,
        Self::SelfRead,
        Self::Peer,
        Self::Packed,
        Self::Eager,
        Self::SharedWeights,
        Self::Compact,
        Self::Lane,
        Self::LanePadded,
        Self::LanePair,
        Self::CompactIndependent,
        Self::CompactSelf,
        Self::Resident,
        Self::ResidentDual,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::SelfRead => "self",
            Self::Peer => "peer",
            Self::Packed => "packed",
            Self::Eager => "eager",
            Self::SharedWeights => "weights_shared",
            Self::Compact => "compact",
            Self::Lane => "lane",
            Self::LanePadded => "lane_padded",
            Self::LanePair => "lane_pair",
            Self::CompactIndependent => "compact_independent",
            Self::CompactSelf => "compact_self",
            Self::Resident => "resident",
            Self::ResidentDual => "resident_dual",
        }
    }

    fn coupled(self) -> bool {
        !matches!(
            self,
            Self::Independent | Self::SelfRead | Self::CompactIndependent | Self::CompactSelf
        )
    }

    fn shared_bytes(self, width: u32, weight_edges: u32) -> u32 {
        if self == Self::Independent {
            return 0;
        }
        let lane_mailbox = matches!(self, Self::Lane | Self::LanePadded | Self::LanePair);
        let words = if lane_mailbox {
            LANES / BRIDGE_LANE_STRIDE
        } else if matches!(
            self,
            Self::Packed
                | Self::SharedWeights
                | Self::Compact
                | Self::CompactIndependent
                | Self::CompactSelf
        ) {
            SLOTS / 2
        } else {
            SLOTS
        };
        let mask_element_bytes = if lane_mailbox && width == 32 {
            1
        } else {
            size_of::<u32>()
        };
        let pages = MASK_PAGES * width as usize * words * mask_element_bytes;
        let edges = match self {
            Self::SharedWeights | Self::Compact | Self::CompactIndependent | Self::CompactSelf => {
                weight_edges
            }
            Self::Resident if width == 32 => weight_edges,
            Self::ResidentDual => weight_edges,
            Self::Lane | Self::LanePadded | Self::LanePair if width == 32 => weight_edges,
            _ => 0,
        };
        (pages + edges as usize * width as usize * N * size_of::<f32>()) as u32
    }
}

struct Kernel {
    route: Route,
    width: u32,
    function: Handle,
    registers: i32,
    local: i32,
    shared: u32,
    resident_blocks: i32,
}

pub(super) fn attribute(function: Handle, id: i32) -> i32 {
    let mut value = 0;
    checked(
        unsafe { cuFuncGetAttribute(&mut value, id, function) },
        "function attribute",
    );
    value
}

pub(super) fn device_attribute(device: i32, id: i32) -> i32 {
    let mut value = 0;
    checked(
        unsafe { cuDeviceGetAttribute(&mut value, id, device) },
        "device attribute",
    );
    value
}

fn load_kernels(
    module: &Module,
    widths: &[u32],
    route_filter: &[(Route, Option<u32>)],
    edges: u32,
    device: i32,
) -> Vec<Kernel> {
    let max_default = device_attribute(device, 8);
    let max_optin = device_attribute(device, 97);
    let mut kernels = Vec::new();
    for route in Route::ALL {
        for &width in widths {
            if !route_filter.is_empty()
                && !route_filter
                    .iter()
                    .any(|&(r, w)| r == route && w.is_none_or(|n| n == width))
            {
                continue;
            }
            let name = CString::new(format!("scale_{}_{width}", route.name())).unwrap();
            let mut function = ptr::null_mut();
            checked(
                unsafe { cuModuleGetFunction(&mut function, module.0, name.as_ptr()) },
                name.to_str().unwrap(),
            );
            let threads = (width * LANES as u32) as i32;
            let shared = route.shared_bytes(width, edges);
            let total_shared = shared as i32 + attribute(function, 1);
            if threads > attribute(function, 0) || total_shared > max_default.max(max_optin) {
                eprintln!(
                    "Skipping {name:?}: {threads} threads, {total_shared} shared bytes exceed kernel or GPU limits"
                );
                continue;
            }
            if total_shared > max_default {
                checked(
                    unsafe { cuFuncSetAttribute(function, 8, shared as i32) },
                    "opt in to dynamic shared memory",
                );
            }
            let mut active = 0;
            checked(
                unsafe {
                    cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        &mut active,
                        function,
                        threads,
                        shared as usize,
                    )
                },
                "active blocks",
            );
            if active == 0 {
                eprintln!("Skipping {name:?}: zero resident blocks");
                continue;
            }
            kernels.push(Kernel {
                route,
                width,
                function,
                registers: attribute(function, 4),
                local: attribute(function, 3),
                shared,
                resident_blocks: active,
            });
        }
    }
    assert!(
        !kernels.is_empty(),
        "no launchable kernel matches requested width and variant"
    );
    kernels
}

// Build the complete block graph independently of the GPU mask representation.
fn adjacency(graph: &Graph, width: usize) -> Vec<[usize; MOVES.len()]> {
    let dimensions = width.ilog2() as usize;
    let mut rows = Vec::with_capacity(width * N);
    let mut indegree = vec![0; width * N];
    for i in 0..width * N {
        let (warp, node) = (i / N, i % N);
        let (slot, lane) = (node / LANES, node % LANES);
        let sources = std::array::from_fn(|edge| {
            let mut peer = warp;
            if width > 1 && MOVES[edge] == BRIDGE_MOVE && lane % BRIDGE_LANE_STRIDE == 0 {
                let rank =
                    (slot / PEER_SLOTS) * (LANES / BRIDGE_LANE_STRIDE) + lane / BRIDGE_LANE_STRIDE;
                peer ^= 1 << (rank * dimensions / LANES);
            }
            peer * N + graph.moves[edge].source(node).unwrap()
        });
        let mut unique = sources;
        unique.sort_unstable();
        assert!(unique.windows(2).all(|p| p[0] != p[1]) && !unique.contains(&i));
        for &j in &sources {
            indegree[j] += 1;
        }
        rows.push(sources);
    }
    assert!(indegree.iter().all(|&d| d == MOVES.len()));
    let mut seen = vec![false; width * N];
    seen[0] = true;
    let mut queue = VecDeque::from([0]);
    while let Some(i) = queue.pop_front() {
        for &j in &rows[i] {
            assert!(rows[j].contains(&i), "missing reverse edge {i}-{j}");
            if !seen[j] {
                seen[j] = true;
                queue.push_back(j);
            }
        }
    }
    assert!(seen.iter().all(|&b| b), "disconnected {width}-warp block");
    rows
}

fn cpu_block(
    rows: &[[usize; MOVES.len()]],
    weights: &[f32],
    groups: usize,
    ticks: u32,
    stimulus: u32,
) -> Vec<u32> {
    let neurons = groups * N;
    let mut voltage = vec![0.0; neurons];
    let mut fired = vec![false; neurons];
    let mut next = fired.clone();
    let mut count = vec![0u32; neurons];
    for tick in 0..ticks {
        for node in 0..neurons {
            let mut current = if stimulus_active(node, tick, stimulus) {
                PULSE
            } else {
                0.0
            };
            let block_base = (node / rows.len()) * rows.len();
            for (edge, &src) in rows[node % rows.len()].iter().enumerate() {
                if fired[block_base + src] {
                    current += weights[((node / N) * MOVES.len() + edge) * N + node % N];
                }
            }
            let v = LEAK.mul_add(voltage[node], current);
            next[node] = v >= THRESHOLD;
            count[node] += u32::from(next[node]);
            voltage[node] = v - f32::from(next[node]);
        }
        std::mem::swap(&mut fired, &mut next);
    }
    voltage
        .into_iter()
        .zip(count)
        .flat_map(|(v, c)| [v.to_bits(), c])
        .collect()
}

fn run_kernel(k: &Kernel, weights: &Buffer, out: &Buffer, groups: u32, ticks: u32, stimulus: u32) {
    launch_sized(
        k.function,
        weights,
        out,
        groups,
        k.width * LANES as u32,
        ticks,
        stimulus,
        k.shared,
    );
}

fn buffers(groups: usize) -> (Buffer, Buffer) {
    let weights = Buffer::upload(
        &(0..groups * N * MOVES.len())
            .map(weight)
            .collect::<Vec<_>>(),
    );
    (weights, Buffer::new(groups * N * 2 * size_of::<u32>()))
}

fn check(graph: &Graph, widths: &[u32], kernels: &[Kernel]) {
    let independent_graph = adjacency(graph, 1);
    for &width in widths {
        if !kernels.iter().any(|k| k.width == width) {
            continue;
        }
        let rows = adjacency(graph, width as usize);
        let groups = 2 * width;
        let neurons = groups as usize * N;
        // Test FP32 precision explicitly. Every mantissa bit can carry independent
        // information, and signed weights exercise cancellation in the input sum.
        let mut state = 0x9835_921bu32;
        let cpu_weights: Vec<_> = (0..neurons * MOVES.len())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let sign_and_mantissa = state & 0x807f_ffff;
                let exponent = (121 + ((state >> 23) & 3)) << 23;
                f32::from_bits(sign_and_mantissa | exponent)
            })
            .collect();
        let weights = Buffer::upload(&cpu_weights);
        let out = Buffer::new(neurons * 2 * size_of::<u32>());
        for &(ticks, stimulus) in CHECK_CASES {
            let independent = cpu_block(
                &independent_graph,
                &cpu_weights,
                groups as usize,
                ticks,
                stimulus,
            );
            let connected = cpu_block(&rows, &cpu_weights, groups as usize, ticks, stimulus);
            for k in kernels.iter().filter(|k| k.width == width) {
                run_kernel(k, &weights, &out, groups, ticks, stimulus);
                let actual = read_words(&out, groups as usize * N * 2);
                let expected = if k.route.coupled() {
                    &connected
                } else {
                    &independent
                };
                if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
                    panic!(
                        "{}_{width} ticks={ticks} stimulus={stimulus} word={i} GPU={} CPU={}",
                        k.route.name(),
                        actual[i],
                        expected[i]
                    );
                }
            }
        }
        eprintln!(
            "{width} warps: {} connected neurons, regular degree {}; CPU check passed",
            rows.len(),
            MOVES.len()
        );
    }
}

fn benchmark_case(
    jobs: &[(&Kernel, u32)],
    weights: &Buffer,
    out: &Buffer,
    ticks: u32,
    stimulus: u32,
    samples: usize,
) {
    let mut outputs: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut spike_counts = Vec::new();
    for &(k, groups) in jobs {
        run_kernel(k, weights, out, groups, ticks, stimulus);
        let words = read_words(out, groups as usize * N * 2);
        spike_counts.push(
            words
                .iter()
                .skip(1)
                .step_by(2)
                .map(|&c| u64::from(c))
                .sum::<u64>(),
        );
        let key = if k.route.coupled() { k.width } else { 0 };
        if let Some(reference) = outputs.get(&key) {
            assert!(
                words[..words.len().min(reference.len())]
                    == reference[..words.len().min(reference.len())],
                "timed GPU output mismatch in {}_{}",
                k.route.name(),
                k.width
            );
        }
        if outputs
            .get(&key)
            .is_none_or(|reference| words.len() > reference.len())
        {
            outputs.insert(key, words);
        }
    }
    drop(outputs);
    let n = jobs.len();
    let varied_group_counts = jobs.iter().any(|job| job.1 != jobs[0].1);
    let (begin, end) = (Event::new(), Event::new());

    for _ in 0..WARMUPS {
        for &(k, groups) in jobs {
            run_kernel(k, weights, out, groups, ticks, stimulus);
        }
    }
    let mut times = vec![Vec::with_capacity(samples); n];
    // Spread each entry across positions as temperature and boost clocks change.
    for round in 0..samples {
        let first = if varied_group_counts {
            round % n
        } else {
            round * n / samples + round / n
        };
        for pos in 0..n {
            let i = (first + pos) % n;
            let (k, groups) = jobs[i];
            let launches = launches_per_sample(groups, ticks);
            times[i].push(sample_us(&begin, &end, launches, || {
                run_kernel(k, weights, out, groups, ticks, stimulus)
            }));
        }
    }
    for ((&(k, groups), measurements), spikes) in jobs.iter().zip(&mut times).zip(spike_counts) {
        let neurons = groups as usize * N;
        let (us, p95) = percentiles(measurements);
        println!(
            "{},{},{},{groups},{neurons},{ticks},{stimulus},{},{},{},{},{us:.3},{p95:.3},{:.3},{spikes},{samples}",
            k.route.name(),
            k.width,
            k.width as usize * N,
            k.registers,
            k.local,
            k.shared,
            k.resident_blocks,
            neurons as f64 * f64::from(ticks) / (1000.0 * us)
        );
    }
}

pub(super) fn option_value(name: &str) -> Option<String> {
    let mut args = std::env::args();
    while let Some(arg) = args.next() {
        if arg == name {
            return Some(
                args.next()
                    .unwrap_or_else(|| panic!("missing value for {name}")),
            );
        }
        if let Some((key, value)) = arg.split_once('=') {
            if key == name {
                return Some(value.to_string());
            }
        }
    }
    None
}

pub(crate) fn run(graph: &Graph, arch: &CString, device: i32) {
    let edges = workload_option("--scale-shared-edges").unwrap_or(BLOCK_SHARED_EDGES);
    assert!(edges > 0 && (edges as usize) <= MOVES.iter().position(|&m| m == BRIDGE_MOVE).unwrap());
    let source = format!(
        "#define SCALE_SHARED_EDGES {edges}\n{}",
        configured_source(concat!(
            include_str!("block_scale.cu"),
            "\n",
            include_str!("block_compact.cuh"),
            "\n#define BUILD_SCALE_RESIDENT 1\n",
            include_str!("warp_snn_resident.cu")
        ))
    );
    let image = compile(source, arch);
    if let Some(path) = std::env::var_os("SNN_SCALE_CUBIN") {
        std::fs::write(path, &image).unwrap();
    }
    let mut module = Module(ptr::null_mut());
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "load block scale cubin",
    );
    let mut widths = BLOCK_WARPS.to_vec();
    if let Some(list) = option_value("--scale-warps") {
        widths = list
            .split(',')
            .map(|s| s.parse::<u32>().expect("invalid --scale-warps"))
            .collect();
        widths.sort_unstable();
        widths.dedup();
        assert!(
            widths.iter().all(|n| BLOCK_WARPS.contains(n)),
            "unsupported block width"
        );
    }
    if let Some(threads) = workload_option("--profile-threads") {
        assert!(
            threads % LANES as u32 == 0 && widths.contains(&(threads / LANES as u32)),
            "invalid thread count"
        );
        widths = vec![threads / LANES as u32];
    }
    let mut routes = Vec::new();
    if let Some(list) = option_value("--scale-variant") {
        for entry in list.split(',') {
            // A width suffix allows cross-size finalists to be timed in one process.
            let (name, width) = match entry.split_once(':') {
                Some((name, n)) => {
                    let width = n.parse::<u32>().expect("invalid variant width");
                    assert!(widths.contains(&width), "variant width {width} excluded");
                    (name, Some(width))
                }
                None => (entry, None),
            };
            let route = Route::ALL
                .into_iter()
                .find(|r| r.name() == name)
                .unwrap_or_else(|| panic!("unknown variant {name}"));
            routes.push((route, width));
        }
    }
    let kernels = load_kernels(&module, &widths, &routes, edges, device);
    widths.retain(|width| kernels.iter().any(|k| k.width == *width));
    let profile = std::env::args().any(|s| s == "--profile");
    let check_only = std::env::args().any(|s| s == "--check-only");
    assert!(!(profile && check_only));
    if !profile {
        check(graph, &widths, &kernels);
    }
    if check_only {
        return;
    }
    let count = workload_option("--profile-groups");
    let group_counts = if let Some(list) = option_value("--scale-group-counts") {
        assert!(
            count.is_none(),
            "choose --profile-groups or --scale-group-counts"
        );
        assert!(
            routes.len() == 1 && kernels.len() == 1 && (widths.len() == 1 || routes[0].1.is_some()),
            "--scale-group-counts requires a single explicit variant and block width"
        );
        let mut counts: Vec<u32> = list
            .split(',')
            .map(|s| s.parse().expect("invalid --scale-group-counts value"))
            .collect();
        counts.sort_unstable();
        counts.dedup();
        counts
    } else {
        vec![count.unwrap_or(GROUPS as u32)]
    };
    let mut jobs = Vec::new();
    for &groups in &group_counts {
        assert!(groups > 0 && groups <= u32::MAX / (N as u32));
        for k in &kernels {
            assert_eq!(
                groups % k.width,
                0,
                "requested size requires complete blocks"
            );
            jobs.push((k, groups));
        }
    }
    let (weights, out) = buffers(*group_counts.iter().max().unwrap() as usize);
    let ticks = workload_option("--profile-ticks");
    let stimulus = workload_option("--profile-stimulus");
    let cases = if ticks.is_some() || stimulus.is_some() || profile {
        vec![(ticks.unwrap_or(CASES[0].0), stimulus.unwrap_or(CASES[0].1))]
    } else {
        CASES.to_vec()
    };
    let samples = workload_option("--scale-samples").unwrap_or(SAMPLES as u32) as usize;
    assert!(samples > 0);
    if !profile {
        println!(
            "variant,warps,neurons_per_block,total_warps,neurons,ticks,stimulus,registers,local_bytes,shared_bytes,resident_blocks_per_sm,median_us,p95_us,G_updates_s,spike_count,samples"
        );
    }
    for (ticks, stimulus) in cases {
        assert!(ticks > 0 && stimulus <= STIMULUS_LEVELS);
        if profile {
            for &(k, groups) in &jobs {
                run_kernel(k, &weights, &out, groups, ticks, stimulus);
                end_of_launch();
            }
        } else {
            benchmark_case(&jobs, &weights, &out, ticks, stimulus, samples);
        }
    }
}

fn end_of_launch() {
    let done = Event::new();
    done.record();
    done.wait();
}


