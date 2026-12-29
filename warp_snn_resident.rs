use super::*;
use shared_config::*;

#[path = "block_scale.rs"]
pub(super) mod block_scale;
#[path = "warp_capacity.rs"]
pub(super) mod warp_capacity;

#[link(name = "cuda")]
unsafe extern "system" {
    fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
        result: *mut i32,
        function: Handle,
        block_size: i32,
        shared_bytes: usize,
    ) -> i32;
}

fn weight(index: usize) -> f32 {
    let hash = (index as u32).wrapping_add(1).wrapping_mul(NODE_HASH);
    ((hash ^ (hash >> MIX_SHIFT)) % WEIGHT_LEVELS + WEIGHT_BIAS) as f32 / WEIGHT_DIVISOR
}

fn launch(
    kernel: Handle,
    weights: &Buffer,
    output: &Buffer,
    groups: u32,
    threads: u32,
    ticks: u32,
    stimulus: u32,
) {
    launch_sized(kernel, weights, output, groups, threads, ticks, stimulus, 0);
}

fn launch_sized(
    kernel: Handle,
    weights: &Buffer,
    output: &Buffer,
    groups: u32,
    threads: u32,
    ticks: u32,
    stimulus: u32,
    shared: u32,
) {
    let mut buffers = [weights.0, output.0];
    let mut settings = [groups, ticks, stimulus];
    let mut args: [Handle; 5] = std::array::from_fn(|i| {
        if i < buffers.len() {
            (&mut buffers[i] as *mut u64).cast()
        } else {
            (&mut settings[i - buffers.len()] as *mut u32).cast()
        }
    });
    checked(
        unsafe {
            cuLaunchKernel(
                kernel,
                (groups * LANES as u32).div_ceil(threads),
                1,
                1,
                threads,
                1,
                1,
                shared,
                ptr::null_mut(),
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "cuLaunchKernel resident warp",
    );
}

fn read_words(output: &Buffer, length: usize) -> Vec<u32> {
    let mut bytes = vec![0; length * 4];
    output.download(&mut bytes);
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn reference(graph: &Graph, groups: usize, ticks: u32, stimulus: u32) -> Vec<u32> {
    let mut output = Vec::with_capacity(groups * N * 2);
    for group in 0..groups {
        let weights: Vec<_> = (group * MOVES.len() * N..(group + 1) * MOVES.len() * N)
            .map(weight)
            .collect();
        let (mut voltage, mut spike, mut count) = ([0.0; N], [0.0; N], [0; N]);
        for tick in 0..ticks {
            spike = lif_step(graph, &weights, &mut voltage, &spike, |node| {
                stimulus_active(group * N + node, tick, stimulus)
            });
            for (c, fired) in count.iter_mut().zip(spike) {
                *c += fired as u32;
            }
        }
        for (v, c) in voltage.into_iter().zip(count) {
            output.extend([v.to_bits(), c]);
        }
    }
    output
}

fn time_us(
    kernel: Handle,
    weights: &Buffer,
    output: &Buffer,
    groups: u32,
    threads: u32,
    ticks: u32,
    stimulus: u32,
) -> (f64, f64) {
    time_sized(kernel, weights, output, groups, threads, ticks, stimulus, 0)
}

fn time_sized(
    kernel: Handle,
    weights: &Buffer,
    output: &Buffer,
    groups: u32,
    threads: u32,
    ticks: u32,
    stimulus: u32,
    shared: u32,
) -> (f64, f64) {
    let (begin, end) = (Event::new(), Event::new());
    for _ in 0..WARMUPS {
        launch_sized(
            kernel, weights, output, groups, threads, ticks, stimulus, shared,
        );
    }
    let mut samples = [0.0; SAMPLES];
    let launches = launches_per_sample(groups, ticks);
    for value in &mut samples {
        *value = sample_us(&begin, &end, launches, || {
            launch_sized(
                kernel, weights, output, groups, threads, ticks, stimulus, shared,
            )
        });
    }
    percentiles(&mut samples)
}

fn launches_per_sample(groups: u32, ticks: u32) -> u32 {
    if ticks >= LONG_TICKS {
        1
    } else if groups < SMALL_GROUPS {
        SMALL_BATCH
    } else {
        NORMAL_BATCH
    }
}

fn sample_us(begin: &Event, end: &Event, launches: u32, mut launch: impl FnMut()) -> f64 {
    begin.record();
    for _ in 0..launches {
        launch();
    }
    end.record();
    end.wait();
    let mut ms = 0f32;
    checked(
        unsafe { cuEventElapsedTime(&mut ms, begin.0, end.0) },
        "cuEventElapsedTime",
    );
    f64::from(ms) * 1000.0 / f64::from(launches)
}

fn percentiles(samples: &mut [f64]) -> (f64, f64) {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    (
        (samples[(n - 1) / 2] + samples[n / 2]) / 2.0,
        samples[(95 * n).div_ceil(100) - 1],
    )
}

pub(super) fn benchmark(graph: &Graph, arch: &CString, long: bool) {
    let image = compile(kernel_source(), arch);
    if let Some(path) = std::env::var_os("SNN_RESIDENT_CUBIN") {
        std::fs::write(path, &image).unwrap();
    }
    let mut module = Module(ptr::null_mut());
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "cuModuleLoadData",
    );
    let variants = [c"warp_shuffle", c"warp_ballot", c"warp_ballot_skip"];
    let mut kernels = Vec::new();
    let test_groups = 5;
    let test_weights = Buffer::upload(
        &(0..test_groups * MOVES.len() * N)
            .map(weight)
            .collect::<Vec<_>>(),
    );
    let test_output = Buffer::new(test_groups * N * 8);
    for name in variants {
        let mut kernel = ptr::null_mut();
        checked(
            unsafe { cuModuleGetFunction(&mut kernel, module.0, name.as_ptr()) },
            "cuModuleGetFunction",
        );
        let (mut registers, mut local) = (0, 0);
        checked(
            unsafe { cuFuncGetAttribute(&mut registers, 4, kernel) },
            "register count",
        );
        checked(
            unsafe { cuFuncGetAttribute(&mut local, 3, kernel) },
            "local memory",
        );
        assert_eq!(local, 0, "register spill in {}", name.to_string_lossy());
        for (ticks, stimulus) in [(1, 12), (128, 12), (128, 128), (128, 512)] {
            launch(
                kernel,
                &test_weights,
                &test_output,
                test_groups as u32,
                128,
                ticks,
                stimulus,
            );
            assert_eq!(
                read_words(&test_output, test_groups * N * 2),
                reference(graph, test_groups, ticks, stimulus),
                "CPU mismatch in {}",
                name.to_string_lossy()
            );
        }
        kernels.push((name.to_string_lossy(), kernel, registers));
    }
    let mut device = 0;
    let mut sm_count = 0;
    checked(unsafe { cuDeviceGet(&mut device, 0) }, "cuDeviceGet");
    checked(
        unsafe { cuDeviceGetAttribute(&mut sm_count, 16, device) },
        "SM count",
    );
    let mut trace = ptr::null_mut();
    checked(
        unsafe { cuModuleGetFunction(&mut trace, module.0, c"warp_trace".as_ptr()) },
        "cuModuleGetFunction warp_trace",
    );
    let trace_groups = 8192;
    let trace_weights = Buffer::upload(
        &(0..trace_groups * N * MOVES.len())
            .map(weight)
            .collect::<Vec<_>>(),
    );
    let trace_output = Buffer::new(trace_groups * (2 * N + 1) * 4);
    launch(
        trace,
        &trace_weights,
        &trace_output,
        trace_groups as u32,
        32,
        128,
        12,
    );
    let trace_results = read_words(&trace_output, trace_groups * (2 * N + 1));
    let mut counts = std::collections::BTreeMap::new();
    for &id in &trace_results[trace_groups * 2 * N..] {
        *counts.entry(id).or_insert(0) += 1;
    }
    assert_eq!(counts.len(), sm_count as usize);
    eprintln!(
        "Diagnostic: {} SMs executed work, {}–{} warps per SM across the launch.",
        counts.len(),
        counts.values().min().unwrap(),
        counts.values().max().unwrap()
    );
    println!(
        "kernel,groups,neurons,ticks,stimulus,threads,registers_per_thread,resident_warps_per_sm,resident_warps_on_gpu,median_us,p95_us,G_updates_s,spike_count"
    );
    let cases: &[(u32, u32, u32)] = if long {
        &[(4096, 30_000, 12)]
    } else {
        &[
            (128, 128, 12),
            (512, 128, 12),
            (1024, 128, 12),
            (2048, 128, 12),
            (4096, 128, 12),
            (8192, 128, 12),
            (16384, 128, 12),
            (4096, 128, 128),
            (4096, 128, 512),
            (4096, 1024, 12),
        ]
    };
    for &(groups, ticks, stimulus) in cases {
        let neurons = groups as usize * N;
        let weights = Buffer::upload(&(0..MOVES.len() * neurons).map(weight).collect::<Vec<_>>());
        let output = Buffer::new(neurons * 8);
        let mut expected = None;
        for (name, kernel, registers) in &kernels {
            if long && name != "warp_ballot_skip" {
                continue;
            }
            for threads in [32, 64, 128, 256, 512] {
                if long && ![32, 64, 128].contains(&threads) {
                    continue;
                }
                let mut blocks = 0;
                checked(
                    unsafe {
                        cuOccupancyMaxActiveBlocksPerMultiprocessor(
                            &mut blocks,
                            *kernel,
                            threads as i32,
                            0,
                        )
                    },
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                );
                if blocks == 0 {
                    continue;
                }
                let (median, p95) =
                    time_us(*kernel, &weights, &output, groups, threads, ticks, stimulus);
                let result = read_words(&output, neurons * 2);
                let spike_count = result
                    .iter()
                    .skip(1)
                    .step_by(2)
                    .map(|&n| u64::from(n))
                    .sum::<u64>();
                assert!(spike_count > 0);
                assert_eq!(
                    &result,
                    expected.get_or_insert_with(|| result.clone()),
                    "GPU kernel variants differ"
                );
                let warps = blocks * threads as i32 / 32;
                println!(
                    "{name},{groups},{neurons},{ticks},{stimulus},{threads},{registers},{warps},{},{median:.3},{p95:.3},{:.3},{spike_count}",
                    warps * sm_count,
                    (neurons as f64) * f64::from(ticks) / (median * 1000.0)
                );
            }
        }
    }
}

fn connected_reference(graph: &Graph, groups: usize, ticks: u32, stimulus: u32) -> Vec<u32> {
    let neurons = groups * N;
    let weights: Vec<_> = (0..neurons * MOVES.len()).map(weight).collect();
    let mut voltage = vec![0f32; neurons];
    let mut spikes = vec![false; neurons];
    let mut next = spikes.clone();
    let mut counts = vec![0u32; neurons];
    for tick in 0..ticks {
        for i in 0..neurons {
            let (group, node) = (i / N, i % N);
            let mut current = if stimulus_active(i, tick, stimulus) {
                PULSE
            } else {
                0.0
            };
            for (e, m) in graph.moves.iter().enumerate() {
                let peer = if MOVES[e] == BRIDGE_MOVE && node % BRIDGE_LANE_STRIDE == 0 {
                    group ^ (1 << (node / (LANES * PEER_SLOTS)))
                } else {
                    group
                };
                if spikes[peer * N + m.source(node).unwrap()] {
                    current += weights[(group * MOVES.len() + e) * N + node];
                }
            }
            let u = LEAK.mul_add(voltage[i], current);
            next[i] = u >= THRESHOLD;
            counts[i] += u32::from(next[i]);
            voltage[i] = u - f32::from(next[i]);
        }
        std::mem::swap(&mut spikes, &mut next);
    }
    voltage
        .into_iter()
        .zip(counts)
        .flat_map(|(v, c)| [v.to_bits(), c])
        .collect()
}

struct TimedKernel {
    name: &'static std::ffi::CStr,
    handle: Handle,
    registers: i32,
    local_bytes: i32,
    shared_bytes: u32,
}

fn compare_timings(
    kernels: &[TimedKernel],
    weights: &Buffer,
    output: &Buffer,
    groups: u32,
    threads: u32,
    ticks: u32,
    stimulus: u32,
) {
    let n = kernels.len();
    assert!(n > 0, "no launchable kernels");
    let rounds = SAMPLES.div_ceil(n) * n;
    let (begin, end) = (Event::new(), Event::new());
    let mut times = vec![Vec::with_capacity(rounds); n];
    let launch = |k: &TimedKernel| {
        launch_sized(
            k.handle,
            weights,
            output,
            groups,
            threads,
            ticks,
            stimulus,
            k.shared_bytes,
        );
    };
    for _ in 0..WARMUPS {
        for kernel in kernels {
            launch(kernel);
        }
    }
    // Each kernel occupies every measurement position equally often.
    let launches = launches_per_sample(groups, ticks);
    for round in 0..rounds {
        for pos in 0..n {
            let i = (round + pos) % n;
            times[i].push(sample_us(&begin, &end, launches, || launch(&kernels[i])));
        }
    }
    let neurons = groups as usize * N;
    for (k, samples) in kernels.iter().zip(&mut times) {
        let (us, p95) = percentiles(samples);
        println!(
            "{},{threads},{ticks},{stimulus},{neurons},{},{},{us:.3},{p95:.3},{:.3}",
            k.name.to_string_lossy(),
            k.registers,
            k.local_bytes,
            neurons as f64 * f64::from(ticks) / us / 1000.0
        );
    }
}

// Accept the same workload switches for a timed run and a single profiler launch.
fn workload_option(name: &str) -> Option<u32> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let raw = if arg == name {
            args.next()
                .unwrap_or_else(|| panic!("missing value for {name}"))
        } else if let Some((key, value)) = arg.split_once('=') {
            if key != name {
                continue;
            }
            value.to_owned()
        } else {
            continue;
        };
        return Some(
            raw.parse()
                .unwrap_or_else(|_| panic!("invalid {name}: {raw}")),
        );
    }
    None
}

pub(super) fn shared(graph: &Graph, arch: &CString) {
    let cap = workload_option("--max-registers").map(|n| {
        assert!(n > 0);
        CString::new(format!("--maxrregcount={n}")).unwrap()
    });
    let image = compile_with_options(kernel_source(), arch, cap.as_slice());
    if let Some(path) = std::env::var_os("SNN_RESIDENT_CUBIN") {
        std::fs::write(path, &image).unwrap();
    }
    let mut module = Module(ptr::null_mut());
    checked(
        unsafe { cuModuleLoadData(&mut module.0, image.as_ptr().cast()) },
        "load",
    );
    let profile = std::env::args().any(|x| x == "--profile");
    let check_only = std::env::args().any(|x| x == "--check-only");
    assert!(
        !(profile && check_only),
        "--profile and --check-only select different workloads"
    );
    let groups_option = workload_option("--profile-groups");
    let threads_option = workload_option("--profile-threads");
    let ticks_option = workload_option("--profile-ticks");
    let stimulus_option = workload_option("--profile-stimulus");
    let mut threads_to_run = THREADS.to_vec();
    if let Some(threads) = threads_option {
        threads_to_run = vec![threads];
    } else if profile {
        threads_to_run.truncate(1);
    }
    let timed_cases = if ticks_option.is_some() || stimulus_option.is_some() || profile {
        vec![(
            ticks_option.unwrap_or(CASES[0].0),
            stimulus_option.unwrap_or(CASES[0].1),
        )]
    } else {
        CASES.to_vec()
    };
    let names = [
        c"warp_ballot_skip",
        c"shared_scalar",
        c"shared_coalesced",
        c"shared_local_skip",
        c"shared_local_masked",
        c"shared_self",
        c"shared_scalar_masked",
        c"shared_tile_masked",
        c"shared_tile_self",
    ];
    println!("kernel,threads,ticks,stimulus,neurons,regs,local_bytes,median_us,p95_us,G_updates_s");
    for checking in [true, false] {
        if (checking && profile) || (!checking && check_only) {
            continue;
        }
        let groups = if checking {
            CHECK_GROUPS
        } else {
            groups_option.map_or(GROUPS, |n| n as usize)
        };
        assert!(
            groups > 0 && groups <= u32::MAX as usize / N,
            "group count exceeds 32-bit neuron indexing"
        );
        assert_eq!(groups % TILE_WARPS, 0);
        let weights = Buffer::upload(
            &(0..groups * N * MOVES.len())
                .map(weight)
                .collect::<Vec<_>>(),
        );
        let output = Buffer::new(groups * N * 8);
        let cases = if checking { CHECK_CASES } else { &timed_cases };
        for &(ticks, stimulus) in cases {
            assert!(
                ticks > 0 && stimulus <= STIMULUS_LEVELS,
                "invalid ticks or stimulus"
            );
            let expected = if checking {
                Some((
                    reference(graph, groups, ticks, stimulus),
                    connected_reference(graph, groups, ticks, stimulus),
                ))
            } else {
                None
            };
            for &threads in &threads_to_run {
                assert!(threads > 0);
                assert_eq!(threads as usize % (LANES * TILE_WARPS), 0);
                let mut independent_words = None;
                let mut connected_words = None;
                let mut timed_kernels = Vec::new();
                for (mode, name) in names.iter().enumerate() {
                    let mut kernel = ptr::null_mut();
                    checked(
                        unsafe { cuModuleGetFunction(&mut kernel, module.0, name.as_ptr()) },
                        "function",
                    );
                    let mut max_threads = 0;
                    checked(
                        unsafe { cuFuncGetAttribute(&mut max_threads, 0, kernel) },
                        "kernel thread limit",
                    );
                    if threads > max_threads as u32 {
                        assert!(
                            threads_option.is_none(),
                            "requested {threads} threads exceeds {max_threads}"
                        );
                        eprintln!(
                            "Skipping {} at {threads} threads (limit {max_threads})",
                            name.to_string_lossy()
                        );
                        continue;
                    }
                    let shared = if mode == 0 {
                        0
                    } else {
                        (threads / LANES as u32) * (MASK_PAGES * SLOTS * size_of::<u32>()) as u32
                    };
                    let (mut regs, mut local) = (0, 0);
                    checked(
                        unsafe { cuFuncGetAttribute(&mut regs, 4, kernel) },
                        "registers",
                    );
                    checked(
                        unsafe { cuFuncGetAttribute(&mut local, 3, kernel) },
                        "local",
                    );
                    if let Some((a, b)) = &expected {
                        launch_sized(
                            kernel,
                            &weights,
                            &output,
                            groups as u32,
                            threads,
                            ticks,
                            stimulus,
                            shared,
                        );
                        let expected = if mode == 0
                            || matches!(*name, n if n == c"shared_self" || n == c"shared_tile_self")
                        {
                            a
                        } else {
                            b
                        };
                        let words = read_words(&output, groups * N * 2);
                        if let Some(i) = words.iter().zip(expected).position(|(x, y)| x != y) {
                            panic!(
                                "{} threads={threads} ticks={ticks} stimulus={stimulus} word={i}: GPU={} CPU={}",
                                name.to_string_lossy(),
                                words[i],
                                expected[i]
                            );
                        }
                    } else if profile {
                        launch_sized(
                            kernel,
                            &weights,
                            &output,
                            groups as u32,
                            threads,
                            ticks,
                            stimulus,
                            shared,
                        );
                        read_words(&output, groups * N * 2);
                    } else {
                        launch_sized(
                            kernel,
                            &weights,
                            &output,
                            groups as u32,
                            threads,
                            ticks,
                            stimulus,
                            shared,
                        );
                        let words = read_words(&output, groups * N * 2);
                        let reference = if mode == 0
                            || matches!(*name, n if n == c"shared_self" || n == c"shared_tile_self")
                        {
                            &mut independent_words
                        } else {
                            &mut connected_words
                        };
                        if let Some(first) = reference {
                            assert!(
                                words == *first,
                                "{} diverged after {ticks} ticks",
                                name.to_string_lossy()
                            );
                        } else {
                            *reference = Some(words);
                        }
                        timed_kernels.push(TimedKernel {
                            name,
                            handle: kernel,
                            registers: regs,
                            local_bytes: local,
                            shared_bytes: shared,
                        });
                    }
                }
                if !checking && !profile {
                    compare_timings(
                        &timed_kernels,
                        &weights,
                        &output,
                        groups as u32,
                        threads,
                        ticks,
                        stimulus,
                    );
                }
            }
        }
    }
}


