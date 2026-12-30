# SPDX-License-Identifier: Apache-2.0
"""One-record native kernel panel. Only aggregate results leave the device."""
import ctypes as C
import cupy as cp

if __package__:
    from .device import Bundle, check, mapping, stream
else:
    from device import Bundle, check, mapping, stream


def compare(device, x):
    if x.ndim != 3 or not x.shape[0] or not x.shape[1] or x.shape[2] != 32 or x.dtype != cp.float32:
        raise ValueError("expected nonempty float32 [N,T,32]")
    one = cp.ascontiguousarray(x[:1])
    t, w = int(one.shape[1]), device.w
    cells = w * device.areas
    rows, parity, deltas = {}, {}, {}
    result = dict(gpu=device.name, physical_sms=device.sms, cooperative=device.coop,
                  warps=w, cells=cells, ticks=t, records=1, seed=device.seed,
                  rows=rows, bitwise_parity=parity, delta_ms=deltas,
                  clock="CUDA events, one warmup then one observation, allocation and box reset excluded",
                  scope="population only, encoded input already resident, no head or host transfer",
                  async_contract="poll=1 asynchronous relay, excluded from clock parity",
                  placement="resident is CTA capacity per SM, observed SM count from separate launch",
                  page_contract="one launch per tick, diagnostic final arrays written every tick")

    def measure(label, z, mode, outputs=True):
        j = z.j
        if outputs:
            v = z.bind("voltage", cp.full(cells, cp.nan, cp.float32))
            s = z.bind("spikes", cp.full(cells, 2, cp.uint32))
        if mode == 1:
            z.bind("state", cp.empty((1, w, z.p["state_words"], 32), cp.uint32))
        # Diagnostic location writes are absent from the timed original kernels.
        loc = z["location"]
        z.bind("location", None)

        def launch():
            if mode == 1:
                check(device.lib.pages(C.byref(j), None, None, stream()))
            else:
                check(device.lib.population_call(C.byref(j), mode, 1, stream()))

        z["boxes"].fill(0)
        z.bind("location", loc)
        launch()
        z.bind("location", None)
        observed = int(cp.unique(loc).size) if loc is not None else None
        if outputs:
            v.fill(cp.nan)
            s.fill(2)
        z["boxes"].fill(0)
        begin, end = cp.cuda.Event(), cp.cuda.Event()
        begin.record()
        launch()
        end.record()
        end.synchronize()
        ms = float(cp.cuda.get_elapsed_time(begin, end))
        if outputs and bool(cp.any((s > 1) | ~cp.isfinite(v)).item()):
            raise RuntimeError(f"{label}: unwritten or invalid full-population voltage/spike output")
        rows[label] = dict(status="ok" if ms > 0 else "below_timer_resolution",
                           plan=z.p, ms=ms, updates_s=cells*t*1000/ms if ms > 0 else None,
                           observed_sms=observed, live_buffer_bytes=z.live(),
                           final_arrays=outputs, input_bytes=0 if not j.input else one.nbytes,
                           message_bytes=0 if not j.message else z["message"].nbytes)
        return (v, s) if outputs else None

    def original(label, mode):
        p = device.schedule(w, 0, mode=mode)
        if p is None:
            rows[label] = dict(status="cooperative_placement_unavailable",
                               candidates=[q for q in device.cap[mode]
                                           if mode != 3 or q["b"] == q["relay_b"]])
            return None
        if mode == 3 and (p["b"] != 12 or p["ctas"]*11 != w):
            rows[label] = dict(status="incompatible_archived_relay_layout", plan=p)
            return None
        # native_build fixes 11 compute warps, hence one word per relay mailbox.
        z = Bundle(weights=device.weights, plan=device.relay if mode == 3 else device.clock,
                   boxes=cp.empty(device.rois*(1 if mode == 3 else 2), cp.uint32),
                   w=w, n=1, t=t, b=p["b"])
        z.p = p
        return measure(label, z, mode)

    def same(label, a, b):
        if a is None or b is None:
            parity[label] = "unavailable"
            return
        for key, u, v in zip(("voltage", "spikes"), a, b):
            count = int(cp.count_nonzero(u.view(cp.uint32) != v.view(cp.uint32)).item())
            if count:
                raise RuntimeError(f"{label}: {count}/{cells} {key} words differ at tick {t}")
        parity[label] = "equal"

    def run(label, drive=False, publish=False, outputs=True, paged=False):
        z = device.job(one, 0, 1, 1, force_pages=paged)
        if not drive:
            z.bind("input", None)
        if not publish:
            z.bind("message", None)
        return measure(label, z, z.p["mode"], outputs)

    original("relay_async", 3)
    ref = original("sync", 2)
    mode = device.schedule(w, 0)["mode"]
    result["connected_mode"] = "resident" if mode == 0 else "paged"
    if mode == 1:
        rows["resident"] = dict(status="cooperative_placement_unavailable")
    base = run("connected")
    same("sync_connected", ref, base)
    del ref, base

    # Keep the local graph, arithmetic, weights, CTA layout and outputs fixed.
    # Only width changes the delivery implementation. A paged substitute checks
    # semantics when the full cooperative launch cannot be scheduled.
    z = device.job(one, 0, 1, 1)
    z.bind("input", None)
    z.bind("message", None)
    local_plan, stats = mapping(device.original, w, 1, z.j.b)
    z.bind("plan", local_plan)
    z.p.update(stats, experts=w, expert_warps=1)
    via = measure("local_mailboxes", z, mode)
    if mode == 0:
        z.j.width = 1
        z.bind("location", cp.empty((1, z.p["ctas"]), cp.uint32))
    else:
        z = device.job(one, 1, 1, 1)
        z.bind("input", None)
        z.bind("message", None)
        if z.p["mode"] != 0:
            raise RuntimeError("no resident warp-local comparison kernel")
    local = measure("local_registers", z, 0)
    same("local_delivery", via, local)
    del z, via, local
    run("hot", outputs=False)
    run("hot_input", drive=True, outputs=False)
    run("hot_input_message", drive=True, publish=True, outputs=False)

    def diff(name, a, b):
        if rows[a]["status"] == rows[b]["status"] == "ok":
            deltas[name] = rows[a]["ms"] - rows[b]["ms"]

    diff("connected_minus_sync", "connected", "sync")
    diff("diagnostic_stores", "connected", "hot")
    diff("input_including_activity_change", "hot_input", "hot")
    diff("message_every_tick", "hot_input_message", "hot_input")
    diff("global_exchange_on_local_graph" if mode == 0 else "paging_plus_exchange_on_local_graph",
         "local_mailboxes", "local_registers")
    return result
