# SPDX-License-Identifier: Apache-2.0
"""Finite resident burst. Export aggregate measurements only."""
import ctypes as C
from time import perf_counter_ns as clock
import cupy as cp
import numpy as np


def _stats(a):
    if not len(a):
        return None
    q = np.percentile(a, [50, 95])
    return dict(mean=float(np.mean(a)), p50=float(q[0]), p95=float(q[1]))


def _replay(done, origin, period):
    available = busy = 0.
    late = peak = drops = left = 0
    departures = []
    for i, gap in enumerate(np.diff(np.r_[origin, done])):
        arrival = i * period
        available = max(available, arrival) + int(gap)
        departures.append(available)
        while left <= i and departures[left] <= arrival:
            left += 1
        peak = max(peak, i + 1 - left)
        late += int(available > arrival + period)
        if busy > arrival:
            drops += 1
        else:
            busy = arrival + int(gap)
    return dict(period_ns=period, fifo_peak_including_service=peak,
                fifo_deadline_misses=late, no_queue_drop_new=drops,
                fifo_drain_ns=available - (len(done) - 1) * period)


def _trace(z, period):
    n = z.j.n
    count = (z.j.w + z.j.b - 1) // z.j.b
    complete, timeout, first_sm, resume_sm, prefix = map(int, z["audit"].get())
    loc = z["location"][0, :count].get()
    start, pub, done = z["timing"].get().astype(np.int64).T
    if (complete != n or np.any(z["ready"].get() != count)
            or np.any(loc == 0xffffffff) or np.any(start <= 0)
            or np.any(pub < start) or np.any(done < pub)
            or np.any(np.diff(done) < 0) or np.any(np.diff(pub) < 0)):
        raise RuntimeError("incomplete publication, decision or invalid native trace")
    origin = int(start.min())
    last = int(pub.max())
    early = int(np.count_nonzero(done < last))
    if not timeout:
        prefix = n
    elif not early <= prefix < n:
        raise RuntimeError("inconsistent timeout progress")
    # Zero-prefix replay overwrites audit[2], as it starts at index zero.
    sms = set(map(int, loc))
    pending = np.arange(1, n + 1) - np.searchsorted(done, pub, side="right")
    if period is None:
        period = (last - origin) / n
        if period <= 0:
            raise RuntimeError("producer duration below timer resolution")
    return dict(
        completed=complete, actual_lost=n-complete, published_ctas_per_record=count,
        wait_expired=bool(timeout), before_fallback=prefix, replayed_records=n-prefix,
        decisions_before_last_publication=early, observed_pipeline_overlap=bool(early),
        producer_sms_observed=len(sms),
        primary_sm_seen_in_producer=first_sm in sms if prefix else None,
        resume_sm_seen_in_producer=(resume_sm if prefix else first_sm) in sms if timeout else None,
        published_pending_peak=int(max(0, pending.max())),
        producer_span_ns=last-origin, first_publication_ns=int(pub[0])-origin,
        fill_to_first_decision_ns=int(done[0])-origin,
        drain_after_last_publication_ns=int(done[-1])-last,
        device_span_ns=int(done[-1])-origin,
        first_cta_to_decision_ns=_stats(done-start),
        publication_to_decision_ns=_stats(done-pub),
        decision_period_ns=_stats(np.diff(done)), producer_period_ns=_stats(np.diff(pub)),
        modeled=_replay(done, origin, period))


def compare(device, z, model):
    """Inputs and weights are already resident. Native service owns its streams."""
    j, lib = z.j, device.lib
    if j.n < 1 or j.width <= 0 or j.loop or z.p["mode"] or model["kind"] != 3:
        raise ValueError("expected independent resident experts and spiking decoder")
    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    begin = clock()
    device.predict(z, model)
    z.bind("ready", cp.empty(j.n, cp.uint32))
    z.bind("audit", cp.empty(5, cp.uint32))
    z.bind("timing", cp.empty((j.n, 3), cp.uint64))
    stream.synchronize()
    result = dict(shared_setup_ns=clock()-begin, records=j.n, ticks_per_record=j.t,
                  warps=j.w, expert_warps=j.width, block_warps=j.b,
                  slots=j.slots, classes=j.classes, total_sms=int(device.sms),
                  job_live_bytes=int(z.live()), returned_bytes=int(z["answer"].nbytes),
                  message_bytes=int(z["message"].nbytes),
                  contract="Resident inputs. One unpaced burst per mode, gy=1. "
                  "GPU decisions returned together after serve. Full cost includes shared "
                  "setup once per standalone mode and excludes diagnostic trace copies. "
                  "Overlap means a decision preceded final publication, not guaranteed progress. "
                  "SM comparisons concern observed sites, not simultaneous occupancy.",
                  replay_assumptions="Modeled only: arrivals every serial producer span/N "
                  "with one-period deadline. Service costs are GPU decision gaps including "
                  "initial fill. Unlimited FIFO or drop arrivals while busy with no queue. "
                  "No host transfers in this hypothetical replay.")
    budget, period, reference = 0, None, None
    try:
        for key in ("serial_event", "ordinary", "green"):
            isolated = key == "green"
            service = C.c_void_p()
            props = (C.c_int * 6)()
            row = result[key] = dict(wait_budget_ns=budget)
            z["location"][0].fill(0xffffffff)
            z["audit"].fill(0xffffffff)
            z["answer"].fill(np.nan)
            stream.synchronize()
            try:
                start = clock()
                rc = lib.create_service(C.byref(service), int(isolated), props)
                row.update(setup_ns=clock()-start, create_status=int(rc))
                if isolated:
                    default, relaxed, chosen, p, h, error = props
                    row["partition"] = dict(default_min=default, relaxed_min=relaxed,
                        selected=chosen, producer_sms=p, head_sms=h, driver_status=error,
                        allocated=not rc, relaxed_coscheduling=not rc and chosen == 1,
                        reduced_vs_default=bool(not rc and default and h < default))
                if rc:
                    if isolated:
                        row["status"] = "partition_unavailable"
                        continue
                    raise RuntimeError("create_service status %d" % rc)
                start = clock()
                rc = lib.serve(service, C.byref(j), int(key != "serial_event"), budget)
                finished = clock()
                row.update(serve_ns=finished-start, serve_status=int(rc))
                if rc:
                    # Earlier launches may still own the shared buffers.
                    try:
                        cp.cuda.runtime.deviceSynchronize()
                    except cp.cuda.runtime.CUDARuntimeError as exc:
                        row["sync_status"] = int(exc.status)
                    if isolated:
                        row["status"] = "green_serve_failed"
                        continue
                    raise RuntimeError("serve status %d" % rc)
                answer = z["answer"].get()
                returned = clock()
                row.update(return_ns=returned-finished, resident_to_host_ns=returned-start,
                           amortized_host_period_ns=(returned-start)/j.n)
                if not np.isfinite(answer).all():
                    raise RuntimeError("nonfinite or unwritten answer")
                if reference is None:
                    reference = answer
                    # Allow waiting for the cost of a complete serial service,
                    # then switch to exact completion of the unpublished suffix.
                    budget = max(1, finished-start)
                row["exact_match"] = bool(np.array_equal(answer, reference))
                if not row["exact_match"]:
                    raise RuntimeError("service changed validation answers: " + key)
                row.update(_trace(z, period))
                period = row["modeled"]["period_ns"]
                row["status"] = "resumed" if row["wait_expired"] else "complete"
            finally:
                if service.value:
                    start = clock()
                    lib.release_service(service)
                    row["release_ns"] = clock()-start
                    if "resident_to_host_ns" in row:
                        row["full_ns"] = (result["shared_setup_ns"] + row["setup_ns"]
                                          + row["resident_to_host_ns"] + row["release_ns"])
    finally:
        for key in ("ready", "timing", "audit"):
            z.bind(key, None)
    return result
