"""Certify local delivery dynamics from the connected late-pair checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit import Fabric, UNIT, need
from late_pair_check import delivery
from reduce import unpack, prove
from state_certificate import Banks, direct, rn


def run(root):
    layout = Path('connected')
    a = Fabric(layout)
    m = a.m
    fmt = json.loads((root / 'format.json').read_text())
    p = np.fromfile(root / layout / 'weights.f32le', dtype='<f4')
    cfg = unpack(a, p)
    proof = prove(a, p, cfg)
    sites, dist, inc = delivery(a, cfg, proof, p, fmt)
    sites = sites[len(fmt['a']):]
    inc = inc[-len(sites):]
    banks = Banks(cfg, proof, dict(site=sites))
    degree = np.array([len(a.links[v]) for v in sites])
    need(np.all(degree > 0) and np.all(inc > 0), 'invalid current bounds')
    gain = p[m['input_gain']:m['steps']][fmt['b']]
    current = {k: direct(gain, fmt[k]) for k in ('low', 'high', 'half_probe', 'probe')}
    ask, middle, last = (fmt[k] for k in ('ask', 'middle', 'last'))
    ticks, width = m['ticks'], m['bin_ticks']
    need(fmt['ticks'] == ticks and 0 <= fmt['first'] < fmt['second'] < ask
         and ask + width <= middle and middle + width <= last and last + width <= ticks
         and all(t % width == 0 for t in (middle, last, ticks)), 'read windows')
    need(dist.min() >= 0, 'disconnected pair')
    y = np.arange(2)[:, None]
    zero = np.zeros((2, len(sites)))
    spill = inc * degree * UNIT
    state = banks.zeros(2)
    for t in range(ask):
        drives = [np.where(y, current['high'][side], current['low'][side])
                  if t >= fmt['second'] else zero for side in (0, 1)]
        state = banks.step(state, *drives)
    # A zero lower bound and full fan-in upper bound cover any prior
    # arrivals. Silence here means no direct probe on this B site.
    for t in range(ask, middle):
        nxt = banks.step(state, zero, zero + spill)
        if t >= middle - width:
            need(np.array_equal(nxt, state), 'nonstationary baseline')
        state = nxt
    baseline = banks.sums(state)
    # The same fixed point therefore holds forever on unselected B sites.
    # Each frontier item represents both Y values and every bank. There
    # are no cross-bank taps in Banks. Each column may take its own path.
    def advance(s, level, h):
        lo, hi = current[level]
        if h is None:  # high command forces the sensor even without a message
            lower, upper = 0., spill
        else:
            lower, upper = h * inc * UNIT, h * spill
        return banks.step(s, rn(zero + lo + lower), rn(zero + hi + upper))

    def key(s, previous):
        return previous, np.packbits(s).tobytes()

    reached = {key(state, 0): state}
    frontier = [(state, 0)]
    edges = 0
    while frontier:
        s, previous = frontier.pop()
        for h in (0, 1):
            nxt = advance(s, 'half_probe', h)
            delta = banks.sums(nxt) - baseline
            need(np.all(delta == (1 + 2*y)*h - 2*previous),
                 ('middle transfer', previous, h, np.unique(delta, axis=1).tolist()))
            edges += 1
            k = key(nxt, h)
            if k not in reached:
                reached[k] = nxt
                frontier.append((nxt, h))
    need(edges == 2 * len(reached), 'incomplete invariant')
    # Check every exit, including histories that need more than the
    # actual middle phase to reach. The last read bin must be settled.
    for (previous, _), s in reached.items():
        for t in range(last, ticks):
            s = advance(s, 'probe', None)
            delta = banks.sums(s) - baseline
            need(np.all(delta == (1 + 2*y) - 2*previous), 'forced high transfer')
            if t >= ticks - width:
                need(np.all(delta == 2*y - 1), 'last bin still transient')
            previous = 1

    heads = p[m['readout']:m['bias']].reshape(2, -1, m['regions'])
    expected = np.zeros_like(heads, dtype='f8')
    sizes = np.array([a.r[v]['cells'] for v in sites])
    signs = np.array(fmt['signs'])
    need(np.isin(signs, (-1, 1)).all(), 'orientation')
    for end, factor in ((middle, 1), (last, -2), (ticks, 1)):
        expected[1, end//width - 1, sites] = factor * signs * sizes / 8
    need(np.array_equal(heads, expected) and not p[m['bias']:m['theta']].any(),
         'unexpected readout')
    # H is the number of hits in the last middle bin. Telescoping leaves
    # the last and preceding boundary letters. Numerator is integral.
    u = 2.**-24
    r = (np.count_nonzero(heads) + 2)*u
    # At most three additional spikes per tick in any read bin.
    error = float(4 * (baseline.max(axis=0) + 3).sum() * r / (1-r))
    need(0 < r < 1 and error < 1/width, 'nonzero integer margin not protected')
    start = last - width
    # For a continuous stream starting at ask+d, enumerate arrival times,
    # not delivery words. Require strict correctness for both orientations.
    delays = np.arange(ticks - ask + 1)
    arrival = ask + delays
    hits = np.clip(last - arrival, 0, width)
    change = (arrival < last).astype(int) - (arrival < start).astype(int)
    numerator = (2*y - 1)*(width - 2*hits) - 4*change
    good = np.all(numerator * (1 - 2*y) > 0, axis=0)
    need(good[0] and not good[-1], 'no delay boundary')
    limit = int(np.flatnonzero(~good)[0] - 1)
    out = dict(banks=len(sites), invariant_states=len(reached), transitions=edges,
               arbitrary_pre_middle=True, unselected_contribution=0,
               sensor='0 before middle; h=any incoming spike during middle; 1 from last',
               deviation='F[t]=(1+2*Y)*h[t]-2*h[t-1]',
               window_start=start, window_end_exclusive=last, width=width,
               H='sum(h[start:last])', boundary='h[last-1]-h[start-1]',
               numerator='sign*((2*Y-1)*(width-2*H)-4*boundary)',
               class_exact='int(numerator>0)', margin='numerator/width',
               roundoff_bound=error, fp32_guarantee='nonzero numerator only',
               max_monotone_delay_from_ask=limit, latest_arrival_inclusive=ask+limit,
               latest_relative_to_middle=ask+limit-middle,
               worst_clock_distance=int(dist.max()),
               all_clock_routes_within_limit=bool(dist.max() <= limit))
    (root / 'late_delivery.json').write_text(json.dumps(out, indent=2) + '\n')
    print('DELIVERY', json.dumps(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
