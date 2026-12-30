"""Certify arbitrary binary remote pulse trains without packets or labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit import Fabric, need
from reduce import unpack, prove
from state_certificate import Banks, transport


def check(d, out):
    a = Fabric(Path('connected'))
    m = a.m
    info = json.loads((d / 'fit.json').read_text())
    task = info['task']
    p = np.fromfile(d / 'weights.f32le', dtype='<f4')
    cfg = unpack(a, p)
    proof = prove(a, p, cfg)
    route = transport(a, p, info, cfg, proof)
    banks = Banks(cfg, proof, route)
    sites = banks.sites
    n = len(sites)
    onset = task['onset']
    half = task['switch'] - onset
    need(0 < 2*half <= onset and onset + 2*half == m['ticks'], 'write duration')
    # transport bounds a quiet transmitter even at low. A zero byte
    # cannot increase its drive. Each independent relay regenerates the
    # previous tick's letter despite all non-path senders firing together.
    away = [task['away'][str(k)] for k in route['band']]
    need(0 < task['low'] < task['high'] <= 255 and
         np.all(p[m['input_gain']:m['steps']][away] >= 0), 'quiet query bound')
    need(np.all(route['lower'] >= 0) and np.all(route['upper'] >= route['lower']),
         'current intervals')
    x = np.arange(2)[:, None]
    lo, hi = route['direct']
    state = banks.zeros(2)
    zero = np.zeros((2, n))
    for t in range(onset):
        if t < 2*half:
            bit = x if t < half else 1-x
            drives = [np.where(bit, hi[k], lo[k]) for k in (0, 1)]
        else:
            drives = (zero, zero)
        state = banks.step(state, *drives)
    base = banks.sums(state)

    def advance(s, h):
        return banks.step(s, zero + route['lower'][:, h], zero + route['upper'][:, h])

    need(np.array_equal(advance(state, 0), state), 'not stationary before first arrival')
    # Rows encode both writes. Each bank has local taps only, so the
    # projection onto any one bank covers its arbitrary independent word.
    def key(s, h):
        return h, np.packbits(s).tobytes()

    seen = {key(state, 0)}
    todo = [(state, 0)]
    transitions = 0
    while todo:
        s, prev = todo.pop()
        for h in (0, 1):
            nxt = advance(s, h)
            delta = banks.sums(nxt) - base
            need(np.all(delta == (1 + 2*x)*h - 2*prev),
                 ('pulse response', prev, h, np.unique(delta, axis=1).tolist()))
            transitions += 1
            k = key(nxt, h)
            if k not in seen:
                seen.add(k)
                todo.append((nxt, h))
    need(transitions == 2*len(seen), 'incomplete closure')

    w = m['bin_ticks']
    left, right = task['left'], task['right']
    need(onset <= left*w and left < right and (right+1)*w <= m['ticks'], 'head windows')
    signs = np.array([task['signs'][str(k)] for k in route['band']])
    sizes = np.array([a.r[v]['cells'] for v in sites])
    need(np.isin(signs, (-1, 1)).all(), 'orientation')
    head = p[m['readout']:m['bias']].reshape(2, -1, m['regions'])
    expected = np.zeros_like(head, dtype='f8')
    expected[1, left, sites] = -signs*sizes/8
    expected[1, right, sites] = signs*sizes/8
    need(np.array_equal(head, expected) and p[m['bias0']] == 0 and
         p[m['bias1']] == -.5, 'unexpected original head')

    # In either bin sum(F)=(2X-1)*H+2*(last-before), at most w+2.
    # One positive and one negative term per bank. All partial sums
    # of any binary reduction tree are bounded by the larger sign total.
    ceiling = w*base.max(axis=0) + w + 2
    need(np.max(ceiling) < 2**24 and np.max(sizes*w) < 2**24,
         'inexact integer conversion')
    total = int(ceiling.sum()) / w
    bias = -.5 / w
    stored = float(np.float32(bias))
    u = 2.**-24
    terms = 2*n
    need(terms*u < 1, 'reduction depth')
    products = 2*total*2*u/(1-2*u)
    # Include the initial float32 rounding of the hypothetical bias.
    # No checkpoint is written. Rounded bias is included in the peak.
    error = (products + terms*u*(total + abs(stored)))/(1-terms*u) + abs(bias)*u
    need(error < .5/w, ('FP32 error', error, .5/w))
    report = dict(banks=n, write_half=half, onset=onset, query_high=task['high'],
                  states=len(seen), transitions=transitions, stationary_before_arrival=True,
                  relay_gaps=route['min_gap'], delay_by_write_port={
                      str(k): int(v) for k, v in zip(route['band'], route['delay'])},
                  response='F_t=(1+2X)*h_t-2*h_previous; h_t=query[t-delay], zero before onset',
                  window='G=(2X-1)*sum(h)+2*(h_last-h_before)',
                  numerator='N=sum(sign*(G_right-G_left))', prediction='int(N>0)',
                  width=w, left_bin=left, right_bin=right, bias1_required=stored,
                  sign_total_bound=total, fp32_error=error, ideal_margin=.5/w,
                  guaranteed_margin=.5/w-error)
    out.mkdir(exist_ok=True, parents=True)
    (out/'guarantee.json').write_text(json.dumps(report, indent=2) + '\n')
    print('CERTIFIED', n, len(seen), error, .5/w)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('out', type=Path)
    args = cli.parse_args()
    check(args.checkpoint, args.out)
