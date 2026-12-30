"""Compare sub-grid signal to accumulated noise. Run on a remote CPU.

Run: python probe.py --background 8192 131072 --radix 4
Inputs are experimental conditions, not planner cutoffs.
"""
from argparse import ArgumentParser
import json
from math import sqrt

import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import binom

from carry import Lift, Rotated, reach_peak, symmetric_bits


def sr(t, L, steps):
    # t independent +/- pairs. H1 adds 'steps' early positive impulses,
    # H0 substitutes the same number of exact zeros. No access to output path.
    p = 1.0 / L
    pmf = binom.pmf(np.arange(t+1), t, p)
    null = fftconvolve(pmf, pmf[::-1])
    alt = np.convolve(null, binom.pmf(np.arange(steps+1), steps, p))
    tv = .5 * np.abs(alt-np.pad(null, (0, steps))).sum()
    return dict(sr_error=float((1-tv)/2), sr_null_std=sqrt(2*t*p*(1-p)),
                sr_error_lower=float(max(0, (1-steps*p*pmf.dot(pmf))/2)))


def replay(t, L, h, steps):
    # The two slots are queried only after the whole stream. They receive
    # opposite signs at every background step. Each physical write is unary.
    q = {0:1}
    readouts = []
    for injected in (0, steps):
        game, rotated = Lift(2, L), Rotated(2, h)
        def event(m):
            game.write(m, {0:1})
            game.write(-m, {1:1})
            rotated.write((m, 0), {0:1})
            rotated.write((-m, 0), {1:1})
        for i in range(steps):
            event(int(i < injected))
        for _ in range(t):
            event(1)
            event(-1)
        nums = [rotated.read_numerators({j:1}) for j in range(2)]
        assert nums == [(injected, 0), (-injected, 0)]
        assert all(abs(game.read({j:1})*L-nums[j][0]) <= L//2 for j in range(2))
        readouts.append([game.read(q), nums[0][0], injected])
    max_num = t+steps  # safe even when every positive background step comes first
    direct = symmetric_bits(max_num)
    return dict(background=2*t, signal_ticks=steps, L=L, h=h,
                readouts_lift_rotated_direct=readouts,
                # Same number of scalar coordinates, two addresses.
                per_coord_bits=dict(lift=game.state_bits(max_num, True)//2,
                                    rotated=rotated.state_bits(max_num, True)//4,
                                    direct=direct),
                **sr(t, L, steps))


def main():
    p = ArgumentParser()
    p.add_argument('--background', nargs='+', type=int, required=True)
    p.add_argument('--radix', type=int, required=True)
    args = p.parse_args()
    L = args.radix
    if L <= 2 or L % 2 or any(t < 2 or t % 2 for t in args.background):
        p.error("even radix > 2 and even positive background counts required")
    # First possible support overlap, each parity class of the quantizer.
    for q in (L-1, L):
        print("PAIR", json.dumps(reach_peak(3, q, L)), flush=True)
    for length in args.background:
        for steps in (1, L):
            print("REPLAY", json.dumps(replay(length//2, L, L, steps)), flush=True)
    print("PROBE_DONE", flush=True)


if __name__ == '__main__':
    main()
