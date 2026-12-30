"""Compile for a superposition of independent remote questions.

Uses only the old train-derived fit.json and layout. No evaluation files.
Single-port prediction is the special case of a positive signed majority.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from fit import Fabric, compile_weights, need, Unsupported


def cutover(a, paths):
    # Exact boundary for this fixed directed assignment and the sufficient
    # envelope inequalities. Each newly allowed query can only add spill.
    def try_width(q):
        a.simultaneous = q
        return a.closure(paths)
    last = len(paths)
    best = try_width(last)
    if best is not None:
        return last,best
    low,high = 1,last
    best = try_width(low)
    need(best is not None,'failed to reconstruct original routes')
    while high > low+1:
        mid = (low+high)//2
        ans = try_width(mid)
        if ans is None:
            high=mid
        else:
            low,best=mid,ans
    a.simultaneous = low
    return low,best


def checkpoint(a, task, paths, result, summary, target):
    sizes, worst = result
    p, cert = compile_weights(a,task,(paths,sizes,worst,{}))
    # The two adjacent possible sums at the decision boundary are 0 and +1.
    # Tie goes to class zero. A half-way offset maximizes the minimum margin.
    p[a.m['bias1']] = -.5
    target.mkdir(exist_ok=True,parents=True)
    p.tofile(target/'weights.f32le')
    info = dict(task=task,paths=paths, sizes=sizes, max_spill=worst,
                certificate=cert,parameters=len(p),ratio_pulse_to_noise=min(
                (a.boost[v]*sizes[u]/worst[v] for route in paths
                 for u,v in zip(route,route[1:]) if worst[v]),default=None), **summary)
    (target/'fit.json').write_text(json.dumps(info,indent=2)+'\n')
    return dict(senders=len(sizes), portals=sum(sizes.values()), largest=max(sizes.values()),
                spill=max(worst.values()), min_ratio=info['ratio_pulse_to_noise'])


def run(a, folder):
    initial=time.perf_counter()
    model = folder/'connected'
    base = json.loads((model/'fit.json').read_text())
    task = base['task']
    for k in ('stable','away','signs'):
        task[k]={int(i):int(x) for i,x in task[k].items()}
    paths = base['paths']
    need(len(paths)==len(task['away'])>0,'need complete initial coverage')
    d = folder/'concurrent'
    baseline=d/'original'
    baseline.mkdir(parents=True,exist_ok=True)
    frozen = np.fromfile(model/'weights.f32le',dtype='<f4')
    frozen[a.m['bias1']] = -.5
    frozen.tofile(baseline/'weights.f32le')
    # Reuse an already trained graph before considering any new routing.
    capacity, result = cutover(a,paths)
    at_fixed = dict(width=capacity,original_width=len(paths),same_paths=True)
    print('ENVELOPE',folder,at_fixed,flush=True)
    try:
        status = checkpoint(a,task,paths,result,at_fixed,d/'protected')
    except Unsupported as e:
        status = dict(error=str(e))
    status.update(at_fixed, seconds=time.perf_counter()-initial)
    (d/'boundary.json').write_text(json.dumps(status,indent=2)+'\n')
    print('BOUNDARY',folder,status,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('data',nargs='+',type=Path)
    args=ap.parse_args()
    a=Fabric(args.layout)
    for d in args.data:
        run(a,d)
