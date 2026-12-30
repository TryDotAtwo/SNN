"""Post-fit comparisons. No label, matching or topology is sent back to fit."""
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path
import numpy as np
from fit import Fabric


def rows(file):
    with file.open(newline='') as f:
        yield from csv.DictReader(f)


def owners(a):
    group = {}
    for start in a.r:
        if start not in group:
            group[start] = start
            stack = [start]
            while stack:
                u = stack.pop()
                for v in a.links[u]:
                    if v not in group:
                        group[v] = start
                        stack.append(v)
    return group


def learned(path):
    info = json.loads(path.read_text())
    task = info['task']
    return info, {int(i): v for i, v in task['away'].items()}, {int(i): v for i, v in task['signs'].items()}


def evidence(data, arm, a, who, w):
    info, pairs, signs = learned(data / arm / 'fit.json')
    if data.name == 'transfer':
        actual = json.loads((data/'ground_truth.json').read_text())
        channels, flips = actual['ports'], actual['signs']
    else:
        channels = np.loadtxt(data/'ports.txt', skiprows=1, dtype=int).tolist()
        flips = [0] * len(channels)
    assert pairs == dict(channels)
    assert signs == {i: 1-2*s for (i, j), s in zip(channels, flips)}
    dist = {r[0]: len(r)-1 for r in info['paths']}
    separated, installed = [], []
    for addr, (i, j) in enumerate(channels):
        src, dst = a.site[j], a.site[i]
        cut = who[src] != who[dst]
        length = dist.get(src, 0)
        assert not (cut and length)
        separated.append(int(cut))
        installed.append(length)
        w.writerow([str(data), arm, addr, i, j, flips[addr], src, dst, cut, length])
    predictions = data / (arm+'-test') / 'predictions.csv'
    qt = defaultdict(list)
    mins = []
    for r in rows(predictions):
        remote = r['condition'].startswith('other')
        j = int(r['address'])
        routed = not remote or installed[j] > 0
        hit = r['pred'] == r['true']
        if routed:
            mins.append((2*int(r['true'])-1)*float(r['margin']))
        qt[(routed,remote and separated[j], int(r['row'])//4)].append(hit)
    full = sum(all(h) for h in qt.values())
    upper = sum(not cut for _,cut,_ in qt)
    feasible = sum(b for b,_,_ in qt)
    assert all(len(h) == 4 for h in qt.values())
    local = sum(z['tiles']*2+7 for z in info['certificate'])
    published = sum(info['sizes'].values())
    print('CASE',str(data),arm,'flips',sum(flips),'links',len(dist),
          'different_components',sum(separated),'quartets',len(qt),'upper',upper,
          'routed',feasible,'full',full,'local',local,'sending',published,
          'min_margin',min(mins),'durations',info['phases_ms'],flush=True)
    return installed


def delay_breakdown(length, a):
    data = Path('queries/0')
    info = json.loads((data/'connected'/'fit.json').read_text())
    crossing = {p[0]: sum(a.r[u]['block'] != a.r[v]['block'] for u, v in zip(p,p[1:]))
                for p in info['paths']}
    channels = np.loadtxt(data/'ports.txt',skiprows=1,dtype=int)
    bins = defaultdict(list)
    for r in rows(data/'async-valid'/'predictions.csv'):
        if not r['condition'].startswith('other'):
            continue
        j = int(r['address'])
        hops = crossing[a.site[channels[j,1]]]
        for key in [(length[j],hops),('all',hops)]:
            bins[key].append(r['pred'] != r['true'])
    with open('timing-breakdown.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['path','cross_cta','n','errors'])
        for (k,h), hits in bins.items():
            w.writerow([k,h,len(hits),sum(hits)])
            if k == 'all':
                print('ASYNC remote',h,len(hits),sum(hits))


if __name__ == '__main__':
    with open('matches.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['panel','model','address','write','query','inverted','sender','receiver',
                    'separated','length'])
        for arm in ['connected','partitioned']:
            a = Fabric(Path(arm))
            groups = owners(a)
            print('COMPONENTS',arm,sorted(Counter(groups.values()).values()))
            for name in ['queries/0','transfer']:
                lengths = evidence(Path(name), arm, a, groups, w)
                if name == 'queries/0' and arm == 'connected':
                    delay_breakdown(lengths, a)
