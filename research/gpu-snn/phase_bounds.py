"""Post hoc deterministic bounds on the public read-T.csv, CPU only.

    python3 phase_bounds.py read-100.csv read-30000.csv

The intervals use exact signed differences of publication and receiver
steps (j - t). Zero is the desired one-step delivery. See phase-results.md.
"""
from collections import Counter, defaultdict
import csv
import sys


def bound(path):
    pairs=defaultdict(Counter)
    total=Counter()
    full_width=[]
    runs=set()
    peaks={}
    with open(path,newline='') as f:
        for data in csv.DictReader(f):
            r={k:int(v) for k,v in data.items()}
            runs.add((r['ticks'],r['seed']))
            if r['regress']:
                raise ValueError("nonmonotone generations")
            u,v=r['src'],r['dst']
            sent,d,used=r['sent'],r['distinct'],r['used']
            on,same,future=r['on_time'],r['same_step'],r['future']
            old=used-on-same-future
            delta=r['peak_gen']-r['peak_tick']
            if min(old,same,future,on)<0 or on>d or d>min(used,sent):
                raise ValueError("invalid counts")
            # One chosen displacement can match each generation at most
            # once on this arc. The free bound permits a separate choice on each arc.
            neg=min(old,d)
            pos=min(max(same,future),d)
            pairs[u,v].update(on=on,neg=neg,pos=pos,f=future,z=same,used=used)
            total.update(arcs=1,sent=sent,distinct=d,used=used,
                         on=on,free=max(on,neg,pos),future=future)
            if used:
                peaks[u,v]=max(peaks.get((u,v),delta-1),delta-1)
                # Compute the exact range on arcs that have some read
                # in any of the first three bins. Otherwise use zero.
                low=-r['max_age'] if old else 0 if on else 1 if same else delta
                if (old>0)!=(r['max_age']>0) or low>delta:
                    raise ValueError("bad extrema")
                full_width.append(delta-low)
    if len(runs)!=1:
        raise ValueError("one complete trace required")
    seen=set()
    lower=[]
    for u,v in list(pairs):
        if (v,u) in seen:
            continue
        seen.add((u,v))
        a=pairs[u,v]
        if u==v:
            total.update(aligned=a['on'],forced=a['f'])
            continue
        b=pairs.get((v,u),Counter())
        # A positive real offset difference makes every g>=0 in
        # reverse a strict excess in local numbering, and vice versa.
        # At zero only g>0 is an excess. These are separate lower
        # bounds, not the result of a single choice of clock.
        total.update(aligned=max(a['on']+b['on'],a['neg']+b['pos'],a['pos']+b['neg']),
                     forced=min(a['f']+b['f'],a['f']+a['z'],b['f']+b['z']))
        if (u,v) in peaks and (v,u) in peaks:
            g=peaks[u,v]+peaks[v,u]
            lower.append(max(0,(g+1)//2))
    print('BOUNDS',*next(iter(runs)),*[total[k] for k in
          ('arcs','sent','distinct','used','on','free','aligned','future','forced')],sep=',')
    print('RECIPROCAL',len(lower),sum(x>0 for x in lower),max(lower,default=0),sep=',')
    # Order statistics of conservative lower bounds for max absolute
    # discrepancy after an independent real-valued shift on each edge.
    full_width.sort()
    if full_width:
        print('SPAN',len(full_width),sum(x>0 for x in full_width),
              full_width[(len(full_width)-1)//2],full_width[-1],sep=',')


if __name__=='__main__':
    for path in sys.argv[1:]:
        bound(path)
