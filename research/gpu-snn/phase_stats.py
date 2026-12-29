"""Audit versioned population counts. Times are logical, not wall times.

    python3 phase_stats.py phase.csv
    python3 phase_stats.py --counts earlier.log

The second command accepts the older DELIVERY records without edge detail.
Each input describes one physical setup. Pool counts, never percentages.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path


def check(ok, why):
    if not ok:
        raise ValueError(why)


def show(kind, side, z):
    # A read following a decreasing ID is not necessarily new. Do not
    # report the distinct-event decomposition in that case.
    fields=['possible','fresh','held','empty','regress','sent','distinct','used']
    if kind=='phase':
        fields += ['old','on_time','same_step','future']
    print('TOTAL',kind,side,*[z[f] for f in fields],sep=',')
    issued,first,all_reads=z['sent'],z['distinct'],z['used']
    if z['regress'] or not issued:
        print('UNIDENTIFIED',kind,side,sep=',')
        return
    check(first<=min(issued,all_reads),'invalid spike totals')
    lost,repeat=issued-first,all_reads-first
    print('MASS',kind,side,lost,repeat,issued-all_reads,
          lost/issued,repeat/issued,1-all_reads/issued,sep=',')


def summarize(groups,kind):
    for name in ('local','remote'):
        show(kind,name,groups[name])
    show(kind,'all',groups['local']+groups['remote'])


def counts(path):
    groups={'local':Counter(),'remote':Counter()}
    seed=None
    pending=set()
    completed=0
    with path.open() as f:
        for row in csv.reader(f):
            if not row:
                continue
            if row[0] in ('CONTROL','INSTRUMENT'):
                check(not pending,'unfinished trace')
                seed,ticks=map(int,row[1:3])
                pending=set(groups)
            elif row[0]=='DELIVERY':
                check(seed is not None and len(row)==12 and row[1] in pending,'unpaired trace')
                side=row[1]
                t,arcs,possible,fresh,held,empty,regress,sent,distinct,used=map(int,row[2:])
                check(t==ticks and possible==(ticks-1)*arcs and
                      fresh+held+empty+regress==ticks*arcs,'generation balance')
                groups[side].update(dict(possible=possible,fresh=fresh,held=held,empty=empty,
                                         regress=regress,sent=sent,distinct=distinct,used=used))
                pending.remove(side)
                if not pending:
                    completed+=1
    check(completed and not pending,'missing complete DELIVERY pair')
    print('TRACES',completed,sep=',')
    summarize(groups,'counts')


def feasibility(edges, n, limit):
    # h[v] >= h[u] + peak_gen-1-peak_tick-limit for every positive read.
    # All vertices start from a zero super-source. A positive cycle is
    # infeasible. On convergence the potentials themselves are a certificate.
    h=[0]*n
    prev=[None]*n
    for _ in range(n):
        changed=None
        for e in edges:
            u,v,g=e[:3]
            req=h[u]+g-limit
            if h[v]<req:
                h[v]=req
                prev[v]=e
                changed=v
        if changed is None:
            check(all(h[v]>=h[u]+g-limit for u,v,g,*rest in edges),'invalid witness')
            return h,[]
    v=changed
    for _ in range(n):
        v=prev[v][0]
    start=v
    cycle=[]
    while True:
        e=prev[v]
        cycle.append(e)
        v=e[0]
        if v==start:
            break
    cycle.reverse()
    check(sum(e[2] for e in cycle)>limit*len(cycle),'nonpositive cycle')
    return None,cycle


def retime(edges, n):
    if not edges:
        print('SILENT')
        return
    # Zero is the lower bound for a nonnegative excess. A feasible
    # solution at zero may also allow strict precedence (limit=-1).
    lo=-1
    hi=max(0,max(e[2] for e in edges))
    h=[0]*n
    witness=[]
    while hi-lo>1:
        mid=(hi+lo)//2
        labels,bad=feasibility(edges,n,mid)
        if bad:
            witness=bad
            lo=mid
        else:
            hi=mid
            h=labels
    if not hi:
        strict,witness=feasibility(edges,n,-1)
        if not witness:
            h=strict
    check(all(h[v]>=h[u]+g-hi for u,v,g,*rest in edges),'upper certificate')
    print('RETIME',len(edges),hi,len(witness),sum(e[2] for e in witness),sep=',')
    # For a positive result, the lower witness is a cycle at hi-1.
    # At hi=0 it shows why one full tick of lag may be infeasible.
    for e in witness:
        print('WITNESS',*e,sep=',')
    print('POTENTIAL',*h,sep=',')


def audit(path):
    groups={'local':Counter(),'remote':Counter()}
    edges=[]
    ids=set()
    run=None
    with path.open() as f:
        for row in csv.DictReader(f):
            r={k:int(v) for k,v in row.items()}
            t=r['ticks']
            key=(r['seed'],t)
            if run is None:
                run=key
            check(run==key and min(r.values())>=0 and t>1 and r['remote']<=1,'mixed or invalid inputs')
            u,v=r['src'],r['dst']
            ids.update((u,v))
            check(sum(r[k] for k in ('fresh','held','empty','regress'))==t,'generation accounting')
            r['possible']=t-1
            r['old']=r['used']-r['on_time']-r['same_step']-r['future']
            check(r['old']>=0 and bool(r['peak_count'])==bool(r['used']),'mass accounting')
            if r['peak_count']:
                gen,tick=r['peak_gen'],r['peak_tick']
                g=gen-1-tick
                check(0<gen<t and tick<t and (g>0)==bool(r['future']),'peak inconsistent with count')
                edges.append((u,v,g,gen,tick,r['peak_count']))
            groups['remote' if r['remote'] else 'local'].update(r)
    check(ids,'no routes')
    print('OBSERVATION',*run,sep=',')
    summarize(groups,'phase')
    retime(edges,max(ids)+1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path)
    p.add_argument('--counts',action='store_true')
    a=p.parse_args()
    (counts if a.counts else audit)(a.path)
