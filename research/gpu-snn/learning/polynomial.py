"""Boolean polynomials for the retained local networks, no stimulus examples.

A monomial is an integer bit mask. Multiplication uses union because each
variable is idempotent. Only the values that actually arise are represented.
There is no degree cutoff, statistical pruning or test-set input.
"""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np

from fit import Fabric, need
from reduce import unpack, prove
from state_certificate import transport, Banks, rn

ZERO=()
ONE=((0,1),)


def variable(i):
    return ((1<<int(i),1),)


def combine(terms):
    out={}
    for m,w in terms:
        out[m]=out.get(m,0)+w
    return tuple(sorted((m,c) for m,c in out.items() if c))


def linear(expressions):
    return combine((m,k*w) for k,a in expressions if k for m,w in a)


@lru_cache(maxsize=None)
def mul(a,b):
    if a==ONE:
        return b
    if b==ONE:
        return a
    return combine((u|v,x*y) for u,x in a for v,y in b)


def mobius(table):
    # Indices are little-endian binary patterns of input spike bits.
    values=list(map(int,table))
    k=1
    while k<len(values):
        for j in range(len(values)):
            if j&k:
                values[j]-=values[j^k]
        k*=2
    return tuple((i,c) for i,c in enumerate(values) if c)


@lru_cache(maxsize=None)
def substitute(terms,inputs):
    answer=[]
    for bits,c in terms:
        f=ONE
        while bits and f:
            bit=bits&-bits
            bits-=bit
            f=mul(f,inputs[bit.bit_length()-1])
        if f:
            answer.append((c,f))
    return linear(answer)


def primitives(banks, result):
    # Each truth table has as inputs previous spikes and, optionally, a
    # single varying external level or the presence of one routed pulse.
    K=len(banks.sites)
    zero=np.zeros(K)
    off,on=result['direct']
    bounds={'rest':[(zero,zero)], 'write':[off,on],
            'read':[(result['lower'][:,j],result['upper'][:,j]) for j in [0,1]]}
    tables=[]
    tensor={i:t for t,i in enumerate(banks.tensor_indices)}
    for i,sources in enumerate(banks.edges):
        b=banks.bank[i]
        cases={}
        for kind,levels in bounds.items():
            outputs=[]
            for lo,hi in levels:
                for code in range(1<<len(sources)):
                    compare=[]
                    for side,v in enumerate((lo[b],hi[b])):
                        if banks.scalar[i]:
                            x=rn(banks.bias[i]+v)
                            for j,(k,w) in enumerate(sources):
                                if (code>>j)&1:
                                    x=rn(x+w)
                        else:
                            x=rn(banks.mma[code,side,tensor[i]]+v)
                        compare.append(int(x>=banks.theta[i]))
                    need(compare[0]==compare[1],
                         ('ambiguous gate',int(banks.ids[i]),kind,code,lo[b],hi[b]))
                    outputs.append(compare[0])
            cases[kind]=mobius(outputs)
        tables.append((b,tuple(j for j,w in sources),cases))
    return tables

def verify(a,d):
    before=time.perf_counter()
    m=a.m
    info=json.loads((d/'ring/fit.json').read_text())
    task=info['task']
    port=json.loads((d/'ports.json').read_text())
    need(port['slots']==info['slots'] and port['ticks']==m['ticks'] and
         port['bands']==m['bands'] and
         all(task[key]==port[key] for key in ('low','high','onset','switch')),
         'protocol')
    p=np.fromfile(d/'ring/weights.f32le',dtype='<f4')
    cfg=unpack(a,p)
    proof=prove(a,p,cfg)
    result=transport(a,p,info,cfg,proof)
    banks=Banks(cfg,proof,result)
    gates=primitives(banks,result)
    sites=banks.sites
    cells=np.split(np.arange(len(gates)),banks.begins[1:])
    msize=m['bin_ticks']
    onset=port['onset']
    K=len(sites)
    period=list(map(lambda v:len(a.tiles[v]),sites))
    nf=len(port['slots'])
    selected={int(v):j for j,v in enumerate(result['band'])}
    readout=p[m['readout']:m['bias']].reshape(2,-1,m['regions'])
    outside=readout.copy()
    outside[1,onset//msize:,sites]=0
    need(not np.any(outside) and p[m['bias0']]==0 and p[m['bias1']]==-.5,'head terms')
    # Use integer weights in units of one counted spike.
    size=np.asarray([a.r[v]['cells'] for v in sites])
    scales=8*readout[1][:,sites].astype('f8')/(size*msize)
    need(np.array_equal(scales,scales.astype(int)),'head not integral')
    write={}
    read={}
    intended=[]
    for i,r in enumerate(port['slots']):
        b=selected[r['write']]
        need(int(task['away'][str(r['write'])])==r['query'] and
             r['period']==period[b] and r['delay']==result['delay'][b] and
             0<=r['position']<period[b] and r['sign'] in (-1,1),'invalid slot')
        x,f,g=map(variable,(3*i,3*i+1,3*i+2))
        write[b,r['position']]=x
        for key,v in [('first',f),('second',g)]:
            t=r[key]+int(result['delay'][b])
            need(onset<=r[key] and t<m['ticks'],'unread pulse')
            read[b,t]=v
        intended.extend([(r['sign'],f),(-r['sign'],g),
                         (-2*r['sign'],mul(x,f)),(2*r['sign'],mul(x,g))])
    need(len(write)==nf==sum(period) and len(read)==2*nf,'slot alias')
    # A receiver may have no desired pulse. Still admit *every* combination
    # of nuisance routes. The bound even allows arbitrary changes per tick.
    state=[ZERO]*len(gates)
    scores=[]
    tail={}
    gains=[0,0]
    nterms=0
    anchors=[]
    for tick in range(m['ticks']):
        drive=[]
        for b in range(K):
            if tick>=onset:
                drive.append(('read',read.get((b,tick),ZERO)))
            elif (b,tick) in write:
                drive.append(('write',write[b,tick]))
            else:
                drive.append(('rest',ZERO))
        nxt=[]
        for b,src,options in gates:
            kind,u=drive[b]
            previous=tuple(state[s] for s in src)
            nxt.append(substitute(options[kind],previous+(u,)))
        state=nxt
        pop=[linear((1,state[i]) for i in group) for group in cells]
        if tick<onset:
            if tick>=onset-max(period)-1:
                tail[tick]=(state,pop)
            continue
        for b,w in enumerate(scales[tick//msize]):
            if w:
                scores.append((int(w),pop[b]))
                gains[int(w>0)]+=abs(int(w))*min(len(cells[b]),sum(max(c,0) for j,c in pop[b]))
                nterms+=int(tick%msize==0)

    # The local state has returned after one circumference. Check all
    # retained spikes, not only explicit storage nodes. No input remains.
    end=onset-1
    frozen=tail[end][0]
    for b,group in enumerate(cells):
        n=period[b]
        need(all(frozen[i]==tail[end-n][0][i] for i in group),('no cycle',b))
        constant=tail[end][1][b]
        need(all(constant==tail[end-j][1][b] for j in range(n)),'phase changes population')
        for j in range(n):
            x=write[b,j]
            keep=[int(banks.ids[i]) for i in group if frozen[i]==x]
            need(len(keep)>0,('lost position',b,j))
            anchors.append((int(result['band'][b]),j,n,int(sites[b]),keep[0]))
        expected=linear((1,write[b,j]) for j in range(n))
        delta=linear([(1,constant),(-1,expected)])
        need(all(k==0 for k,w in delta),'pause reveals ordered history through rate')
    actual=linear(scores)
    wanted=linear(intended)
    need(actual==wanted,('wrong polynomial',len(actual),len(wanted)))
    # Every partial sum is bounded by one sign's total, including bias,
    # regardless of the order of a binary addition tree. First bound the
    # division and product for every term, then all addition errors jointly.
    u=2.**(-24)
    first=sum(gains)*2*u/(1-2*u)
    peak=max(gains[0]+.5,gains[1])
    E=(first+nterms*u*peak)/(1-nterms*u)
    need(E<.5,('ordinary FP32 error bound',E))
    info=dict(independent_bits=nf,formal_variables=3*nf,nonzero_monomials=len(actual),
              held_cells=len(gates),retained=int(proof[0].sum()),counter_terms=nterms,
              positive_bound=gains[1],negative_bound=gains[0],fp32_error=E,
              period_histogram={n:period.count(n) for n in sorted(set(period))},
              period_lcm=math.lcm(*period),distinct_rate_states=math.prod(n+1 for n in period),
              stationary_population=True,min_relay_gaps=result['min_gap'],
              seconds=time.perf_counter()-before)
    with (d/'anchors.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['write','position','period','roi','cell_before_query'])
        w.writerows(anchors)
    (d/'identity.json').write_text(json.dumps(info,indent=2)+'\n')
    print('IDENTITY',d,info,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('panels',type=Path,nargs='+')
    args=ap.parse_args()
    layout=Fabric(args.layout)
    for d in args.panels:
        verify(layout,d)
