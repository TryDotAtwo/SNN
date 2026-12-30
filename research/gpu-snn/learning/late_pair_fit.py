"""Compile arbitrary late pair selection into the existing hybrid graph."""
import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fit import (Fabric, W, I, MIN_GAIN, MAX_GAIN, UNIT, LOW_BIAS, compile_weights,
                 offset, gate_bias, half, need)


def components(a):
    src,dst = zip(*((u,v) for v,links in a.links.items() for u in links))
    g = coo_matrix((np.ones(len(src)),(src,dst)),shape=(len(a.r),)*2)
    n,labels = connected_components(g,directed=True,connection='weak')
    return [[k for k,v in a.site.items() if labels[v]==j] for j in range(n)]


def allocate(a,split):
    # Balanced bipartite assignment attains sum floor(m_c^2/4) on the split.
    # Freeze the very same physical input mapping for the connected graph.
    m=a.m
    groups=components(split)
    left,right=[],[]
    for g in groups:
        na=(len(g)+int(len(left)<len(right)))//2
        left.extend(g[:na])
        right.extend(g[na:])
    need(a.site==split.site and len(left)==len(right),'equal-sized independent roles')
    ticks,block=m['ticks'],m['bin_ticks']
    need(ticks%(5*block)==0,'five equal whole-bin windows')
    phase=ticks//5
    # Four geometrically spaced currents. ln(1+level) doubles over each
    # step. Use the full byte for the command phase.
    levels=[2**(2**i)-1 for i in range(4)]
    low,high,mid,probe=levels
    need(probe==np.iinfo(np.uint8).max,'byte range')
    return dict(ticks=ticks,bands=m['bands'],first=0,second=phase,ask=2*phase,
                middle=3*phase,last=4*phase,low=low,high=high,
                probe=probe,half_probe=mid,a=left,b=right)


def compile_pair(a,fmt,out):
    m=a.m
    b=m['bin_ticks']
    ticks=m['ticks']
    # Use the initial synthesis to place the common feedback primitives.
    # All physical edge weights are one. No contacts are removed.
    task=dict(low=fmt['low'],high=fmt['probe'],signs={k:1 for k in a.site},
              stable={k:fmt['second'] for k in a.site},
              left=fmt['middle']//b-1,right=ticks//b-1,away={})
    p,_=compile_weights(a,task,([],{}, {},{}))
    p[m['readout']:m['theta']]=0
    A={a.site[k]:k for k in fmt['a']}
    B={a.site[k]:s for k,s in zip(fmt['b'],fmt['signs'])}
    relays=set(a.r)-set(A)-set(B)
    # Each idle non-port region emits a single spike precisely when it
    # received any one of its neighbours' previous publications.
    for v in relays:
        p[m['incoming_gain']+v]=MAX_GAIN
        p[a.pairs[v][0]['first_bias']]=gate_bias(0,MAX_GAIN*UNIT)
    # Reserve one quarter of the writable current range for broadcasts.
    # This accommodates a whole unweighted row of at most 34 neighbours
    # after choosing the receive gain against the actual degree.
    top=I*(1-1/4)
    levels=(fmt['low'],fmt['high'],fmt['half_probe'],fmt['probe'])
    rows=[]
    for k,v in a.site.items():
        t=a.tiles[v]
        pairs=a.pairs[v]
        p[m['input_gain']+k]=top/np.log1p(fmt['probe'])
        lo,hi,probe,full=[half(float(p[m['input_gain']+k])*np.log1p(z)) for z in levels]
        degree=len(a.links[v])
        cap=min(MAX_GAIN,(I-top)/(max(1,degree)*UNIT))
        g=MAX_GAIN if MAX_GAIN<=cap else half(cap)
        while half(g*degree*UNIT+full)>I:
            g=float(np.nextafter(np.float16(g),np.float16(0.)))
        need(MIN_GAIN<=g<=MAX_GAIN,'drive budget')
        p[m['incoming_gain']+v]=g
        spill=half(g*degree*UNIT)
        need(0<lo<hi<probe<full and spill<probe,'level order')
        def bias(slot,r,c,x):
            p[t[slot]['first_bias']+offset(r,c)]=x
        def weight(slot,r,col,x):
            p[t[slot]['first_weight']+16*r+col]=x
        for r,c,voltage in ((8,0,gate_bias(0,lo)),(9,1,gate_bias(lo,hi))):
            bias(0,r,c,voltage)
            p[pairs[1]['first_bias']+offset(r,c)-m['pair_cells']]=voltage
        if v in A:
            # Copy the locked bit into column 0 of a Tensor fragment read
            # by portal lane zero. Its second tap is the following tile.
            wire=gate_bias(I,W)
            bias(2,8,1,wire)
            weight(2,8,9,W)
            bias(1,0,0,wire)
            weight(1,0,9,W)
            q=pairs[0]
            need(q['first_cell']==a.r[v]['portal_cell'] and
                 q['input_cell1']==t[1]['first_cell'],'portal tap')
            p[q['first_weight']+m['lanes']]=W
            p[q['first_bias']]=gate_bias(hi+spill,full,W)
        else:
            # The same two comparisons as before, now conditional on the
            # presence of at least one broadcast at the intermediate level.
            quiet=probe
            active=half(probe+g*UNIT)
            bias(1,0,0,gate_bias(quiet,active))
            for r in (2,3):
                bias(0,r,1,gate_bias(quiet,active,I))
            base=m['readout']+m['width']
            scale=B[v]*a.r[v]['cells']/8
            for end,value in ((fmt['middle'],1),(fmt['last'],-2),(ticks,1)):
                p[base+(end//b-1)*m['regions']+v]=scale*value
        rows.append(dict(band=k,roi=v,gain=g,degree=degree,upper=spill))

    # The selected sender emits continuously for a one. The OR recurrence
    # therefore grows by one directed edge per tick. No port can relay
    # somebody else's bit. Bound the earliest selected read window.
    reachable={}
    recipients=relays|set(B)
    for u,k in A.items():
        dist,q={u:0},deque([u])
        while q:
            x=q.popleft()
            for v in a.out[x]:
                if v in dist or v not in recipients:
                    continue
                dist[v]=dist[x]+1
                if v in relays:
                    q.append(v)
        reachable[k]={port:dist[a.site[port]] for port in fmt['b'] if a.site[port] in dist}
    groups=components(a)
    ceiling=sum(len(g)**2//4 for g in groups)
    distances=[x for row in reachable.values() for x in row.values()]
    need(max(distances,default=0)<=fmt['last']-b-fmt['ask']-1,'delivery too late')
    info=dict(capacities=list(map(len,groups)),roles_a=list(map(len,
              [[k for k in g if k in fmt['a']] for g in groups])),
              max_pairs=ceiling,pairs=len(A)*len(B),reachable=len(distances),
              maximum_delay=max(distances,default=0),paths=reachable,regions=rows)
    out.mkdir(exist_ok=True,parents=True)
    p.tofile(out/'weights.f32le')
    (out/'fit.json').write_text(json.dumps(info,indent=2)+'\n')
    print('PAIR',out, {k:v for k,v in info.items() if k not in ('regions','paths')},flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('relation',type=Path)
    args=ap.parse_args()
    x,y=Fabric(Path('connected')),Fabric(Path('partitioned'))
    fmt=allocate(x,y)
    signs=json.loads(args.relation.read_text())['task']['signs']
    need(len(signs)==len(fmt['b']),'number of learned orientations')
    fmt['signs']=[int(signs[str(k)]) for k in sorted(map(int,signs))]
    args.folder.mkdir(exist_ok=True,parents=True)
    (args.folder/'format.json').write_text(json.dumps(fmt,indent=2)+'\n')
    compile_pair(x,fmt,args.folder/'connected')
    compile_pair(y,fmt,args.folder/'partitioned')
