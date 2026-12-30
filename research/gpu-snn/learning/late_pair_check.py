"""Check communication and local states for arbitrary data under the late-pair format."""
import argparse
import csv
import json
from pathlib import Path
from collections import deque

import numpy as np
from fit import Fabric, UNIT, need
from reduce import unpack, prove
from state_certificate import Banks, direct, rn
from late_pair_fit import components


def delivery(a, cfg, proof, p, fmt):
    m=a.m
    owner,bias,theta,scalar,src,dst,w=cfg
    live,ports,_,_=proof
    a_ids=[a.site[k] for k in fmt['a']]
    b_ids=[a.site[k] for k in fmt['b']]
    sites=np.asarray(a_ids+b_ids)
    external=set(sites)
    relay=set(a.r)-external
    need(np.all(p[m['edges']:]==1),'not a unit overlay')
    need(not live[ports[b_ids]].any(),'second bank could emit')
    need(np.all(live[ports[a_ids]].sum(1)==1) and live[ports[a_ids,0]].all(),
         'first bank extra emitters')
    route_ids=ports[list(relay),0]
    need(live[route_ids].all() and np.sum(live & ~np.isin(owner,sites))==len(relay),
         'not exactly one possible emitter at a relay')
    need(not np.isin(dst[live[src]],route_ids).any(),'relay local feedback')
    gains=rn(p[m['incoming_gain']:m['input_gain']])
    need((rn(bias[route_ids])<theta[route_ids]).all() and
         np.all(rn(rn(bias[route_ids])+rn(UNIT*gains[owner[route_ids]]))>=theta[route_ids]),
         'OR threshold')
    reachable=np.full((len(a_ids),len(b_ids)),-1,dtype=int)
    for i,u in enumerate(a_ids):
        dist={u:0}
        q=deque([u])
        while q:
            x=q.popleft()
            for v in a.out[x]:
                if v not in dist:
                    dist[v]=dist[x]+1
                    if v in relay:
                        q.append(v)
        reachable[i]=[dist.get(v,-1) for v in b_ids]
    return sites,reachable,gains[sites]

def transfers(layout, root):
    a=Fabric(layout)
    m=a.m
    name=layout.name
    fmt=json.loads((root/'format.json').read_text())
    p=np.fromfile(root/name/'weights.f32le',dtype='<f4')
    cfg=unpack(a,p)
    proof=prove(a,p,cfg)
    sites,dist,inc=delivery(a,cfg,proof,p,fmt)
    banks=Banks(cfg,proof,{'site':sites})
    na,nb=len(fmt['a']),len(fmt['b'])
    ask,middle,last=fmt['ask'],fmt['middle'],fmt['last']
    gain=p[m['input_gain']:m['steps']][fmt['a']+fmt['b']]
    duration=m['bin_ticks']
    need(dist.max()<=middle-ask,'reach the selected bank before probe')
    # The local transfer functions need only eight cases. The first bank
    # varies a bit and its own lookup flag. The second bank also sees
    # whether the selected bit arrived. The Cartesian product need not be
    # materialized because all other influence is enclosed independently.
    cases=np.arange(8)[:,None]
    bit=cases%2
    choose=(cases//2)%2
    heard=cases//4
    source=(np.arange(len(sites))<na)[None,:]
    target=~source
    states=banks.zeros(len(cases))
    current={k:direct(gain,fmt[k]) for k in ('low','high','half_probe','probe')}
    degree=np.array([len(a.links[v]) for v in sites])
    tx=[banks.positions[int(a.r[v]['portal_cell'])] for v in sites[:na]]
    bins=np.zeros((len(cases),m['ticks']//duration,len(sites)),dtype=np.int32)
    for t in range(m['ticks']):
        values=[]
        for side in (0,1):
            ext=np.zeros((len(cases),len(sites)))
            if t<ask:
                first=t<fmt['second']
                ext=np.where(source==first,np.where(bit,current['high'][side],current['low'][side]),0.)
                received=0
            else:
                ext=np.where(choose & source,current['probe'][side],0.)
                if t>=middle:
                    ext=np.where(choose & target,current['half_probe' if t<last else 'probe'][side],ext)
                # Before the probe and on all A sites bound every possible
                # pulse. At a B site a reachable one means >=1 per tick.
                if side==0:
                    received=np.where(target & (t>=middle),heard,0)
                else:
                    received=np.where(target & (t>=middle) & (heard==0),0,degree)
            values.append(rn(ext+inc*received*UNIT))
        states=banks.step(states,*values)
        expected=np.broadcast_to((t>=ask) & (choose==1) & (bit==1),(len(cases),na))
        need(np.array_equal(states[:,tx],expected),('wrong transmission',t))
        bins[:,t//duration,:]+=banks.sums(states)
    return a,p,fmt,proof,banks,sites,dist,bins,bit,choose,heard


def check(layout, root):
    a,p,fmt,proof,banks,sites,dist,bins,bit,choose,heard=transfers(layout,root)
    m,name=a.m,layout.name
    duration=m['bin_ticks']
    na,nb=len(fmt['a']),len(fmt['b'])
    heads=p[m['readout']:m['bias']].reshape(2,-1,m['regions'])
    active=heads[1][:,sites[na:]].copy()
    rem=heads.copy()
    rem[1,:,sites[na:]]=0
    need(not rem.any() and not p[m['bias']:m['theta']].any(),'unexpected external decoding')
    scale=8*active.astype('f8')/np.array([a.r[v]['cells'] for v in sites[na:]])
    need((scale==scale.astype(int)).all(),'nonintegral scales')
    exact=bins[:,:,na:]*scale.astype(int)
    desired=choose*(2*(bit^heard)-1)*np.array(fmt['signs'])
    need(np.array_equal(exact.sum(axis=1),desired*duration),'incorrect local contribution')
    u=2.**(-24)
    r=(np.count_nonzero(scale)+2)*u
    error=float(np.max(abs(exact),axis=0).sum()/duration*r/(1-r))
    need(error<1,'margin')
    groups=components(a)
    sizes=list(map(len,groups))
    maximum=sum(x*x//4 for x in sizes)
    need(maximum==int((dist>=0).sum()),'attainability')
    facts=dict(bank_cells=len(banks.ids),retained=int(proof[0].sum()),
               inputs=sizes,ceiling=maximum,delay=int(dist.max()),bound=error)
    for backend in ('clock','async'):
        file=root/(name+'-'+backend)/'predictions.csv'
        if not file.exists():
            continue
        with file.open() as f:
            rows=list(csv.DictReader(f))
        hits=np.asarray([int(v['pred'])==int(v['true']) for v in rows]).reshape(na,nb,4)
        match=hits.all(2)
        classes=np.array([int(v['pred']) for v in rows])
        margin=np.array([float(v['margin']) for v in rows])
        expected=((np.arange(4)%2)[None,None,:] ^
                  ((np.arange(4)//2)[None,None,:]*(dist>=0)[:,:,None]) ^
                  (np.array(fmt['signs'])<0)[None,:,None]).ravel()
        facts[backend]=dict(unexpected=int((classes!=expected).sum()),
            max_logit_error=float(abs(margin-(2*expected-1)).max()),
            misclassified_pairs=int((match!=(dist>=0)).sum()),
            per_distance={int(k):[int(match[dist==k].sum()),int((dist==k).sum())]
                          for k in np.unique(dist)})
    (root/name/'guarantee.json').write_text(json.dumps(facts,indent=2)+'\n')
    print('GUARANTEE',name,facts,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    args=ap.parse_args()
    for label in ('connected','partitioned'):
        check(Path(label),args.root)
