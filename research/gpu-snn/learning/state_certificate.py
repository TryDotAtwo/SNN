"""A causal state certificate for the learned remote comparison checkpoints.

No class labels, packets or test observations. Rows of symbolic cases describe
one bank at a time. Independent choices at every other bank are contained in
the current intervals. See state.md for the scope and arithmetic model.
"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from fit import Fabric, UNIT, need
from reduce import unpack, prove


def rn(x):
    return np.asarray(x,dtype='f2').astype('f8')


def direct(gain, level):
    # Bound the documented 1 ulp CUDA log1pf error plus rounding of the
    # reference logarithm, taking the two adjacent float32 steps each way.
    x = np.log1p(np.array(level,dtype='f8')).astype('f4')
    bounds=[]
    for dst in (-np.inf,np.inf):
        edge=x
        for _ in range(2):
            edge=np.nextafter(edge,np.float32(dst))
        bounds.append(rn(np.asarray(gain,dtype='f4')*edge))
    return bounds


def directed(x, sign):
    y=np.asarray(x,dtype='f2')
    wrong = (x-y.astype('f8')) * sign > 0
    return np.where(wrong,np.nextafter(y,np.float16(sign*np.inf)),y).astype('f8')


def transport(a,p,info,cfg,proof):
    owner,bias,theta,scalar,src,dst,coef=cfg
    live,portals,_,_=proof
    m, task = a.m, info['task']
    bank=np.asarray(sorted(map(int,task['signs'])))
    query=np.array([task['away'][str(k)] for k in bank])
    remote={a.site[k]:a.site[j] for k,j in zip(query,bank)}
    routes=info['paths']
    need(len(remote)==len(routes)==len(bank) and not set(bank)&set(query)
         and {r[0]:r[-1] for r in routes}==remote,'not a matching')
    need(len({v for path in routes for v in path})==sum(map(len,routes)),
         'overlapping paths')
    bydest={path[-1]:path for path in routes}
    tx={v:int(np.count_nonzero(live[portals[v]])) for path in routes for v in path[:-1]}
    need(all(n>0 for n in tx.values()),'missing transmitter')
    sites=np.array([a.site[k] for k in bank])
    need(not live[portals[sites]].any(),'bank sends feedback to routing graph')
    used=set(sites)|set(tx)
    need(set(np.unique(owner[live]))==used,'nonlocal residual nodes')
    for v in tx:
        ids=portals[v][live[portals[v]]]
        need(scalar[ids].all() and len(ids)==np.sum(live & (owner==v)) and
             not np.isin(dst[live[src]],ids).any(),'relay outside scalar threshold class')
    gain=rn(p[m['incoming_gain']:m['input_gain']])
    ext=p[m['input_gain']:m['steps']]
    def current(v,z,drive=0.):
        return rn(UNIT*z*gain[v]+drive)
    def weight(v,u):
        return int(p[a.links[v][u]['weight']])
    def spill(v,exempt):
        return sum(weight(v,u)*tx[u] for u in a.links[v] if u in tx and u!=exempt)
    observed=[]
    for band in query:
        path=bydest[remote[a.site[band]]]
        for j,v in enumerate(path[:-1]):
            ids=portals[v][live[portals[v]]]
            pred=path[j-1] if j else None
            noise=spill(v,pred)
            if pred is None:
                quiet=current(v,noise,direct(ext[band],task['low'])[1])
                active=current(v,0,direct(ext[band],task['high'])[0])
            else:
                quiet=current(v,noise)
                active=current(v,weight(v,pred)*tx[pred])
            low=rn(bias[ids].astype('f8')+quiet)
            high=rn(bias[ids].astype('f8')+active)
            need((low<theta[ids]).all() and (high>=theta[ids]).all(),
                 ('relay threshold',v,quiet,active))
            observed.append((float((theta[ids]-low).min()),float((high-theta[ids]).min())))
    low_in,high_in,delays=[],[],[]
    for v in sites:
        path=bydest[v]
        pred=path[-2]
        noise=spill(v,pred)
        pulse=weight(v,pred)*tx[pred]
        low_in.append([0.,current(v,pulse)])
        high_in.append([current(v,noise),current(v,pulse+noise)])
        delays.append(len(path)-1)
    return dict(band=bank,site=sites,lower=np.array(low_in),upper=np.array(high_in),
                delay=np.array(delays),direct=[direct(ext[bank],task[k]) for k in ('low','high')],
                relays=len(tx),min_gap=np.min(observed,axis=0).tolist())


class Banks:
    """Group by the nonzero local operations. Products are signed quarters."""
    def __init__(self, cfg, proof, circuit):
        owner,bias,theta,scalar,src,dst,coef=cfg
        live=proof[0]
        self.sites=circuit['site']
        self.ids=np.concatenate([np.flatnonzero(live & (owner==v)) for v in self.sites])
        self.positions={int(v):i for i,v in enumerate(self.ids)}
        where={v:i for i,v in enumerate(self.sites)}
        self.bank=np.array([where[v] for v in owner[self.ids]])
        self.bias=bias[self.ids].astype('f8')
        self.theta=theta[self.ids].astype('f8')
        self.scalar=scalar[self.ids]
        self.begins=np.flatnonzero(np.r_[True,np.diff(self.bank)!=0])
        self.scalar_indices=np.flatnonzero(self.scalar)
        self.tensor_indices=np.flatnonzero(~self.scalar)
        self.edges=[[] for _ in self.ids]
        for u,v,w in zip(src,dst,coef):
            if v in self.positions and live[u]:
                need(owner[u]==owner[v],'nonlocal tap')
                self.edges[self.positions[v]].append((self.positions[u],float(w)))
        # Reduce the corresponding fragment once for each binary selection
        # of active incoming nonzero edges. For the surviving Tensor rows
        # there are at most two. If a future graph has a wider retained
        # row, use native execution until an enclosure is supplied.
        t=self.tensor_indices
        self.tensor_sources=[]
        self.cuda_sources=[]
        self.mma=[]
        for ids,slots in [(t,self.tensor_sources),(self.scalar_indices,self.cuda_sources)]:
            degree=max(len(self.edges[i]) for i in ids)
            need(degree<=2,('wide residual row',degree))
            for j in range(degree):
                which=[self.edges[i][j] if j<len(self.edges[i]) else (0,0.) for i in ids]
                slots.append((np.array([k for k,w in which]),np.array([w for k,w in which])))
        for code in range(1<<len(self.tensor_sources)):
            terms=[w*((code>>j)&1) for j,(ix,w) in enumerate(self.tensor_sources)]
            b=self.bias[t]
            if len(terms)<2:
                terms+= [np.zeros_like(b)]*(2-len(terms))
            x,y=terms
            pair=[]
            for sign in (-1,1):
                # Contains either sequential order and a single final
                # rounding. A sum of the two products is itself exact.
                f=lambda z:directed(z,sign)
                outcomes=np.stack([f(b+x+y),f(f(b+x)+y),f(f(b+y)+x)])
                pair.append((np.min if sign<0 else np.max)(outcomes,axis=0))
            self.mma.append(pair)
        self.mma=np.asarray(self.mma)

    def zeros(self,rows):
        return np.zeros((rows,len(self.ids)),dtype=bool)

    def step(self,state,minimum,maximum):
        # All signal intervals here bound external + regional together.
        c=self.scalar_indices
        t=self.tensor_indices
        code=np.zeros((len(state),len(t)),dtype=np.int32)
        for j,(ix,w) in enumerate(self.tensor_sources):
            code+=state[:,ix].astype('i4')<<j
        fired=[]
        for side,drive in enumerate((minimum,maximum)):
            v=self.zeros(len(state))
            u=rn(self.bias[c]+drive[:,self.bank[c]])
            for ix,w in self.cuda_sources:
                u=rn(u+state[:,ix]*w)
            v[:,c]=u>=self.theta[c]
            h=self.mma[code,side,np.arange(len(t))]
            v[:,t]=rn(h+drive[:,self.bank[t]])>=self.theta[t]
            fired.append(v)
        difference=np.argwhere(fired[0]!=fired[1])
        if len(difference):
            r,i=difference[0]
            raise ValueError(('interval crosses threshold',int(self.ids[i]),
                              int(self.sites[self.bank[i]]),int(r),int(len(difference))))
        return fired[0]

    def sums(self,state):
        return np.add.reduceat(state,self.begins,axis=1,dtype=np.int32)


def run(layout,d):
    start=time.perf_counter()
    a=Fabric(layout)
    m=a.m
    info=json.loads((d/'fit.json').read_text())
    task=info['task']
    p=np.fromfile(d/'weights.f32le',dtype='<f4')
    cfg=unpack(a,p)
    proof=prove(a,p,cfg)
    result=transport(a,p,info,cfg,proof)
    cells=Banks(cfg,proof,result)
    n=len(cells.sites)
    onset,switch=task['onset'],task['switch']
    half=switch-onset
    need(switch+half==m['ticks'] and 2*half<=onset,'temporal contract')
    # The rows run all choices of first bit and start. Banks can choose
    # DIFFERENT rows because their only common terms are already bounded.
    gap=onset-2*half
    begins=np.repeat(np.arange(gap+1),2)
    bits=np.tile([0,1],gap+1)
    state=cells.zeros(len(bits))
    lo,hi=result['direct']
    for tick in range(onset):
        delta=tick-begins
        writing=(delta>=0)&(delta<2*half)
        level=np.where(writing,np.where(delta<half,bits,1-bits),2)
        drives=[np.stack((lo[side],hi[side],np.zeros(n)))[level] for side in (0,1)]
        state=cells.step(state,*drives)
    zero=np.zeros((len(state),n))
    after=state
    settled=0
    seen=set()
    while True:
        new=cells.step(after,zero,zero)
        if np.array_equal(after,new):
            break
        key=np.packbits(after).tobytes()
        need(key not in seen,'nonstationary under silence')
        seen.add(key)
        after=new
        settled+=1
    need(np.all(after==after[bits]),'stationary state depends on timing')
    anchors=[]
    for i in range(n):
        diff=np.flatnonzero((cells.bank==i)&(after[0]!=after[1]))
        need(len(diff)>0,'lost stored bit')
        j=diff[0]
        anchors.append((int(cells.ids[j]),int(after[0,j]),len(diff)))
    # Include each original end state and the stationary limit. The check
    # below also proves arbitrary silent extensions when the intermediate
    # states are among the ordinary end states.
    s=state
    covered=True
    for _ in range(settled):
        s=cells.step(s,zero,zero)
        for k,row in enumerate(s):
            covered &= bool(np.any(np.all(state[bits==bits[k]]==row,axis=1)))
    need(covered,'uncovered pause extension')
    state=np.repeat(state,3,axis=0)
    mode=np.tile([-1,0,1],len(bits))
    delayed=result['delay'][None,:]
    left,right=task['left'],task['right']
    counts=np.zeros((len(state),2,n),dtype=np.int32)
    for tick in range(onset,m['ticks']):
        phase=tick-delayed
        pulse=(((phase>=onset)&(phase<switch)&(mode[:,None]==1))|
               ((phase>=switch)&(mode[:,None]==0)))
        drives=[np.where(pulse,x[:,1],x[:,0]) for x in (result['lower'],result['upper'])]
        state=cells.step(state,*drives)
        col=tick//m['bin_ticks']
        if col in (left,right):
            counts[:,int(col==right)]+=cells.sums(state)
    counts=counts.reshape(gap+1,2,3,2,n)
    need(np.all(counts==counts[:1]),'time must be retained for the output')
    values=counts[0]
    heads=p[m['readout']:m['bias']].reshape(2,-1,m['regions'])
    need(p[m['bias0']]==0 and p[m['bias1']]==-.5,'tie convention')
    remaining=heads.copy()
    remaining[1,left,cells.sites]=0
    remaining[1,right,cells.sites]=0
    need(not np.any(remaining),'nonlocal readout term')
    sizes=np.asarray([a.r[v]['cells'] for v in cells.sites])
    signs=np.array([task['signs'][str(k)] for k in result['band']])
    hh=heads[1,[left,right]][:,cells.sites]
    need(np.array_equal(8*hh,np.array([-1,1])[:,None]*signs*sizes),
         'unexpected readout coefficient')
    contributions=(values[:,:,1]-values[:,:,0])*signs
    ideal=np.array([[0,-1,1],[0,1,-1]])[:,:,None]*signs*m['bin_ticks']
    need(np.array_equal(contributions,ideal),'truth table does not match')
    # FP32 envelope, including division, multiplication, accumulation
    # and comparison to the half-unit bias threshold.
    u=2.**(-24)
    r=(2*n+3)*u
    bound=float((np.max(values,axis=(0,1)).sum()/m['bin_ticks']+.5)*r/(1-r))
    need(0<=bound<.5,'cannot guarantee decision after FP32 reduction')
    support=proof[0]
    out=dict(width=n,arcs=result['relays'],retained=int(support.sum()),
             bank_cells=len(cells.ids),active_banks=n,
             write_starts=gap+1,settle_silence=settled,arbitrary_longer_pause=covered,
             memory_bits=n,min_relay_gaps=result['min_gap'],
             min_distinct=min(j[2] for j in anchors),max_distinct=max(j[2] for j in anchors),
             cases_per_bank=int(np.prod(counts.shape[:3])),roundoff_bound=bound,
             elapsed_s=time.perf_counter()-start)
    with (d/'states.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['band','key','roi','anchor','zero','carriers','bit','request','early_count','late_count'])
        for i,band in enumerate(result['band']):
            for bit in range(2):
                for q in (-1,0,1):
                    w.writerow([band,task['away'][str(band)],cells.sites[i],*anchors[i],
                                bit,q,*values[bit,q+1,:,i]])
    (d/'state.json').write_text(json.dumps(out,indent=2)+'\n')
    print('CERTIFIED',d,out,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('layout',type=Path)
    cli.add_argument('checkpoints',nargs='+',type=Path)
    a=cli.parse_args()
    for d in a.checkpoints:
        run(a.layout,d)
