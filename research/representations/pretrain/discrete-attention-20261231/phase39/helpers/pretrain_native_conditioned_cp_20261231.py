"""CP-only exact tied cell edit, no selected fit / known arithmetic."""
from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
from time import perf_counter
import hashlib,json
from learned_native_fst import Native,Reader,ABC,AI,PP,PAIR_WIDTH,pair_views,N
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_conditioned_observation_20261231 as O
import pretrain_native_conditioned_batch_20261231 as B
import pretrain_native_regular_cp_20261231 as CP

def uint(i):
    a=bytearray()
    while i>=128:a.append((i&127)|128);i>>=7
    a.append(i);return bytes(a)

def edit_cell(w,s,u,v):
    r=Reader(w);assert r.get(4)==b'NFTR'
    for i in range(3):r.field()
    r.get(2);prefix=w[:r.i];inner=r.field();assert r.i==len(w)
    q=Reader(inner);assert q.get(4)==b'NFM1'
    k=q.get(1).decode();o,g=q.get(2)
    Q=tuple(q.u() for _ in range(N));n=q.u();K=n if k=='M' else 1
    b=max(1,(K*(N+1)-1).bit_length());size=(b+7)//8;layout=q.get(1)[0];head=inner[:q.i]
    if layout==0:
        pay=inner[q.i:];bits=int.from_bytes(pay,'little');j=b*(s*N*N+u)
        bits=(bits&~(((1<<b)-1)<<j))|(v<<j);inner1=head+bits.to_bytes(len(pay),'little')
    elif layout==1:
        out=bytearray(head)
        for i in range(n):
            D={}
            for _ in range(q.u()):
                u0=int.from_bytes(q.get(PAIR_WIDTH),'little');v0=int.from_bytes(q.get(size),'little');D[u0]=v0
            if i==s:
                if v==N:D.pop(u,None)
                else:D[u]=v
            out+=uint(len(D))
            for j,z in sorted(D.items()):out+=j.to_bytes(PAIR_WIDTH,'little')+z.to_bytes(size,'little')
        assert q.i==len(inner);inner1=bytes(out)
    else:raise ValueError('layout')
    return prefix+uint(len(inner1))+inner1,layout

def schedule(native,a,b):
    U=pair_views(a,b,native.orientation);seen=set();tail=[];all0=[];s=0
    for u in U:
        all0.append((s,u));s=native.cell(s,u)[0]
    while s not in seen:
        seen.add(s);tail.append(s);all0.append((s,PP));s=native.cell(s,PP)[0]
    return tuple(tail),tuple(all0)

def value(X,obs,bits):
    q=F(1,1<<bits)
    if not X['Z'] or any(not x for x in X['event']):return F(0)
    for z,n in zip(X['event'],obs.count):q*=(z/X['Z'])**n
    return q
def run(path):
    t=perf_counter();w=path.read_bytes()
    assert len(w)==226 and hashlib.sha256(w).hexdigest()==CP.CP_SHA
    native=Native.load(w);pair=((b'0',b'1'),(b'0',b'2'))
    tail,_=schedule(native,*pair[0]);s=min(tail);u=PP;old=native.cells[s][u];d,y=divmod(old,N+1);new=d*(N+1)+(y+1)%(N+1)
    w1,layout=edit_cell(w,s,u,new);cand=Native.load(w1)
    changes=[(i,j,a,b) for i,(x,y0) in enumerate(zip(native.cells,cand.cells)) for j,(a,b) in enumerate(zip(x,y0)) if a!=b]
    assert changes==[(s,u,old,new)] and cand.noise==native.noise and cand.q==native.q and cand.orientation==native.orientation
    D=C.decimals();D0=D.reverse() if native.orientation&4 else D
    probes=(b'0',b'00',b'0.1');events=tuple((x[::-1] if native.orientation&4 else x,True,1) for x in probes)
    groups=[];meta=[];partial=[]
    for a,b in pair:
        S=[CP.source(q,a,b)[0] for q in (native,cand)];schedules=[schedule(q,a,b) for q in (native,cand)]
        assert schedules[0]==schedules[1]
        T=perf_counter();f=B.ExactGroup(S,D0,events,mode='factorized');g=B.ExactGroup(S,D0,events,mode='combined');h=B.ExactGroup(S,D0,events)
        for k,q in enumerate((native,cand)):
            G,_=C.product(S[k],D0);Z=C.Direct(G).Z
            r=tuple(q.likelihood(a,b,x[::-1] if native.orientation&4 else x) for x,c in h.O.ev)
            assert (Z,r)==(h.results[k]['Z'],h.results[k]['event'])
            assert all(X.results[k]['buckets']==h.results[k]['buckets'] for X in (f,g))
        P=O.UnionProduct(S,D0,h.O);X=P.instance(1);r=B.partial_group(X,P.colors,h.O,1+max(map(len,probes)))
        Q=B.ResidualBound(h.O,r);upper=B.residual_upper([Q],0)
        assert B.compare_scores(upper,B.power_terms(tuple((v/h.results[1]['Z'],n) for v,n in zip(h.results[1]['event'],h.O.count))))['order'] in (0,1)
        partial.append(Q);groups.append(h)
        meta.append(dict(tied_cell_visited=(s,u) in schedules[0][1],tail=schedules[0][0],
                         result=tuple(dict(Z=X['Z'],event=X['event'],buckets_mass_sum=sum(X['buckets'].values(),F(0))) for X in h.results),
                         factorized_core=f.meta['actual_core_ops'],combined_core=g.meta['actual_core_ops'],auto_core=h.meta['actual_core_ops'],auto_method=h.meta['chosen'],
                         factorized_seconds=f.meta['seconds'],combined_seconds=g.meta['seconds'],auto_seconds=h.meta['seconds'],all_controls_seconds=perf_counter()-T,
                         auto_resources=h.meta,partial={k:v for k,v in r.items() if k not in ('lower_buckets','possible_colors','future_colors')},
                         residual_upper=upper,known_all_observed_numerators=not any(c[0]>=0 for c in r.get('future_colors',()))))
    alpha=B.score_terms(groups,0,8*len(w));beta=B.score_terms(groups,1,8*len(w1));order=B.compare_scores(beta,alpha)
    # Ordinary exact law ratios, common acceptance counted once per
    # independent observation. Diagnostic score is NOT a training objective.
    a=b=F(1)
    for G in groups:a*=value(G.results[0],G.O,0);b*=value(G.results[1],G.O,0)
    ratio=b/a*F(2)**(-8*(len(w1)-len(w)));assert order['order']==(ratio>1)-(ratio<1)
    q=B.prune_against(alpha,partial,8*len(w1))
    # Do not display enormous score-factor list or install candidate.
    return CP.fmt(dict(frozen_bytes=len(w),frozen_sha=CP.CP_SHA,edit_bytes=len(w1),edit_sha=hashlib.sha256(w1).hexdigest(),
                       actual_cell_edit=(s,u,old,new),layout=layout,unchanged_topology=True,contexts=meta,
                       exact_priced_ratio=ratio,comparison=order,partial_strict_prune=q['pruned'],partial_comparison=q.get('comparison'),
                       conditional_format_only_no_fit=True,seconds=perf_counter()-t))
if __name__=='__main__':print(json.dumps(run(Path('learned_native_fst.bin'))))
