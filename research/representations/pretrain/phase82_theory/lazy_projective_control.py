"""ONE source-only extension of prior seven-capture graph: private
birth with zero-care branch and independent history factors, shared
latent type/aliases, actual mixture control and complete STOP."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
from time import perf_counter
import json
from latent_symbolic_decision import Arena
from latent_symbolic_factor import Table
from latent_symbolic_filter import scalar
from latent_projective_graph import Graph,Effect,table_wire
from latent_projective_filter import Filter as Eager
from latent_capture_factor import Work,STOP,uv
from lazy_projective_score import Filter,Ledger,load_state
from parameter_map_dispatch import solve
from parameter_map_ve import inspect
from latent_symbolic_mdl import maximize
from edge_interface_kernel import qrow,readqrow
from latent_symbolic_factor import Decode
N=7
def option_rows(i):
    V=[]
    for d in(0,1):
        row=[F(1,3)if not d else F(2,3)]+[F(1,2)if not d else F(2,3)if z==x else F(1,3)for z,x in product((0,1),repeat=2)]
        if i==0:row.append(F(0)if not d else F(2,3))
        if i==1:row.append(F(1,3)if not d else F(2,3))
        V.append(tuple(row))
    return tuple(V)
OPTIONS=tuple(option_rows(i)for i in range(N))
def param(A,i,j,complement=False):
    return A.leaf(i,tuple(1-v[j]if complement else v[j]for v in OPTIONS[i]))
def pri(A,W):
    f=Table((1,),(((0,),A.const(F(1,2))),((1,),A.const(F(1,2)))))
    return Graph.create(A,{1:1},(f,),A.one,W)
def provider(h,ctrl,R,selected):
    A=R.A;t=len(h);private=N+10;first,last,release,alias=2,N+1,4,N+2
    def emits(y):return selected is None or selected==y
    if t==0:
        # Persistent independent private capture; first observed s
        # impossible on group0=0. Its bit depends on group1.
        for y,b in ((ord('s'),False),(ord('t'),True)):
            if not emits(y):continue
            p=param(A,0,5,b);T=Table.make(A,(private,),{(x,):A.mul(p,param(A,1,5,bool(x)))for x in(0,1)})
            yield Effect(y,0,T,(private,))
    elif 1<=t<=2*N:
        i=(t-1)//2
        if t%2:
            for y,b in ((ord('b'),False),(ord('c'),True)):
                if emits(y):yield Effect(y,ctrl,scalar(A,param(A,i,0,b)))
        elif emits(ord('a')):
            k=i+2;T=Table((1,k),tuple(((z,x),param(A,i,1+2*z+x))for z,x in product((0,1),repeat=2)))
            yield Effect(ord('a'),ctrl,T,(k,))
    elif t==2*N+1 and emits(ord('r')):
        for q in(0,1):
            yield Effect(ord('r'),q,scalar(A,A.const(F(1,2))),(),(1,release),(),((alias,first),))
    elif t in(2*N+2,2*N+3):
        s=tuple(sorted((first,alias)if t==2*N+2 else (last if ctrl==0 else first+1,alias)))
        for y in(ord('x'),ord('y')):
            if not emits(y):continue
            D={x:A.one for x in product((0,1),repeat=2)if(x[0]==x[1])==(y==ord('x'))}
            yield Effect(y,ctrl,Table.make(A,s,D))
    elif t==2*N+4:
        for y,x in((ord('p'),0),(ord('q'),1)):
            if emits(y):yield Effect(y,ctrl,Table((private,),(((x,),A.one),)))
    elif t>2*N+4 and emits(STOP):yield Effect(STOP,ctrl,scalar(A,A.one))
def eager_price(A,F0,E):
    # Matched actual logical shared arena+raw prefix+controller+score
    # roots and graph state, includes eagerly kept W/Z.
    R=list(E);R.extend(i for t in F0.T for i in t.graph.roots());b,at,n=A.arena_wire(R);w=bytearray(b'LES1'+bytes([0,int(F0.done)])+uv(len(F0.h))+F0.h+b+uv(len(E)))
    for i,k in sorted(E.items()):w+=uv(at[i])+uv(k)
    w+=uv(len(F0.T))
    for t in F0.T:
        G=t.graph;c=uv(t.ctrl);w+=uv(len(c))+c+uv(at[G.W])+uv(at[G.Z])+uv(len(G.live))
        for v,p in sorted(G.live.items()):w+=uv(v)+uv(p)
        w+=uv(len(G.C))
        for c in G.C:
            w+=uv(at[c.norm])+uv(len(c.factors))
            for q in c.factors:w+=table_wire(q,at)
    return len(w)
def transfer(A,root,B,cache):
    V=A.reachable((root,))
    for i in V:
        if i in cache:continue
        g,x=A.N[i];cache[i]=B.const(x)if g==A.n else B.node(g,tuple(cache[j]for j in x))
    return cache[root]
def scope(A,r):return tuple(sorted({A.head(i)for i in A.reachable((r,))if A.head(i)<A.n}))
def run():
    t0=perf_counter();raw=b's'+b'ba'*N+b'rxxp';obs=tuple(raw)+(STOP,)
    A=Arena((2,)*N);Q=Work();E=Eager(A,0,pri(A,Q),provider,Q);er=[];ez=[];eprice=[];old=A.one;ec=Counter()
    for y in obs:
        z=E.observe(y)
        # Strong eager comparator: compute correct ratio and care-fill
        # impossible prefix (no gratuitous old mask). Full J/Z already
        # materialized by existing actual engine.
        q=A.care_fill(A.div(z,old),A.div(old,old));er.append(q);ez.append(z);ec[q]+=1;old=z;eprice.append(eager_price(A,E,ec))
    eager=dict(arena=A.report(),work=Q.report(),peak_state_wire=max(eprice),final_state_wire=eprice[-1],event_scopes=tuple(scope(A,r)for r in er))
    B=Arena((2,)*N);W=Work();L=Ledger();F0=Filter(B,0,pri(B,W),provider,strip=True,projective=True,work=W,ledger=L,trace=True);lr=[];price=[];snap=None;snapidx=None
    for j,y in enumerate(obs):
        lr.append(F0.observe(y));w=F0.wire();price.append(len(w))
        if y==ord('r'):snap=w;snapidx=j
    lazy=dict(report=F0.report(),peak_state_wire=max(price),final_state_wire=price[-1],event_scopes=tuple(scope(B,r)for r in lr),
              scopes=tuple(meta.get('scope')for r,meta in F0.steps))
    # Audit exact all prefix masses in separate arena, AFTER both
    # route ledgers captured. No global products in production lazy route.
    C=Arena((2,)*N);Ca={};Cb={};z=C.one;checks=0
    for q,r in zip(ez,lr):
        z=C.mul(z,transfer(B,r,C,Cb));assert z==transfer(A,q,C,Ca);checks+=1
    # Restore one actual live multi-term state and continue from same
    # observed prefix, without materializing full global likelihood.
    H=load_state(snap,provider,projective=True);assert H.wire()==snap;checks+=1
    for y,r in zip(obs[snapidx+1:],lr[snapidx+1:]):
        q=H.observe(y);D=Arena((2,)*N);assert transfer(H.A,q,D,{})==transfer(B,r,D,{});checks+=1
    assert H.done
    # Unstripped generic fallback can recover original prefix mass
    # (provider may depend on absolute event mass); same first step,
    # no duplicate full trajectory.
    D=Arena((2,)*N);DW=Work();F1=Filter(D,0,pri(D,DW),provider,strip=False,work=DW)
    q=F1.observe(obs[0]);assert F1.state_mass()==F1.full_mass()==q;checks+=1
    # Actual grouped coefficient row code over same operation tables.
    # Each group option includes scalar rate and 4 conditional table
    # entries; provider structure fixed, full row bytes priced.
    opts=OPTIONS
    fees=tuple(tuple(len(qrow(v))for v in R)for R in opts);header=b'LPC1'+uv(N)
    # Original full likelihood ADD is already present as ez[-1],
    # strongest direct paid argmax; lazy uses only local factors.
    direct=maximize(A,ez[-1],fees,len(header))
    sel=solve(B,F0.event_roots(),fees,len(header))['result']
    assert sel['certified']and direct['certified']and sel['assignment']==direct['assignment']and sel['fee_bytes']==direct['fee_bytes'];checks+=1
    m=F(1)
    for n,k in sel['powers']:m*=F(n)**k
    cp=header+b''.join(qrow(opts[i][v])for i,v in enumerate(sel['assignment']))
    assert m==direct['mass'] and len(cp)==sel['fee_bytes'];checks+=1
    D=Decode(cp,4);assert D.u()==N and tuple(readqrow(D,len(opts[i][v]))for i,v in enumerate(sel['assignment']))==tuple(opts[i][v]for i,v in enumerate(sel['assignment']))and D.i==len(cp);checks+=1
    # Local valid-care group0 deleted for final private read, group1
    # remains because incompatible positive-care cofactor values.
    private_idx=len(obs)-2;private_scope=lazy['scopes'][private_idx]
    assert private_scope['inclusion_minimal'] and 0 in private_scope['removed'] and tuple(lazy['event_scopes'][private_idx])==(1,);checks+=1
    assert F0.care.allowed[0]==(1,) and lazy['event_scopes']==eager['event_scopes'];checks+=1
    print(json.dumps(dict(checks=checks,parameter_groups=N,domain_assignments=2**N,raw_observed_bytes=len(raw),observed_stop=True,
       eager=eager,lazy=lazy,prefix_audit=C.report(),live_snapshot_bytes=len(snap),restore_report=H.report(),
       raw_score=str(m),selected_cp_bytes=len(cp),direct=dict(assignment=direct['assignment'],fee_bytes=direct['fee_bytes'],dp_nodes=direct['dp_nodes']),
       local_map=sel,seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
