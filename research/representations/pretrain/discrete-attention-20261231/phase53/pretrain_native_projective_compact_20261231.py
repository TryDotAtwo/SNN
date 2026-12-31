"""Portable resource-preserving type quotient and actual code pricing.
Exact representative DP at fixed class order/memory, optional structural
read-liveness trim (not global joint representative/trim optimizer)."""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import hashlib
import pretrain_native_recursive_program_20261231 as R
import pretrain_native_causal_recursive_20261231 as G
import pretrain_native_rational_relative_20261231 as Q
import pretrain_native_relative_kernel_20261231 as W
import pretrain_native_projective_type_20261231 as P

def rule_cost(r):
    return len(W.uint(r.out))+len(R.rational(r.probability))+len(R.rational(r.toll))+len(W.uint(len(r.children)))+sum(len(W.uint(i)) for i in r.children)+len(W.uint(len(r.template)))+sum(
        (1+len(W.uint(len(x)))+len(x)) if isinstance(x,bytes) else (1+len(W.uint(x))) for x in r.template)
def option(C,i,P0):
    V=P.row_groups(C,i,P0);rows=[[] for _ in C.P];rules=[]
    for (ch,T,c),w in sorted(V.items(),key=lambda kv:P.signature_key(kv[0])):
        r=R.Rule(P0[i],w[0],ch,T,c);rules.append(r)
        for g,x in enumerate(w):rows[g].append(x)
    z=sum(rule_cost(r) for r in rules);x=sum(len(R.rational(p)) for row in rows[1:] for p in row)+len(W.uint(C.queries[i]))
    return dict(rep=i,rules=tuple(rules),prototypes=tuple(map(tuple,rows)),query=C.queries[i],grammar=z,extra=x)

def rootmap(C,P0):
    m=tuple((i,P0[i]) for i in C.roots);roots=tuple(dict.fromkeys(j for i,j in m));return m,roots
def wrapper(M,m):
    if all(i==j for i,j in m) and tuple(i for i,j in m)==M.roots:return b''
    return b'TQM1'+hashlib.sha256(G.pack(M)).digest()+W.uint(len(m))+b''.join(W.uint(i)+W.uint(j) for i,j in m)
def load_wrapper(M,w):
    if not w:return tuple((i,i) for i in M.roots)
    r=W.Reader(w)
    if r.get(4)!=b'TQM1' or r.get(32)!=hashlib.sha256(G.pack(M)).digest():raise ValueError('root map binding')
    m=tuple((r.u(),r.u()) for _ in range(r.u()))
    if r.i!=len(w) or len(set(i for i,j in m))!=len(m) or tuple(dict.fromkeys(j for i,j in m))!=M.roots or wrapper(M,m)!=w:raise ValueError('root map')
    return m

def fixed_representatives(C,P0,max_dp_records=None):
    t=perf_counter();G0=P.classes(P0);options=tuple(tuple(option(C,i,P0) for i in I) for I in G0)
    if max_dp_records is not None and (type(max_dp_records)is not int or max_dp_records<0):raise ValueError('representative cap')
    n=len(G0);m,roots=rootmap(C,P0);nr=0
    for V in options:
        if len({len(x['rules']) for x in V})!=1:raise ArithmeticError('equal positive signature support')
        nr+=len(V[0]['rules'])
    header=4+len(W.uint(n))+len(W.uint(len(roots)))+sum(len(W.uint(i)) for i in roots)+len(W.uint(nr))
    mem=G.A.pack(C.memory);base=4+len(W.uint(len(mem)))+len(mem)+len(G.enc_wire(C.encoder))
    def price(g,a):z=header+g;return base+len(W.uint(z))+z+a
    # Actual additive grammar/extra bytes and monotonic grammar framing.
    # Pareto dominance exact; fixed class order and unchanged memory.
    D={0:(0,())};complete=True;probes=0;peak=1
    for V in options:
        Q0={}
        for g,(a,S) in D.items():
            for o in V:
                probes+=1;z=g+o['grammar'];x=a+o['extra'];w=S+(o['rep'],)
                if z not in Q0 or (x,w)<Q0[z]:Q0[z]=x,w
        D={};b=None
        for g,(a,S) in sorted(Q0.items()):
            if b is None or a<b:D[g]=a,S;b=a
        peak=max(peak,len(D))
        if max_dp_records is not None and len(D)>max_dp_records:complete=False;break
    if complete:
        p,g,a,S=min((price(g,a),g,a,S) for g,(a,S) in D.items())
    else:
        S=tuple(min(V,key=lambda o:(o['grammar']+o['extra'],o['grammar'],o['rep']))['rep'] for V in options)
        V=[next(o for o in x if o['rep']==i) for x,i in zip(options,S)];g=sum(o['grammar'] for o in V);a=sum(o['extra'] for o in V);p=price(g,a)
    return S,options,dict(fixed_memory_exact_optimum=complete,representatives=S,predicted_model_bytes=p,dp_peak_records=peak,option_pairs=probes,seconds=perf_counter()-t)

def build(C,P0,reps):
    n=len(set(P0));m,roots=rootmap(C,P0);rules=[];rows=[[] for _ in C.P];queries=[]
    for i,j in enumerate(reps):
        if P0[j]!=i:raise ValueError('representative')
        o=option(C,j,P0);rules.extend(o['rules']);queries.append(o['query'])
        for a,b in zip(rows,o['prototypes']):a.extend(b)
    M=G.Model(R.Model(n,tuple(rules),roots),tuple(map(tuple,rows)),C.memory,C.encoder,tuple(queries))
    return M,m

def trim_memory(C):
    """Actual structural projection to used queries, reachable/read-live
    coordinates. Drop unused zero write keys, preserve raw time shifts."""
    t=perf_counter();M=C.memory;Q0=tuple(sorted(set(C.queries)));qmap={q:i for i,q in enumerate(Q0)}
    oldkeys=tuple(sorted({k for k,y in C.encoder if k is not None}));rows=tuple(dict(r) for r in M.P)
    write={i for k in oldkeys for i,w in M.U[k]};read=[F(0)]*M.n
    for q in Q0:
        for i,w in M.R[q]:read[i]+=w
    I=tuple(sorted(R.reachable(rows,tuple(write))&R.productive(rows,read)));at={i:j for j,i in enumerate(I)}
    U0={k:tuple((at[i],w) for i,w in M.U[k] if i in at) for k in oldkeys}
    # Drop empty input keys (event still advances shift). Exact equal
    # remaining write vectors share physical key; actual encoder class.
    U=[];ix={};km={}
    for k,v in U0.items():
        if not v:continue
        if v not in ix:ix[v]=len(U);U.append(v)
        km[k]=ix[v]
    if not U:U=[()]
    E=tuple((km[k],y) if k in km else (None,None) for k,y in C.encoder)
    newP=tuple(tuple((at[j],w) for j,w in M.P[i] if j in at) for i in I)
    newR=tuple(tuple((at[i],w) for i,w in M.R[q] if i in at) for q in Q0)
    A=Q.Realization(newP,tuple(U),newR,tuple(M.prior[q] for q in Q0))
    D=G.Model(C.G,C.P,A,E,tuple(qmap[q] for q in C.queries))
    return D,dict(old_states=M.n,new_states=A.n,old_queries=M.Q,new_queries=A.Q,old_keys=M.K,new_keys=A.K,
        retained_coordinates=I,retained_queries=Q0,seconds=perf_counter()-t)

def minimize(C,initial=None,max_rep_records=None,trim=True,**caps):
    t=perf_counter();proof=P.Quotient(C,initial,**caps);reps,options,rep=fixed_representatives(C,proof.P,max_rep_records)
    M,m=build(C,proof.P,reps);w=G.pack(M)
    if len(w)!=rep['predicted_model_bytes'] or G.pack(G.unpack(w))!=w:raise ArithmeticError('actual quotient code')
    q=wrapper(M,m);z=load_wrapper(M,q)
    if z!=m:raise ArithmeticError('root ABI')
    untrim=len(w)+len(q);td=None
    if trim:
        T,td=trim_memory(M);tw=G.pack(T);tq=wrapper(T,m)
        if G.pack(G.unpack(tw))!=tw or load_wrapper(T,tq)!=m:raise ArithmeticError('trim portable code')
        if len(tw)+len(tq)<=len(w)+len(q):M,w,q=T,tw,tq;td['selected']=True
        else:td['selected']=False
    old=len(G.pack(C));selected=len(w)+len(q)<=old
    if not selected:M=C;w=G.pack(C);q=b'';m=tuple((i,i) for i in C.roots)
    return M,q,dict(proof=proof.report(),representatives=rep,untrimmed_bytes=untrim,trim=td,selected_quotient=selected,
        original_model_bytes=old,actual_model_bytes=len(w),root_map_wire_bytes=len(q),full_code_bytes=len(w)+len(q),root_map=m,
        model_sha256=hashlib.sha256(w).hexdigest(),seconds=perf_counter()-t)
