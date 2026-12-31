"""Joint private recurrent state quotient and model row precision
selector for deterministic causal source kernels. Exact raw all-use
coverage along every legal history, proper public effect refinement.
Actual CSF1 weights-only adapter."""
from fractions import Fraction as F
from collections import deque,defaultdict,Counter
from itertools import combinations,product
from math import prod,ceil
from pretrain_architecture_hierarchical_count_20261231 import uvar,readvar
from pretrain_architecture_posterior_domination_20261231 import (
    row_dense,exact_row,read_row,den_header,dense_size)
from pretrain_architecture_unified_modules_20261231 import Kernel,pushforward,ProductBelief,filter_step,next_law

class Limit(Exception):pass
def csf_graph(cp,max_states=None):
    from causal_squared_features import read,wire
    from causal_feature_state import State
    M=read(cp);assert wire(*M)==cp
    q=M[1];base=State(M);slots=tuple((u,k)for u,R in sorted(base.count.items())for k in sorted(R)if u)
    def snap(S):return tuple(S.count[u][k]for u,k in slots),tuple(S.tail)
    def restore(x):
        S=State(M)
        for (u,k),v in zip(slots,x[0]):S.count[u][k]=v
        S.tail.extend(x[1]);return S
    finite=all(k!=0 for u,k in slots)
    L=base.tail.maxlen;bound=(1<<len(slots))*sum((q-1)**i for i in range(L+1))if finite else None
    S=[snap(base)];ids={S[0]:0};Q=[];T=[];j=0
    while j<len(S):
        x=S[j];state=restore(x);p=state.probs();assert all(v>0 for v in p)and sum(p)==1;Q.append(p);R=[]
        for y in range(1,q):
            a=restore(x);a.push(y);v=snap(a)
            if v not in ids:
                if max_states is not None and len(S)>=max_states:return dict(status='unresolved',states=len(S),finite_bound=bound)
                if bound is None and max_states is None:return dict(status='unresolved',reason='unbounded state family requires explicit cap')
                ids[v]=len(S);S.append(v)
            R.append(ids[v])
        T.append(tuple(R));j+=1
    assert len(S)==len(T)and (bound is None or len(S)<=bound)
    return dict(status='exact',S=tuple(S),F=tuple(T),p=tuple(Q),q=q,finite_bound=bound,slots=slots,tail_max=L)
def canonical(P):
    D={};out=[]
    for p in P:
        if p not in D:D[p]=len(D)
        out.append(D[p])
    return tuple(out)
def merge_closure(F0,P,i,j,labels=None):
    """Least deterministic transition congruence containing current
    partition and merge. Public effect-equivalence labels cannot mix."""
    n=len(F0);d=list(range(n))
    def root(x):
        while d[x]!=x:d[x]=d[d[x]];x=d[x]
        return x
    def merge(x,y):
        x,y=root(x),root(y)
        if x==y:return False
        d[max(x,y)]=min(x,y);return True
    Z={}
    for s,b in enumerate(P):
        if b not in Z:Z[b]=s
        else:merge(s,Z[b])
    merge(i,j)
    while True:
        R={};change=False
        for s in range(n):
            a=root(s)
            if a in R:
                r=R[a]
                if labels is not None and labels[s]!=labels[r]:return None
                for u,v in zip(F0[s],F0[r]):change|=merge(u,v)
            else:R[a]=s
        if not change:break
    P=canonical(tuple(root(s)for s in range(n)))
    if labels is not None:
        Z={}
        for i,p in enumerate(P):
            if p in Z and Z[p]!=labels[i]:return None
            Z[p]=labels[i]
    return P
def congruences(F0,labels=None,max_partitions=None):
    """Enumerate actual congruence lattice by closure of elementary
    merges, not arbitrary masks. Every target quotient reachable through
    intermediate finer congruences. Resource cap explicit."""
    n=len(F0);start=tuple(range(n));seen={start};Q=[start];j=0;work=0
    while j<len(Q):
        P=Q[j];j+=1;D={}
        for i,p in enumerate(P):D.setdefault(p,i)
        for a,b in combinations(D.values(),2):
            work+=1;X=merge_closure(F0,P,a,b,labels)
            if X is None or X in seen:continue
            if max_partitions is not None and len(Q)>=max_partitions:return dict(status='unresolved',partitions=tuple(Q),closure_calls=work)
            seen.add(X);Q.append(X)
    return dict(status='exact',partitions=tuple(Q),closure_calls=work)
def quotient(F0,P):
    n=max(P)+1;R=[None]*n
    for s,row in enumerate(F0):
        a=tuple(P[x]for x in row);i=P[s]
        if R[i] is None:R[i]=a
        else:assert R[i]==a
    assert P[0]==0;return tuple(R)
def exact_partition(F0,rows,labels=None):
    n=len(F0);lab=tuple((rows[i],None if labels is None else labels[i])for i in range(n));P=canonical(lab)
    while True:
        Q=canonical(tuple((P[s],tuple(P[t]for t in F0[s]))for s in range(n)))
        if Q==P:return P
        P=Q
def envelope(rows,P):
    n=max(P)+1;D=[[F(0)]*len(rows[0])for i in range(n)]
    for s,r in enumerate(rows):
        for y,v in enumerate(r):D[P[s]][y]=max(D[P[s]][y],v)
    return tuple(tuple(r)for r in D)
def optimal_integer(a,D):
    """Maximize min_y tickets_y/(D*a_y) exactly in O(q² log D)
    feasibility operations. No unit-ticket loop. At optimum the
    threshold occurs at n/(D*a_y) for some integer n, each sequence
    monotone. Binary search each sequence's largest feasible n."""
    assert all(x>0 for x in a)and D>=len(a)
    def req(c):return tuple(max(1,ceil(D*c*x))for x in a)
    best=F(0);checks=0
    for x in a:
        lo=0;hi=D
        while lo<hi:
            m=(lo+hi+1)//2;c=F(m,D)/x;checks+=1
            if sum(req(c))<=D:lo=m
            else:hi=m-1
        best=max(best,F(lo,D)/x)
    q=list(req(best));assert sum(q)<=D
    q[0]+=D-sum(q);assert min(F(v,D)/x for v,x in zip(q,a))==best
    return tuple(q),best,checks
def vec_wire(row):
    a=bytes((0,))+b''.join(uvar(x)for x in row);C=[a]
    for d in set(row):
        E=tuple((i,x)for i,x in enumerate(row)if x!=d)
        C.append(bytes((1,))+uvar(d)+uvar(len(E))+b''.join(uvar(i)+uvar(x)for i,x in E))
    return min(C,key=lambda x:(len(x),x))
def vec_read(w,i,n):
    m=w[i];i+=1
    if m==0:
        R=[]
        for _ in range(n):x,i=readvar(w,i);R.append(x)
    else:
        assert m==1;d,i=readvar(w,i);k,i=readvar(w,i);R=[d]*n
        for _ in range(k):j,i=readvar(w,i);x,i=readvar(w,i);R[j]=x
    return tuple(R),i
def pack_ids(ids,k):
    bits=(k-1).bit_length();v=0
    for x in ids:
        assert 0<=x<k;v=(v<<bits)|x
    return v.to_bytes((len(ids)*bits+7)//8,'big')
def read_ids(w,i,n,k):
    bits=(k-1).bit_length();z=(n*bits+7)//8;v=int.from_bytes(w[i:i+z],'big');i+=z;R=[]
    for _ in range(n):
        x=v&((1<<bits)-1);v>>=bits;assert x<k;R.append(x)
    assert v==0;return tuple(reversed(R)),i
def vector_matrix_wire(V,shared):
    if not shared:return b''.join(vec_wire(r)for r in V)
    D=tuple(sorted(set(V)));idx={r:i for i,r in enumerate(D)}
    return uvar(len(D))+b''.join(vec_wire(r)for r in D)+pack_ids(tuple(idx[r]for r in V),len(D))
def transition_wire(F0,q):
    """Choose actual row/column direct/shared vectors with dense or
    default-exception per-vector encoding; no free update table."""
    T=tuple(tuple(r[j]for r in F0)for j in range(q-1));C=[]
    for o,V in enumerate((F0,T)):
        for sh in (0,1):C.append(bytes((2*o+sh,))+vector_matrix_wire(V,sh))
    return min(C,key=lambda x:(len(x),x))
def read_transition(w,i,n,q):
    mode=w[i];i+=1;assert 0<=mode<4;o,sh=divmod(mode,2);a,b=(n,q-1)if not o else(q-1,n)
    if sh:
        k,i=readvar(w,i);D=[]
        for _ in range(k):x,i=vec_read(w,i,b);D.append(x)
        ids,i=read_ids(w,i,a,k);V=tuple(D[j]for j in ids)
    else:
        V=[]
        for _ in range(a):x,i=vec_read(w,i,b);V.append(x)
        V=tuple(V)
    F0=V if not o else tuple(tuple(V[j][s]for j in range(q-1))for s in range(n))
    assert all(all(0<=v<n for v in r)for r in F0);return F0,i
def header(F0,q):return b'CQ1'+uvar(q)+uvar(len(F0))+transition_wire(F0,q)
def decode(w):
    assert w.startswith(b'CQ1');q,i=readvar(w,3);n,i=readvar(w,i);F0,i=read_transition(w,i,n,q);mode=w[i];i+=1;assert mode in (0,1);ids=None
    if mode:
        k,i=readvar(w,i);ids,i=read_ids(w,i,n,k)
    else:k=n
    R=[]
    for _ in range(k):
        p,i=read_row(w,i,q);R.append(tuple(p.get(y,F(0))for y in range(q)))
    assert all(all(x>0 for x in r)and sum(r)==1 for r in R)and i==len(w)
    return F0,tuple(R if ids is None else (R[j]for j in ids))

def row_options(a,budget):
    """Continuous exact envelope optimum and all nondominated dyadic
    dense rows fitting actual budget. No arbitrary precision ceiling:
    terminate by monotone fixed wire or continuous-option domination."""
    A=sum(a);p={i:v/A for i,v in enumerate(a)};e=exact_row(p,len(a));d0=1/A
    O={};work=0
    if len(e)<=budget:O[len(e)]=(d0,e,None)
    q=len(a);D=1
    # q=1 has exact deterministic row, no need unbounded denominator menu.
    if q>1:
        while True:
            if D>=q:
                h=len(den_header(1,D));n=dense_size(q,D,budget-h)
                if n is None or h+n>=len(e):break
                c,d,k=optimal_integer(a,D);work+=k;w=row_dense(dict(enumerate(c)),q,D);assert len(w)==h+n
                if len(w) not in O or (-d,w)<(-O[len(w)][0],O[len(w)][1]):O[len(w)]=(d,w,D)
            D*=2
    X=[];v=F(-1)
    for z,(c,w,D)in sorted(O.items()):
        if c>v:X.append((z,c,w,D));v=c
    return tuple(X),work
def threshold_front(options,budget,hdr):
    """Piecewise exact cheapest cost to achieve uniform coverage:
    upgrade all current bottleneck rows, never enumerate row products."""
    if any(not r for r in options):return ()
    k=len(options);I=[0]*k;cost=len(hdr)+sum(r[0][0]for r in options);out=[]
    while cost<=budget:
        rows=tuple(options[j][i]for j,i in enumerate(I));d=min(r[1]for r in rows)
        w=hdr+b''.join(r[2]for r in rows);assert len(w)==cost
        out.append((cost,d,w,tuple(r[3]for r in rows)))
        J=[j for j,r in enumerate(rows)if r[1]==d]
        if any(I[j]+1==len(options[j])for j in J):break
        for j in J:
            cost+=options[j][I[j]+1][0]-options[j][I[j]][0];I[j]+=1
    return tuple(out)
def emission_layouts(E):
    yield bytes((0,)),E,'separate'
    I=canonical(E);k=max(I)+1
    if k<len(E):
        U=[None]*k
        for d,a in zip(I,E):U[d]=a
        yield bytes((1,))+uvar(k)+pack_ids(I,k),tuple(U),'identical_envelope_shared'
def bitcount(n):return (n-1).bit_length()
def all_use(F0,p,P,R,limit=None):
    """Exact actual pathwise ratios of a deterministic quotient.
    min product through n raw symbols + STOP, not sampled NLL."""
    T=quotient(F0,P);assert len(R)==len(T);n=len(F0);q=len(p[0]);r=tuple(tuple(R[P[s]][y]/p[s][y]for y in range(q))for s in range(n))
    d=min(map(min,r));V=tuple(x[0]for x in r);by=[V[0]]
    if limit is not None:
        for _ in range(limit):
            V=tuple(min(r[s][y]*V[F0[s][y-1]]for y in range(1,q))for s in range(n));by.append(V[0])
    # Bellman-Ford in exact rational multiplication (same order as log).
    X=[None]*n;X[0]=F(1);improve=False
    for k in range(n):
        Y=list(X);improve=False
        for s,v in enumerate(X):
            if v is None:continue
            for y,t in enumerate(F0[s],1):
                a=v*r[s][y]
                if Y[t] is None or a<Y[t]:Y[t]=a;improve=True
        X=Y
        if not improve:break
    bad=improve and k==n-1
    # Every state has positive STOP, hence any improving reachable
    # cycle can be repeated then terminate; no uniform positive all-doc bound.
    uniform=F(0)if bad else min(v*r[s][0]for s,v in enumerate(X)if v is not None)
    return dict(step=d,raw_length_ratios=tuple(by),up_to=min(by),negative_cycle=bad,all_length_lower=uniform)
def optimize(G,original_cp,budget,max_partitions=None,public_labels=None):
    F0,p,q=G['F'],G['p'],G['q'];n=len(F0);C=congruences(F0,public_labels,max_partitions);cache={};meta=Counter();best={}
    def add_record(bits,z,d,P,w,extra):
        k=(bits,z);old=best.get(k)
        if old is None or d>old['d']or(d==old['d']and w<old['wire']):
            best[k]=dict(bits=bits,bytes=z,d=d,partition=P,wire=w,**extra)
    # Original feature representation, exact law and actual full bytes.
    # For this finite compiled graph the logical original state upper
    # derives from its Boolean semiring slots and tail alphabet including BOS.
    bits0=sum(1 if k else max(1,max(x[0][j]for x in G['S']).bit_length())for j,(u,k)in enumerate(G['slots']))+(sum((q-1)**i for i in range(G['tail_max']+1))-1).bit_length()
    if len(original_cp)<=budget:add_record(bits0,len(original_cp),F(1),tuple(range(n)),original_cp,dict(states=n,format='CSF1',layout='original'))
    for P in C['partitions']:
        k=max(P)+1;bits=bitcount(k);T=quotient(F0,P);h=header(T,q);E=envelope(p,P);meta['quotients']+=1
        for tag,V,layout in emission_layouts(E):
            H=h+tag
            if len(H)>=budget:continue
            X=[]
            for a in V:
                if a not in cache:
                    cache[a],w=row_options(a,budget);meta['row_feasibility_checks']+=w;meta['envelopes']+=1
                X.append(cache[a])
            for z,d,w,D in threshold_front(X,budget,H):
                meta['frontier_candidates']+=1
                add_record(bits,z,d,P,w,dict(states=k,format='CQ1',layout=layout,denominators=D))
    R=list(best.values());U=[]
    for a in R:
        if not any(b['bits']<=a['bits']and b['bytes']<=a['bytes']and b['d']>=a['d']and
                   (b['bits']<a['bits']or b['bytes']<a['bytes']or b['d']>a['d'])for b in R):
            U.append(a)
    U.sort(key=lambda a:(a['bits'],a['bytes'],-a['d']))
    return dict(status='exact_menu'if C['status']=='exact'else 'best_evaluated_unresolved',frontier=tuple(U),stats=dict(meta),closures=C['closure_calls'],partitions=len(C['partitions']))
def verify_candidate(G,R):
    if R['format']=='CSF1':return dict(step=F(1),all_length_lower=F(1))
    F0,Q=decode(R['wire']);assert F0==quotient(G['F'],R['partition'])
    d=min(Q[R['partition'][s]][y]/v for s,row in enumerate(G['p'])for y,v in enumerate(row))
    assert d==R['d'];return all_use(G['F'],G['p'],R['partition'],Q)
def effect_kernel(F0,p):
    """CSF1-style private recurrent state + typed public last-symbol
    cell. Public effect deterministic from actual event, same semantic
    reads/writes regardless of private representation."""
    q=len(p[0]);dom=(tuple(range(len(p))),tuple(range(q)));rows={}
    for s,m in product(*dom):
        rows[s,m]=[(y,(F0[s][y-1],y)if y else(0,m),v)for y,v in enumerate(p[s])]
    return Kernel(dom,dom,rows)
def effect_cover(G,R):
    F0,Q=decode(R['wire']);P=R['partition'];K=effect_kernel(G['F'],G['p']);C=effect_kernel(F0,Q)
    # Match every complete typed event and public memory effect, not just
    # a marginal byte law. Under same observed history private quotient
    # trajectory and public value are exactly aligned.
    M={e.source:(None)for E in C.events.values()for e in E};rows=defaultdict(dict)
    for y,E in C.events.items():
        for e in E:rows[e.source][y,e.target]=e.mass
    d=F(1);n=0
    for y,E in K.events.items():
        for e in E:
            s,m=e.source;t,v=e.target
            a=rows[P[s],m].get((y,(P[t],v)),F(0));d=min(d,a/e.mass);n+=1
    assert d==R['d'];return dict(edge_coverage=d,checked_edges=n,private_bits=R['bits'],public_bits=(G['q']-1).bit_length())

def public_read_map(P,labels):
    D={}
    for i,x in enumerate(P):
        if x in D and D[x]!=labels[i]:return None
        D[x]=labels[i]
    return tuple(D[i]for i in range(max(P)+1))
def sharp_power(G,R,max_sets=None):
    """Certify exact worst complete-doc ratio d^n for EVERY raw length
    n, when initial row exact. Unary subset iteration over minimum-
    ratio transitions; finite repeat proves all lengths, no sampling."""
    F0,Q=decode(R['wire']);P=R['partition'];p=G['p'];q=G['q']
    a=tuple(tuple(Q[P[s]][y]/v for y,v in enumerate(row))for s,row in enumerate(p));d=min(map(min,a))
    if any(v!=1 for v in a[0]):return dict(status='not_certified')
    if d==1:return dict(status='exact_all_lengths',d=d,sets=0)
    target={s for s,r in enumerate(a)if r[0]==d};S=frozenset(G['F'][0]);E=G['F'];seen={};n=1
    while S not in seen:
        if not target.intersection(S):return dict(status='not_sharp_at_length',length=n)
        if max_sets is not None and len(seen)>=max_sets:return dict(status='unresolved',sets=len(seen))
        seen[S]=n;S=frozenset(t for s in S for y,t in enumerate(E[s],1)if a[s][y]==d);n+=1
    return dict(status='exact_all_lengths',d=d,sets=len(seen),cycle_start=seen[S],cycle_length=n-seen[S],target=tuple(sorted(target)))

def pack_public_observer(cq,labels,domain):
    """Optional actual typed read-only observer map; domain labels
    are interface constants, all per-state read IDs and framing paid."""
    F0,p=decode(cq);assert len(labels)==len(F0)
    I=tuple(domain.index(x)for x in labels)
    return b'CQP1'+uvar(len(cq))+cq+uvar(len(domain))+pack_ids(I,len(domain))
def decode_public_observer(w,domain):
    assert w.startswith(b'CQP1');n,i=readvar(w,4);F0,p=decode(w[i:i+n]);i+=n;k,i=readvar(w,i);assert k==len(domain)
    I,i=read_ids(w,i,len(F0),k);assert i==len(w)
    return F0,p,tuple(domain[x]for x in I)
