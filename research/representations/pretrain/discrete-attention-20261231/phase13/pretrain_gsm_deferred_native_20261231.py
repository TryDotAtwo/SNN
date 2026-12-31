"""Certified deferred greedy at fresh native arithmetic atom source.
Actual GSM8K learned operator library; ambiguous uniform all binary trees
diagnostic, not selected model. Abstract interval+validity support first;
exact value distribution fallback only when greedy rank unresolved.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
import time,json,resource
import gsm_compose as Root
import pretrain_shared_operator_chart_20261231 as C

@dataclass(frozen=True)
class Abs:
    possible:bool
    lo:object # None means unknown/unbounded, not no support
    hi:object
    allrat:bool
    alldecimal:bool

def finite(x):
    if x is None:return False
    d=F(x).denominator
    while d%2==0:d//=2
    while d%5==0:d//=5
    return d==1

def abstract_op(oid,a,b):
    if not a.possible or not b.possible:return Abs(False,None,None,False,False)
    op=Root.OPS[oid];allrat=a.allrat and b.allrat;alldec=a.alldecimal and b.alldecimal
    if op in ('copy0','copy1'):
        z=a if op=='copy0' else b
        return Abs(True,z.lo,z.hi,allrat,alldec)
    # Exact singleton case also captures cancellation/finite quotient.
    if a.lo is not None and b.lo is not None and a.lo==a.hi and b.lo==b.hi:
        x=Root.apply(op,a.lo,b.lo)
        return Abs(False,None,None,False,False) if x is None else Abs(True,x,x,allrat,allrat and finite(x))
    if op in ('div','rdiv'):
        x,y=(a,b) if op=='div' else (b,a)
        if y.lo is not None and y.lo==y.hi==0:return Abs(False,None,None,False,False)
        if y.lo is None or y.lo<=0<=y.hi:
            return Abs(True,None,None,False,False) # some potential zero or unbounded quotient
        if x.lo is None:return Abs(True,None,None,allrat,False)
        V=[u/v for u in (x.lo,x.hi) for v in (y.lo,y.hi)]
        # finite decimals closed under division by fixed finite reciprocal.
        dec=alldec and y.lo==y.hi and finite(F(1)/y.lo)
        return Abs(True,min(V),max(V),allrat,allrat and dec)
    if a.lo is None or b.lo is None:return Abs(True,None,None,allrat,allrat and alldec)
    if op=='add':L,U=a.lo+b.lo,a.hi+b.hi
    elif op=='sub':L,U=a.lo-b.hi,a.hi-b.lo
    elif op=='rsub':L,U=b.lo-a.hi,b.hi-a.lo
    elif op=='mul':
        v=[x*y for x in (a.lo,a.hi) for y in (b.lo,b.hi)];L,U=min(v),max(v)
    elif op=='min':L,U=min(a.lo,b.lo),min(a.hi,b.hi)
    elif op=='max':L,U=max(a.lo,b.lo),max(a.hi,b.hi)
    else:raise ValueError(op)
    return Abs(True,L,U,allrat,allrat and alldec)

def union_abs(rows):
    v=[x for x in rows if x.possible]
    if not v:return Abs(False,None,None,False,False)
    unknown=any(x.lo is None for x in v)
    return Abs(True,None if unknown else min(x.lo for x in v),None if unknown else max(x.hi for x in v),
                  all(x.allrat for x in rows),all(x.alldecimal for x in rows))

def interval_chart(values,ids):
    # Uniform all binary trees; all possible splits considered.
    n=len(values);t={};work=0
    for i,x in enumerate(values):t[i,i+1]=Abs(True,x,x,True,finite(x))
    for k in range(2,n+1):
        for i in range(n-k+1):
            j=i+k;rows=[]
            for s in range(i+1,j):rows.append(abstract_op(ids[s-1],t[i,s],t[s,j]));work+=1
            t[i,j]=union_abs(rows)
    return t[0,n],work

def first_support(v):
    if not v.possible:return set(),False
    if v.lo is None:return set(b'-0123456789'),False
    L,U=v.lo,v.hi
    if L==U and not finite(L):return set(),False # any rational output identical nonrenderable
    S=set()
    if L<0:S.add(ord('-'))
    if U>=0:
        a=max(L,F(0))
        if a<1:S.add(ord('0'))
        k=1;imax=U.numerator//U.denominator
        while k<=imax:
            for d in range(1,10):
                if U>=d*k and a<(d+1)*k:S.add(48+d)
            k*=10
    return S,v.alldecimal

def greedy(q,base,atoms):
    # exact raw next-byte law, tie lower byte.
    return max(range(256),key=lambda b:(base*q[b]+atoms.get(b,0),-b))

def cert(q,S,allvalid,g):
    g=F(g);a=max(range(256),key=lambda b:(q[b],-b))
    if not S:return a,'no-atom'
    if S=={a}:return a,'base-agrees'
    if allvalid and len(S)==1:
        b=next(iter(S));return greedy(q,1-g,{b:g}),'singleton-valid'
    # Valid atom mass in [g if allvalid else 0, g].
    lo=g if allvalid else F(0);hi=g;single=len(S)==1
    L={};U={}
    # All outside S probabilities scaled by common positive base coefficient
    # (g<1 in actual model). Only best outside can win there.
    outside=[b for b in range(256) if b not in S]
    cand=set(S)
    if outside:cand.add(max(outside,key=lambda b:(q[b],-b)))
    for b in cand:
        if b in S:
            L[b]=q[b]+(1-q[b])*lo if single else (1-hi)*q[b]
            U[b]=q[b]+(1-q[b])*hi
        else:L[b]=(1-hi)*q[b];U[b]=(1-lo)*q[b]
    w=max(cand,key=lambda b:(L[b],-b))
    if all(b==w or L[w]>U[b] or (L[w]==U[b] and w<b) for b in cand):return w,'interval-rank'
    return None,'fallback'

def base_vector(B,order,d,p):
    n,z,c=B[0,0];q=[F(2*c.get(y,0)+1,2*n+256) for y in range(256)]
    for m in range(1,min(order,p)+1):
        row=B.get((m,int.from_bytes(d[p-m:p],'big')))
        if row:
            n,z,c=row;q=[(c.get(y,0)+z*v)/(n+z) for y,v in enumerate(q)]
    assert sum(q)==1
    return tuple(q)

def full_first(arena,ops,key):
    x,ids=key;E=C.Expr(x,ids);scope=set(ids);cfg=C.Config({i:i for i in scope},{i:0 for i in scope},{i:'A' for i in scope})
    d,m=arena.values(C.SyntaxBuilder(E,arena).root(cfg));assert m['complete']
    Z=sum(d.values());a=defaultdict(F)
    if Z:
        for (t,v),w in d.items():
            if t!='rat':continue
            z=Root.render(v)
            if z is not None:a[z[0]]+=w/Z
    return dict(a),len(d)
def first_exact(q,first,g):
    g=F(g);p={b:g*w for b,w in first.items()}
    return greedy(q,1-sum(p.values()),p)

def run(D,changed):
    B,order=Root.unpackbase(open('gsm_base.bin','rb').read());ops={i:C.Operator(lambda xs,i=i:Root.apply(Root.OPS[i],*xs)) for i in range(len(Root.OPS))}
    raw=[];qcache={};t=time.perf_counter()
    for _,rec in changed.items():
        for di,p,rank,g,old,x,ids in rec:
            k=(min(order,p),D[di][max(0,p-order):p])
            if k not in qcache:qcache[k]=base_vector(B,order,D[di],p)
            raw.append(((x,ids),qcache[k],F(g)))
    qtime=time.perf_counter()-t
    # Full exact strong comparator caches semantic distribution/first atom
    # masses per actual expression, uses same q vectors and all-tree law.
    a=C.SemanticArena(ops);cache={};truth=[];maxwidth=0;sem=gr=0.
    for key,q,g in raw:
        if key not in cache:
            t=time.perf_counter();f,w=full_first(a,ops,key);cache[key]=f;maxwidth=max(maxwidth,w);sem+=time.perf_counter()-t
        t=time.perf_counter();truth.append(first_exact(q,cache[key],g));gr+=time.perf_counter()-t
    # Deferred selector separate arena, no access comparator's semantic values.
    b=C.SemanticArena(ops);ab={};exact={};cnt=Counter();it=ct=ft=fg=0.;work=0;skipset=set()
    for (key,q,g),y in zip(raw,truth):
        if key not in ab:
            t=time.perf_counter();v,w=interval_chart(*key);S,ok=first_support(v);ab[key]=S,ok;work+=w;it+=time.perf_counter()-t
        t=time.perf_counter();z,why=cert(q,*ab[key],g);ct+=time.perf_counter()-t;cnt[why]+=1
        if z is None:
            if key not in exact:
                t=time.perf_counter();f,w=full_first(b,ops,key);exact[key]=f;ft+=time.perf_counter()-t
            t=time.perf_counter();z=first_exact(q,exact[key],g);fg+=time.perf_counter()-t
        else:skipset.add(key)
        assert z==y
    return dict(events=len(raw),unique_exprs=len(cache),base_contexts=len(qcache),base_vectors_s=qtime,
          full_semantic_s=sem,full_greedy_s=gr,full_tuple_products=a.work,full_max_support=maxwidth,
          interval_s=it,interval_split_ops=work,certificate_s=ct,fallback_semantic_s=ft,fallback_greedy_s=fg,
          fallback_exact_exprs=len(exact),fully_skipped_exprs=len(cache)-len(exact),fallback_tuple_products=b.work,
          certified_events=len(raw)-cnt['fallback'],reasons=dict(cnt),all_exact_greedy_equal=True,
          full_total_including_base_s=qtime+sem+gr,selector_total_including_base_s=qtime+it+ct+ft+fg,
          scope='fresh potential multi-op source events, not actual active schedule or full persistent inference; all-tree unselected diagnostic')
