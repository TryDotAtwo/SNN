"""Unknown variable-arity shared typed operation via causal context bindings.

Each formal argument chooses one appropriately typed local slot in
EVERY causal context; all contexts then share one arbitrary total
operator table on the projected tuple. No fixed target operation/name
or argument list. Observed-only projection quotient, full portable code.

The universal distinguishability quotient is computed without the
Cartesian product of possible cross-context bindings. The exact
pointwise trainer consumes raw causal next-symbol counts, no operator
labels. For latent multi-event charts this quotient remains a safe
upper on semantic output profiles, but the row-factor optimizer is
NOT an exact latent whole-likelihood optimizer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import gcd,prod
from time import perf_counter
from operator_syntax import put,get,field,readfield
from semantic_library_synthesis import strict_fee_cap

class Refuse(RuntimeError):pass

def ul(x):return len(put(x))

@dataclass(frozen=True)
class Schema:
    sizes:tuple # scalar finite type cardinalities
    contexts:tuple # local slot types in each context
    outputs:tuple # None fallback or nonempty word
    def __post_init__(self):
        if not self.sizes or any(type(v)is not int or v<1 for v in self.sizes)or not self.contexts or any(any(type(t)is not int or not 0<=t<len(self.sizes)for t in C)for C in self.contexts)or not self.outputs or len(set(self.outputs))!=len(self.outputs)or any(v is not None and(not isinstance(v,bytes)or not v)for v in self.outputs):raise ValueError('finite typed causal schema')
    @property
    def width(self):return max(1,((len(self.outputs)-1).bit_length()+7)//8)
    def wire(self):
        return put(len(self.sizes))+b''.join(map(put,self.sizes))+put(len(self.contexts))+b''.join(put(len(C))+b''.join(map(put,C))for C in self.contexts)+put(len(self.outputs))+b''.join(b'\0'if q is None else b'\1'+field(q)for q in self.outputs)
    @classmethod
    def read(cls,z):
        p=0;n,p=get(z,p);S=[]
        for _ in range(n):v,p=get(z,p);S.append(v)
        n,p=get(z,p);C=[]
        for _ in range(n):
            m,p=get(z,p);A=[]
            for i in range(m):v,p=get(z,p);A.append(v)
            C.append(tuple(A))
        n,p=get(z,p);Y=[]
        for _ in range(n):
            k=z[p];p+=1
            if k==0:Y.append(None)
            elif k==1:v,p=readfield(z,p);Y.append(v)
            else:raise ValueError('output kind')
        X=cls(tuple(S),tuple(C),tuple(Y))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical schema')
        return X
    def env(self,e):
        c,x=e;x=tuple(x)
        if type(c)is not int or not 0<=c<len(self.contexts)or len(x)!=len(self.contexts[c])or any(type(v)is not int or not 0<=v<self.sizes[t]for v,t in zip(x,self.contexts[c])):raise ValueError('typed local environment')
        return c,x
    def slots(self):
        return {t:tuple(tuple(i for i,x in enumerate(C)if x==t)for C in self.contexts)for t in range(len(self.sizes))if all(t in C for C in self.contexts)}

@dataclass(frozen=True,order=True)
class Column:
    typ:int
    selectors:tuple
    def check(self,S):
        if type(self.typ)is not int or not 0<=self.typ<len(S.sizes)or len(self.selectors)!=len(S.contexts)or any(type(i)is not int or not 0<=i<len(C)or C[i]!=self.typ for i,C in zip(self.selectors,S.contexts)):raise ValueError('typed cross-context selector')
    def wire(self):return put(self.typ)+b''.join(map(put,self.selectors))
    def at(self,e):c,x=e;return x[self.selectors[c]]

@dataclass(frozen=True)
class Model:
    base:bytes
    schema:Schema
    columns:tuple
    default:int
    rows:tuple # sorted (actual projected key, nondefault output id)
    gate:tuple
    def __post_init__(self):
        S=self.schema;a,b=self.gate
        if type(a)is not int or type(b)is not int or min(a,b)<1 or gcd(a,b)!=1 or not 0<=self.default<len(S.outputs)or self.columns!=tuple(sorted(set(self.columns)))or self.rows!=tuple(sorted(set(self.rows)))or len({k for k,y in self.rows})!=len(self.rows):raise ValueError('canonical operation')
        for c in self.columns:c.check(S)
        for k,y in self.rows:
            if len(k)!=len(self.columns)or any(type(v)is not int or not 0<=v<S.sizes[c.typ]for v,c in zip(k,self.columns))or not 0<=y<len(S.outputs)or y==self.default:raise ValueError('typed output row')
    def key(self,e):return tuple(c.at(e)for c in self.columns)
    def output(self,e):return dict(self.rows).get(self.key(self.schema.env(e)),self.default)
    def call(self,e):return self.schema.outputs[self.output(e)]
    def wire(self):
        S=self.schema;w=S.width
        return b'TBO1'+field(self.base)+field(S.wire())+b''.join(map(put,self.gate))+put(len(self.columns))+b''.join(c.wire()for c in self.columns)+self.default.to_bytes(w,'little')+put(len(self.rows))+b''.join(b''.join(map(put,k))+y.to_bytes(w,'little')for k,y in self.rows)
    @classmethod
    def read(cls,z,base):
        if z[:4]!=b'TBO1':raise ValueError('typed binding magic')
        B,p=readfield(z,4);q,p=readfield(z,p);S=Schema.read(q);a,p=get(z,p);b,p=get(z,p);n,p=get(z,p);C=[]
        if B!=base:raise ValueError('common source CP')
        for _ in range(n):
            t,p=get(z,p);R=[]
            for k in S.contexts:v,p=get(z,p);R.append(v)
            C.append(Column(t,tuple(R)))
        w=S.width
        def out(p):
            if p+w>len(z):raise ValueError('output id extent')
            return int.from_bytes(z[p:p+w],'little'),p+w
        d,p=out(p);n,p=get(z,p);R=[]
        for _ in range(n):
            k=[]
            for c in C:v,p=get(z,p);k.append(v)
            y,p=out(p);R.append((tuple(k),y))
        X=cls(B,S,tuple(C),d,tuple(R),(a,b))
        if p!=len(z)or X.wire()!=z:raise ValueError('canonical operation wire')
        return X

class Meter:
    def __init__(self,work=None,records=None,deadline=float('inf')):
        self.work_cap=work;self.record_cap=records;self.end=deadline;self.S=Counter();self.peak=0
    def charge(self,k,n=1):
        if perf_counter()>=self.end:raise Refuse('binding deadline')
        if self.work_cap is not None and self.S['work']+n>self.work_cap:raise Refuse('binding named work')
        self.S['work']+=n;self.S[k]+=n
    def retain(self,n):
        if self.record_cap is not None and n>self.record_cap:raise Refuse('binding named records')
        self.peak=max(self.peak,n)

def partition(V):
    Q={};return tuple(Q.setdefault(v,len(Q))for v in V)
def refine(P,V):return partition(zip(P,V))
def groups(P):
    Q=defaultdict(list)
    for i,v in enumerate(P):Q[v].append(i)
    return tuple(tuple(Q[k])for k in sorted(Q))

def universal_partition(S,E):
    """Exact finest observable partition induced by ALL possible
    cross-context columns, no full column product needed."""
    A=S.slots();V=[]
    for e in E:
        c,x=S.env(e);q=[]
        for t,R in sorted(A.items()):
            z=tuple(x[i]for i in R[c])
            q.append((0,z[0])if len(set(z))==1 else(1,c,z))
        V.append(tuple(q))
    return partition(V)

def local_selectors(S,E):
    """Per-context same-profile slot quotient, minimum actual selector bytes.
    FIT-only equivalence, not all future typed values."""
    A=S.slots();R=[]
    for t,V in sorted(A.items()):
        D=[]
        for c,I in enumerate(V):
            K={}
            for j in I:
                q=tuple(x[j]for k,x in E if k==c);z=K.get(q)
                if z is None or (ul(j),j)<(ul(z),z):K[q]=j
            D.append(tuple(sorted(K.values(),key=lambda j:(ul(j),j))))
        R.append((t,tuple(D)))
    return tuple(R)

def columns(S,E,meter,column_cap=None):
    A=local_selectors(S,E);K={};count=0;raw_count=sum(prod(map(len,V))for t,V in A);reason=None
    try:
        for t,V in A:
            for I in product(*V):
                if column_cap is not None and count>=column_cap:raise Refuse('column generation cap')
                meter.charge('column_products');count+=1;c=Column(t,I);q=tuple(c.at(e)for e in E);old=K.get(q)
                if old is None or (len(c.wire()),c)<(len(old.wire()),old):
                    meter.retain(len(K)+1);K[q]=c
    except Refuse as e:reason=str(e)
    # Only fixed observed values used; distinct actual column profiles
    # with identical partitions may have different later key-byte cost.
    V=tuple(sorted(((c,q)for q,c in K.items()),key=lambda a:(len(a[0].wire()),-len(set(a[1])),a[0])))
    return V,dict(complete=reason is None,reason=reason,actual_local_product_count=raw_count,generated=count,profiles=len(V))

def cheapest_separating(S,E,i,j):
    """Exact minimum physical selector column fee separating a given
    record pair, without full Cartesian cross-context generation.
    Useful lower bound/proposal even when full generation refuses."""
    a,x=S.env(E[i]);b,y=S.env(E[j]);best=None
    for t,R in local_selectors(S,E):
        Z=[min(V,key=lambda k:(ul(k),k))for V in R]
        if a==b:
            O=((k,k)for k in R[a]if x[k]!=y[k])
        else:O=((k,l)for k in R[a]for l in R[b]if x[k]!=y[l])
        for k,l in O:
            T=Z.copy();T[a]=k;T[b]=l;c=Column(t,tuple(T))
            if best is None or (len(c.wire()),c)<(len(best.wire()),best):best=c
    return best

def checked_prod(V,bit_cap=None):
    z=F(1)
    for p in V:
        if bit_cap is not None and z.numerator.bit_length()+z.denominator.bit_length()+p.numerator.bit_length()+p.denominator.bit_length()>bit_cap:raise Refuse('binding exact product operand cap')
        z*=p
    return z

class PointLedger:
    """Exact RAW next-symbol objective for pointwise one-symbol native
    op plus positive old base. External reset, no supplied target label.
    Causal extractor and schema ABI shared/paid independently."""
    def __init__(self,S,docs,base,extract,gate,bit_cap=None):
        self.S=S;self.gate=gate;self.bit_cap=bit_cap;a,b=gate;g=F(b,a+b)
        if min(a,b)<1 or gcd(a,b)!=1 or any(q is not None and len(q)!=1 for q in S.outputs):raise ValueError('pointwise raw contract')
        H=defaultdict(Counter)
        for w,n in docs:
            if not isinstance(w,bytes)or type(n)is not int or n<=0:raise ValueError('externally reset raw docs')
            for i,y in enumerate(w):H[w[:i]][y]+=n
        self.E=tuple(sorted({S.env(extract(h))for h in H}));I={e:i for i,e in enumerate(self.E)};V=[[F(1)]*len(S.outputs)for e in self.E];self.histories=len(H)
        for h,C in H.items():
            e=I[S.env(extract(h))]
            for y,n in C.items():
                p=F(base(h,y))
                if p<=0:raise ValueError('positive proper supplied base')
                for j,u in enumerate(S.outputs):
                    q=p if u is None else(1-g)*p+g*int(u[0]==y)
                    if bit_cap is not None and n*(q.numerator.bit_length()+q.denominator.bit_length()+p.numerator.bit_length()+p.denominator.bit_length())>bit_cap:raise Refuse('binding factor exponent operands')
                    V[e][j]=checked_prod((V[e][j],(q/p)**n),bit_cap)
        self.V=tuple(map(tuple,V));self.U=universal_partition(S,self.E);self.cache={}
        T=self.cell(self.U);self.oracle=checked_prod((max(q)for q in T),bit_cap);self.opt=tuple(frozenset(j for j,v in enumerate(q)if v==max(q))for q in T)
    def cell(self,P):
        if P in self.cache:return self.cache[P]
        T=tuple(tuple(checked_prod((self.V[i][j]for i in I),self.bit_cap)for j in range(len(self.S.outputs)))for I in groups(P));self.cache[P]=T;return T
    def raw(self,M):
        return checked_prod((q[M.output(e)]for e,q in zip(self.E,self.V)),self.bit_cap)
    def compatible(self,P):
        """Maximal raw-profile compatibility, INCLUDING exact ties.
        Return inclusion-minimal conflict group of environments if no
        common maximizing label; pairwise intersections alone insufficient."""
        for I in groups(P):
            C=tuple(dict.fromkeys(self.U[i]for i in I));Q=set.intersection(*(set(self.opt[j])for j in C))
            if Q:continue
            L=list(C)
            for j in C:
                R=[k for k in L if k!=j]
                if R and not set.intersection(*(set(self.opt[k])for k in R)):L=R
            return tuple(next(i for i in I if self.U[i]==k)for k in L)
        return None

def best_rows(base,L,C,P,byte_cap=None,meter=None):
    """Exact whole paid pointwise table on a fixed projection.
    Unconstrained: top n exception ratios. Arbitrary binding hard byte
    cap: if unconstrained best is infeasible, exact count-and-byte
    knapsack with dominance per count (lower fee, no worse gain).
    """
    S=L.S;E=L.E;T=L.cell(P);G=groups(P);K=tuple(tuple(c.at(E[I[0]])for c in C)for I in G);best=F(0);BM=None;rawbest=F(0)
    def admit(d,R,raw,fee,q):
        nonlocal best,BM,rawbest
        if (byte_cap is None or fee<=byte_cap)and q>best:
            X=Model(base,S,C,d,tuple(sorted(R)),L.gate)
            if len(X.wire())-len(base)!=fee:raise AssertionError('table physical fee')
            BM=X;best=q;rawbest=raw
    for d in range(len(S.outputs)):
        Z=Model(base,S,C,d,(),L.gate);fee0=len(Z.wire())-len(base);r0=checked_prod((q[d]for q in T),L.bit_cap);A=[]
        for i,q in enumerate(T):
            Y=[j for j in range(len(q))if j!=d]
            if not Y:continue
            y=max(Y,key=lambda j:q[j]);f=sum(map(ul,K[i]))+S.width
            A.append((q[y]/q[d]/F(1<<(8*f)),i,y,f))
        A.sort(reverse=True);raw=r0;u=r0/F(1<<(8*fee0));uf=fee0;selected=[];f=fee0
        admit(d,(),r0,fee0,u)
        for n,(v,i,y,k) in enumerate(A,1):
            raw=checked_prod((raw,T[i][y]/T[i][d]),L.bit_cap);f+=k;selected.append((K[i],y));q=f+ul(n)-ul(0);p=raw/F(1<<(8*q))
            if p>u:u=p;uf=q
            admit(d,selected,raw,q,p)
        if byte_cap is None or uf<=byte_cap or u<=best or fee0>byte_cap:continue
        B=byte_cap-fee0;D={(0,0):(F(1),())}
        for gain,i,y,k in A:
            N=dict(D)
            for (n,c),(v,R) in D.items():
                if meter is not None:meter.charge('row_knapsack_transitions')
                q=n+1,c+k
                if q[1]+ul(q[0])-ul(0)>B:continue
                z=checked_prod((v,gain),L.bit_cap);old=N.get(q)
                if old is None or z>old[0]:N[q]=z,R+((K[i],y),)
            # Same count, smaller bytes and >= paid-ratio product
            # dominates for all remaining independent exceptions.
            Q=defaultdict(list)
            for (n,c),(v,R) in N.items():Q[n].append((c,v,R))
            D={}
            for n,V in Q.items():
                m=F(0)
                for c,v,R in sorted(V,key=lambda x:x[0]):
                    if v>m:D[n,c]=v,R;m=v
            if meter is not None:meter.retain(len(D))
        for (n,c),(v,R) in D.items():
            fee=fee0+c+ul(n)-ul(0);p=r0*v/F(1<<(8*(fee0+ul(n)-ul(0))))
            if p>best:
                X=Model(base,S,C,d,tuple(sorted(R)),L.gate);raw=L.raw(X);admit(d,R,raw,fee,p)
    if BM is None:return None,F(0),F(0)
    if L.raw(BM)!=rawbest:raise AssertionError('shared table raw law')
    return BM,best,rawbest

def projection_search(base,L,V,meter,*,byte_cap=None,complete_columns=True,incumbent=None):
    """Exact full paid subset search over offered cross-context profiles.
    FIT-equivalent partitions with earlier availability and lower
    actual binding/key costs dominate future refinements.
    """
    st=perf_counter();best=F(1);BM=None;S=Counter();seen={};reason=None;N=len(L.E);root=tuple(0 for _ in L.E)
    if incumbent is not None:
        X,q=incumbent
        if X.base!=base or X.schema!=L.S or X.gate!=L.gate or q<1 or byte_cap is not None and len(X.wire())-len(base)>byte_cap or L.raw(X)/F(1<<(8*(len(X.wire())-len(base))))!=q:raise ValueError('same ledger incumbent')
        BM,best=X,q
    def cap():return min(strict_fee_cap(L.oracle,best),byte_cap)if byte_cap is not None else strict_fee_cap(L.oracle,best)
    def visit(J,last,P,keylen,bind):
        nonlocal BM,best
        meter.charge('projection_nodes');S['nodes']+=1;C=tuple(sorted(V[j][0]for j in J));f=len(Model(base,L.S,C,0,(),L.gate).wire())-len(base)
        if f>cap():S['fee_prunes']+=1;return
        T=seen.setdefault(P,[])
        for i,a,b,K in T:
            if i<=last and a<=len(J)and b<=bind and all(x<=y for x,y in zip(K,keylen)):S['partition_dominance']+=1;return
        T[:]=[(i,a,b,K)for i,a,b,K in T if not(last<=i and len(J)<=a and bind<=b and all(x<=y for x,y in zip(keylen,K)))]
        T.append((last,len(J),bind,keylen));meter.retain(sum(map(len,seen.values()))+len(L.cache))
        if P not in L.cache:meter.retain(sum(map(len,seen.values()))+len(L.cache)+1)
        X,q,r=best_rows(base,L,C,P,byte_cap,meter);S['table_solves']+=1
        if q>best and (byte_cap is None or len(X.wire())-len(base)<=byte_cap):
            Y=Model.read(X.wire(),base)
            if L.raw(Y)/F(1<<(8*(len(Y.wire())-len(base))))!=q:raise AssertionError('actual decoded shared op replay')
            BM=Y;best=q;S['accepted']+=1
        # If every cell can realize a common maximizing universal
        # output, each refinement alternative has either no exception
        # (same default) or >=1 exception. Original one optimum row
        # attains maximal cell raw and shorter key, so all deeper
        # refinements are paid dominated for every fixed default.
        if L.compatible(P)is None:S['max_profile_dominance']+=1;return
        for j in range(last+1,len(V)):
            meter.charge('column_checks');c,Q=V[j];R=refine(P,Q)
            if R==P:S['redundant_columns']+=1;continue
            visit(J+(j,),j,R,tuple(a+ul(v)for a,v in zip(keylen,Q)),bind+len(c.wire()))
    try:visit((),-1,root,(0,)*N,0)
    except (Refuse,RecursionError)as e:reason=str(e)or'recursion refusal'
    complete=reason is None and complete_columns
    return BM,best,dict(S,complete=complete,reason=reason if reason is not None else None if complete_columns else 'partial column generation',upper=best if complete else L.oracle,seconds=perf_counter()-st,partitions=len(seen),raw_cell_cache=len(L.cache))

def max_profile_seed(base,L,V,meter,*,byte_cap=None):
    """Exact minimum actual code preserving maximal RAW profile over
    offered columns, conflict-guided subset search (not paid-global
    by itself). Higher-order conflict sets of tied optimal labels."""
    st=perf_counter();best=None;fee=None;seen=set();S=Counter();reason=None
    def visit(J,P):
        nonlocal best,fee
        K=frozenset(J)
        if K in seen:return
        seen.add(K);meter.charge('target_projection_nodes');meter.retain(len(seen));C=tuple(sorted(V[j][0]for j in J));f=len(Model(base,L.S,C,0,(),L.gate).wire())-len(base)
        if fee is not None and f>=fee or byte_cap is not None and f>byte_cap:return
        I=L.compatible(P)
        if I is None:
            # Fixed default and min row payload with any common
            # maximizing label. Output IDs have fixed physical width.
            G=groups(P);Y=[]
            for A in G:Y.append(set.intersection(*(set(L.opt[L.U[i]])for i in A)))
            for d in range(len(L.S.outputs)):
                R=[]
                for A,T in zip(G,Y):
                    if d not in T:R.append((tuple(c.at(L.E[A[0]])for c in C),min(T)))
                X=Model(base,L.S,C,d,tuple(sorted(R)),L.gate);q=len(X.wire())-len(base)
                if byte_cap is not None and q>byte_cap:continue
                if fee is None or q<fee:
                    if L.raw(X)!=L.oracle:raise AssertionError('max raw target')
                    best=X;fee=q;S['accepted']+=1
            return
        S['conflicts']+=1
        # Every compatible extension MUST split this conflict group
        # by at least one newly selected column; enumerate only those.
        for j,(c,Q)in enumerate(V):
            if j not in K and len({Q[i]for i in I})>1:visit(J+(j,),refine(P,Q))
    try:visit((),tuple(0 for e in L.E))
    except (Refuse,RecursionError)as e:reason=str(e)or'recursion refusal'
    return best,dict(S,complete=reason is None,reason=reason,bytes=fee,visited=len(seen),seconds=perf_counter()-st)
