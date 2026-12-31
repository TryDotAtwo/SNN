"""Learn unknown reusable typed finite operation tables from proper raw likelihood.
No supplied arithmetic interpretation. Causal plan prior and proper emitter bank
are explicit inputs; latent table, lexical states, and renderer indices are learned.
Fixed finite schema, exact search and honest partial upper, no unrestricted synthesis claim.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import product
from math import prod
import time,heapq

def uv(n):
    assert n>=0;b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def field(b):return uv(len(b))+b
class Reader:
    def __init__(self,b):self.b=b;self.i=0
    def take(self,n):
        assert n>=0 and self.i+n<=len(self.b);x=self.b[self.i:self.i+n];self.i+=n;return x
    def u(self):
        n=k=0
        while True:
            x=self.take(1)[0];n|=(x&127)<<k
            if x<128:return n
            k+=7
    def field(self):return self.take(self.u())

@dataclass(frozen=True)
class Leaf:
    raw:bytes
    sort:int
@dataclass(frozen=True)
class Call:
    symbol:int
    args:tuple
@dataclass(frozen=True)
class Operator:
    raw_name:bytes
    args:tuple
    out:int
@dataclass(frozen=True)
class Plan:
    weight:F
    term:object # Leaf/Call, or None means explicit base source
@dataclass(frozen=True)
class Observation:
    q:bytes
    plans:tuple
    reserve:F
    raw:bytes
    complete:bool=True
    multiplicity:int=1
    def __post_init__(self):
        assert 0<self.reserve<=1 and sum(p.weight for p in self.plans)==1
        assert all(p.weight>0 for p in self.plans) and self.multiplicity>0

class Schema:
    """Finite type dimensions, lexical table keys, and anonymous operator signatures.
    Every operation table entry, lexical embedding and renderer ID is a shared variable.
    Physical layout fixed-width payload; all unknown/unseen cells charged."""
    def __init__(self,dimensions,lexicon,operators,render_counts):
        self.dim=tuple(dimensions);self.lex=tuple(lexicon);self.ops=tuple(operators);self.render_counts=tuple(render_counts);self.sizes=[];self.names=[]
        T=len(self.dim);assert T and len(self.render_counts)==T and all(n>0 for n in (*self.dim,*self.render_counts))
        assert len(set(self.lex))==len(self.lex)
        assert len({o.raw_name for o in self.ops})==len(self.ops)
        self.E={};self.A={};self.R={}
        def var(name,n):
            i=len(self.sizes);self.names.append(name);self.sizes.append(n);return i
        for t,s in self.lex:
            assert 0<=t<T and isinstance(s,bytes)
            self.E[t,s]=var(('lex',t,s),self.dim[t])
        for j,o in enumerate(self.ops):
            assert all(0<=t<T for t in (*o.args,o.out))
            for a in product(*(range(self.dim[t])for t in o.args)):
                self.A[j,a]=var(('op',j,a),self.dim[o.out])
        for t,n in enumerate(self.dim):
            for x in range(n):self.R[t,x]=var(('renderer',t,x),self.render_counts[t])
        self.sizes=tuple(self.sizes);self.width=tuple((n-1).bit_length()for n in self.sizes)
    def type(self,t):
        if t is None:return None
        if isinstance(t,Leaf):
            assert 0<=t.sort<len(self.dim);return t.sort
        o=self.ops[t.symbol];assert len(t.args)==len(o.args)
        assert tuple(self.type(a)for a in t.args)==o.args
        return o.out
    def eval(self,t,x,memo=None):
        if t is None:return None
        memo={}if memo is None else memo
        if t in memo:return memo[t]
        if isinstance(t,Leaf):
            i=self.E.get((t.sort,t.raw));v=None if i is None else (t.sort,x[i])
        else:
            o=self.ops[t.symbol];a=tuple(self.eval(s,x,memo)for s in t.args)
            v=None if any(z is None for z in a)else (o.out,x[self.A[t.symbol,tuple(z[1]for z in a)]])
        memo[t]=v;return v
    def renderer(self,t,x):
        v=self.eval(t,x)
        return None if v is None else (v[0],x[self.R[v]])
    def header(self):
        b=bytearray(b'SAL1'+uv(len(self.dim)))
        for n,r in zip(self.dim,self.render_counts):b+=uv(n)+uv(r)
        b+=uv(len(self.lex))
        for t,a in self.lex:b+=uv(t)+field(a)
        b+=uv(len(self.ops))
        for o in self.ops:b+=field(o.raw_name)+uv(len(o.args))+b''.join(map(uv,o.args))+uv(o.out)
        return bytes(b)
    def wire(self,x):
        x=tuple(x);assert len(x)==len(self.sizes)and all(0<=v<n for v,n in zip(x,self.sizes))
        bit=0;z=0
        for a,b in zip(x,self.width):z|=a<<bit;bit+=b
        return self.header()+z.to_bytes((bit+7)//8,'little')
    @classmethod
    def load(cls,w):
        r=Reader(w);assert r.take(4)==b'SAL1';D=[];R=[]
        for _ in range(r.u()):D.append(r.u());R.append(r.u())
        L=[(r.u(),r.field())for _ in range(r.u())];O=[]
        for _ in range(r.u()):
            name=r.field();a=tuple(r.u()for _ in range(r.u()));O.append(Operator(name,a,r.u()))
        S=cls(D,L,O,R);z=int.from_bytes(r.take((sum(S.width)+7)//8),'little');X=[]
        for b,n in zip(S.width,S.sizes):
            x=z&((1<<b)-1);z>>=b;assert x<n;X.append(x)
        assert z==0 and r.i==len(w)and S.wire(X)==w
        return S,tuple(X)
    def possible(self,t,partial,memo,W):
        """Relax shared unknown table/lexical cells independently within a factor.
        Safe superset, never replace exact final likelihood; W lists potentially read vars."""
        if t is None:return frozenset((None,))
        if t in memo:return memo[t]
        def val(i):
            if i in partial:return (partial[i],)
            W.add(i);return range(self.sizes[i])
        if isinstance(t,Leaf):
            i=self.E.get((t.sort,t.raw));z={None}if i is None else {(t.sort,v)for v in val(i)}
        else:
            o=self.ops[t.symbol];z=set();A=[self.possible(a,partial,memo,W)for a in t.args]
            for a in product(*A):
                if any(x is None for x in a):z.add(None)
                else:z.update((o.out,v)for v in val(self.A[t.symbol,tuple(v[1]for v in a)]))
        z=frozenset(z);memo[t]=z;return z

class Atom:
    """Proper literal emitter; library bytes charged, not target supplied at inference."""
    def __init__(self,raw):self.raw=bytes(raw)
    def mass(self,q,h,complete):return F(h==self.raw if complete else self.raw.startswith(h))
    def wire(self):return b'A'+field(self.raw)
class CodeEmitter:
    """Proper VDC1 source (import optional). User-defined causal feature tags."""
    def __init__(self,code,tags):self.code=code;self.tags=tags
    def mass(self,q,h,complete):
        if complete:return self.code.p(self.tags(q),h)
        p=F(1);i=self.code.D.start;v=b'';K=self.code.maxk;Q=self.tags(q)
        for x in h:
            R=self.code.row(i,v,Q)
            if x not in R:return F(0)
            p*=R[x];i=self.code.D.rows[i][x];v=(v+bytes([x]))[-K:]if K else b''
        return p
    def wire(self):return b'V'+field(self.code.wire())
class Mixture:
    def __init__(self,components):
        self.components=tuple((F(a),e)for a,e in components if a)
        assert all(a>0 for a,e in self.components)and sum(a for a,e in self.components)==1
    def mass(self,q,h,complete):return sum((a*e.mass(q,h,complete)for a,e in self.components),F(0))
    def wire(self):return b'M'+uv(len(self.components))+b''.join(uv(a.numerator)+uv(a.denominator)+field(e.wire())for a,e in self.components)

class Problem:
    def __init__(self,base,emitters,observations,shared_wire=0):
        self.base=base;self.emitters=tuple(tuple(E)for E in emitters);self.obs=tuple(observations)
        # Shared parser/grammar has external actual byte ledger, not silently free.
        self.shared_wire=shared_wire
        self.cache={}
    def verify(self,S):
        assert S.render_counts==tuple(map(len,self.emitters))
        for O in self.obs:
            for p in O.plans:S.type(p.term)
    def event(self,obs_i,which):
        k=(obs_i,which)
        if k not in self.cache:
            O=self.obs[obs_i];E=self.base if which is None else self.emitters[which[0]][which[1]]
            y=E.mass(O.q,O.raw,O.complete);assert 0<=y<=1;self.cache[k]=y
        return self.cache[k]
    def pack(self,S,x):
        # Actual full serialized parameter payload; finite emitter/source bank may
        # be shared between candidates. Include every declared stored emitter.
        W=b'LAB1'+field(self.base.wire())+uv(len(self.emitters))
        for E in self.emitters:W+=uv(len(E))+b''.join(field(e.wire())for e in E)
        W+=field(S.wire(x))
        return W
    def bytes(self,S,x):return len(self.pack(S,x))+self.shared_wire
    @classmethod
    def load(cls,w,tags,observations=(),shared_wire=0):
        # Shared causal plan grammar and tag extractor are external declared ABI.
        r=Reader(w);assert r.take(4)==b'LAB1'
        def emitter(b):
            u=Reader(b);z=u.take(1)
            if z==b'A':e=Atom(u.field())
            elif z==b'V':
                from valid_code import Code
                e=CodeEmitter(Code.load(u.field()),tags)
            else:
                assert z==b'M';e=Mixture([(F(u.u(),u.u()),emitter(u.field()))for _ in range(u.u())])
            assert u.i==len(b)and e.wire()==b;return e
        B=emitter(r.field());E=[tuple(emitter(r.field())for _ in range(r.u()))for _ in range(r.u())]
        S,x=Schema.load(r.field());P=cls(B,E,observations,shared_wire);assert r.i==len(w)and P.pack(S,x)==w
        return P,S,x
    def probability(self,S,x,O):
        Q=O.q;b=self.base.mass(Q,O.raw,O.complete);p=O.reserve*b;memo={}
        for a in O.plans:
            z=S.renderer(a.term,x)
            v=b if z is None else self.emitters[z[0]][z[1]].mass(Q,O.raw,O.complete)
            p+=(1-O.reserve)*a.weight*v
        return p
    def components(self,S,x,q,plans,reserve):
        a=F(reserve);assert 0<a<=1 and sum(p.weight for p in plans)==1
        rev=defaultdict(F);rev[None]=a
        for p in plans:
            z=S.renderer(p.term,x);rev[z]+=(1-a)*p.weight
        return Mixture([(v,self.base if z is None else self.emitters[z[0]][z[1]])for z,v in rev.items()if v])
    def bounds(self,S,partial):
        lo=[];hi=[];reads=Counter()
        for i,O in enumerate(self.obs):
            b=self.event(i,None);l=u=O.reserve*b;memo={};W=set()
            for p in O.plans:
                V=S.possible(p.term,partial,memo,W);A=[]
                for z in V:
                    if z is None:A.append(b);continue
                    k=S.R[z]
                    if k in partial:choices=(partial[k],)
                    else:W.add(k);choices=range(S.sizes[k])
                    A.extend(self.event(i,(z[0],j))for j in choices)
                t=(1-O.reserve)*p.weight;l+=t*min(A);u+=t*max(A)
            lo.append(l);hi.append(u)
            if l!=u:
                for k in W:
                    if k not in partial and S.sizes[k]>1:reads[k]+=O.multiplicity
        return tuple(lo),tuple(hi),reads
    def score(self,S,x):
        return prod(self.probability(S,x,O)**O.multiplicity for O in self.obs)

def search(P,S,deadline=None,node_cap=None):
    """Exact bounded search fixed schema, count all maximizers when complete.
    Uniform fixed-width code => bytes constant within schema. Coarse partial
    possible-state bound allows independent completions; final exact replay.
    If limit, upper bound of unexplored disjoint boxes is retained."""
    P.verify(S)
    zeros=(0,)*len(S.sizes);best=P.score(S,zeros);winner=zeros
    count=0;vary=[set()for _ in S.sizes];nodes=0;pruned=0;terminal=0
    pending=[({},F(1))]
    def productv(v):return prod(x**O.multiplicity for x,O in zip(v,P.obs))
    def record(a,score):
        nonlocal best,winner,count,vary,terminal
        x=tuple(a.get(i,0)for i in range(len(S.sizes)));assert P.score(S,x)==score
        if score<best:return
        if score>best:best=score;count=0;vary=[set()for _ in S.sizes];winner=x
        if S.wire(x)<S.wire(winner):winner=x
        n=prod(S.sizes[i]for i in range(len(S.sizes))if i not in a)
        count+=n;terminal+=1
        for i in range(len(S.sizes)):vary[i].update((a[i],)if i in a else range(S.sizes[i]))
    while pending:
        if deadline is not None and time.perf_counter()>=deadline or node_cap is not None and nodes>=node_cap:break
        a,old=pending.pop();nodes+=1
        if old<best:pruned+=1;continue
        l,h,W=P.bounds(S,a);U=productv(h)
        if U<best:pruned+=1;continue
        L=productv(l)
        if L==U:
            record(a,L);continue
        if not W:raise AssertionError('nonconstant bound but no possible unknown read')
        # Deterministic heuristic, safe upper independent of choice.
        k=min(W,key=lambda j:(-W[j],S.sizes[j],j))
        for x in reversed(range(S.sizes[k])):pending.append(({**a,k:x},U))
    upper=max([best]+[u for _,u in pending]);return dict(best=best,assignment=winner,complete=not pending,upper=upper,
        optimum_count=count if not pending else None,values=tuple(tuple(sorted(z))for z in vary)if not pending else None,
        nodes=nodes,pruned=pruned,terminal_boxes=terminal,pending=len(pending),bytes=P.bytes(S,winner))

def choose_schema(P,schemas,wire_cap,deadline=None,node_cap=None):
    """Finite offered schema/architecture menu; physical code+exact likelihood.
    A capped search is not exact exclusion. Return best actual and unresolved upper."""
    best=None;unresolved=[];records=[]
    for S in schemas:
        n=P.bytes(S,(0,)*len(S.sizes))
        if n>wire_cap:continue
        if deadline is not None and time.perf_counter()>=deadline:
            unresolved.append(F(1,1<<(8*n)));continue
        r=search(P,S,deadline,node_cap);z=r['best']/(1<<(8*n));u=r['upper']/(1<<(8*n))
        records.append(r)
        if best is None or z>best[0]:best=z,S,r
        if not r['complete']:unresolved.append(u)
    if best is None:return None,records,max(unresolved,default=F(0))
    return best,records,max([best[0],*unresolved])

def mode(source,q,byte_alphabet=range(256),cap=None):
    """Exact complete finite-string MAP, or honest unresolved prefix upper.
    Proper source contract: all mass eventually finite STOP; no target list."""
    H=[(-F(1),b'')];best=None;p=F(0);n=0
    while H:
        U=-H[0][0]
        if U<p:break
        if cap is not None and n>=cap:return best,p,U,False,n
        a,h=heapq.heappop(H);n+=1;t=source.mass(q,h,True)
        if t>p or t==p and t and(best is None or h<best):best,p=h,t
        z=t
        for x in byte_alphabet:
            v=h+bytes([x]);e=source.mass(q,v,False);z+=e
            if e and e>=p:heapq.heappush(H,(-e,v))
        assert z==-a
    return best,p,p,True,n

def selftest():
    from valid_code import DFA,Code
    # Arbitrary proper code grammar; no numeric semantics.
    D=DFA([{97:1,98:1},{}],{1});B=CodeEmitter(Code(D,{(0,b'',b''):(1,(1,1)),(1,b'',b''):(0,(1,))}),lambda q:b'')
    E=[Atom(b'a'),Atom(b'b')]
    L=[(0,b'x'),(0,b'y')];O=[Operator(b'opaque', (0,0),0)]
    S=Schema([2],L,O,[2]);x=Leaf(b'x',0);y=Leaf(b'y',0)
    call=lambda a,b:Call(0,(a,b))
    # Unknown operator table and lexical/emitter permutations. No actual semantic rule is supplied.
    # Construct raw prefix grammar with ambiguous order; observed raw target only used in likelihood.
    forms=[(x,b'a'),(y,b'b'),(call(x,x),b'b'),(call(x,y),b'a'),
           (call(y,x),b'b'),(call(y,y),b'b'),(call(call(x,x),y),b'b')]
    X=[]
    for i,(t,s)in enumerate(forms):
        if isinstance(t,Call)and t.args[0]!=t.args[1]:
            alt=Call(t.symbol,tuple(reversed(t.args)));P=(Plan(F(3,4),t),Plan(F(1,4),alt))
        else:P=(Plan(F(1),t),)
        X.append(Observation(b'raw'+bytes([i]),P,F(1,16),s,multiplicity=9))
    P=Problem(B,(E,),X)
    R=search(P,S);allv=[(P.score(S,a),a)for a in product(*(range(n)for n in S.sizes))]
    best=max(v for v,a in allv);M=[a for v,a in allv if v==best]
    assert R['complete']and R['best']==best and R['optimum_count']==len(M)
    U,S1=Schema.load(S.wire(R['assignment']));assert U.wire(S1)==S.wire(R['assignment'])
    P0,S0,T0=Problem.load(P.pack(S,R['assignment']),lambda q:b'',X);assert P0.score(S0,T0)==R['best']
    # Actual proper causal raw source and unseen compositional query (constructed only).
    q=b'constructed composition';plans=(Plan(F(1),call(call(x,y),x)),)
    C=P.components(S,R['assignment'],q,plans,F(1,16))
    w,p,u,ok,n=mode(C,q,range(97,99));assert ok and p==C.mass(q,w,True)
    # Missing evidence must retain ambiguous unknown cells and code-bound partial status.
    J=search(Problem(B,(E,),X[:2]),S);assert J['complete']and J['optimum_count']>R['optimum_count']
    H=search(P,S,node_cap=3);assert not H['complete']and H['best']<=best<=H['upper']
    S0=Schema([1],L,O,[2]);A,RR,U=choose_schema(P,[S0,S],10000);assert A and U==A[0]
    return dict(vars=len(S.sizes),exhaustive=len(allv),exact_nodes=R['nodes'],pruned=R['pruned'],maximizers=R['optimum_count'],underobserved_maximizers=J['optimum_count'],wire=len(S.wire(R['assignment'])),model_full_wire=R['bytes'],mode_cert=True,capped_bound=True)
if __name__=='__main__':print(selftest())
