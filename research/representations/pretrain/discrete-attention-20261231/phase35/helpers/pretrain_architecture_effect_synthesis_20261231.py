"""Exact finite event-effect representation for raw emitted chunks and
costed tied value-transform synthesis. No arbitrary output literal length.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter,deque
from math import prod
from itertools import product
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_architecture_common_column_20261231 import RewardObserver,Transform,Column,Use,Predicate

def var(n):
    a=[]
    while n>=128:a.append((n&127)|128);n>>=7
    return bytes(a+[n])
def literal_wire(w):return var(len(w))+bytes(w)
def minimize(rows,rewards,starts):
    # Reachable Moore quotient for actual terminal reward (or exact
    # event vector, if user supplies tuple rewards).
    R=set(starts);Q=list(R)
    for q in Q:
        for a in rows[q]:
            if a not in R:R.add(a);Q.append(a)
    Q=sorted(R)
    def blocks(keys):
        D={};return {q:D.setdefault(keys(q),len(D))for q in Q}
    C=blocks(lambda q:rewards[q])
    while True:
        D=blocks(lambda q:(C[q],tuple(C[j]for j in rows[q])))
        if len(set(D.values()))==len(set(C.values())):C=D;break
        C=D
    r=[None]*len(set(C.values()));g=r.copy()
    for q,i in C.items():r[i]=tuple(C[j]for j in rows[q]);g[i]=rewards[q]
    return tuple(r),tuple(g),tuple(C[q]for q in starts),C

class EffectSpace:
    def __init__(self,observers,max_effects=None,alphabet=range(256),max_literal_bytes=None):
        # Full actual event observer union; alphabet restriction is explicit
        # native code contract, default all raw bytes.
        self.observers=tuple(observers);self.alphabet=tuple(sorted(set(alphabet)))
        assert self.alphabet and all(isinstance(x,int)and 0<=x<256 for x in self.alphabet)
        assert max_effects is None or isinstance(max_effects,int) and max_effects>=1
        assert max_literal_bytes is None or isinstance(max_literal_bytes,int)and max_literal_bytes>=0
        rows=[];reward=[];starts=[];at=0
        for A in self.observers:
            starts.append(at+A.start)
            rows.extend(tuple(at+A.step(q,a)for a in range(256))for q in range(A.n))
            reward.extend(A.reward);at+=A.n
        assert starts
        self.original_states=len(rows);self.rows,self.reward,self.starts,self.classes=minimize(rows,reward,starts)
        self.n=len(self.rows);I=tuple(range(self.n));letters={}
        for x in self.alphabet:letters.setdefault(tuple(row[x]for row in self.rows),x)
        self.letters=tuple(sorted(((x,e)for e,x in letters.items()),key=lambda z:z[0]))
        self.moving=tuple(i for i,row in enumerate(self.rows)if any(row[x]!=i for x in self.alphabet))
        alive=set(self.moving);D={I:b''};Q=deque([I]);work=0;complete=True
        while Q:
            e=Q.popleft();w=D[e]
            if not any(e[i] in alive for i in self.moving):continue
            if max_literal_bytes is not None and len(w)>=max_literal_bytes:continue
            for x,f in self.letters:
                g=tuple(f[i]for i in e);work+=1
                if g in D:continue
                if max_effects is not None and len(D)>=max_effects:complete=False;break
                D[g]=w+bytes([x]);Q.append(g)
            if not complete:break
        self.reps=D;self.complete=complete;self.words=tuple(sorted(D.values(),key=lambda w:(len(w),w)))
        self.stats={'original_states':self.original_states,'quotient_states':self.n,'letter_effects':len(self.letters),'effect_count':len(D),'work':work,'max_representative':max(map(len,self.words),default=0),'complete':complete,'literal_cap':max_literal_bytes}
    def effect(self,w):
        e=tuple(range(self.n))
        for x in w:
            assert x in self.alphabet
            e=tuple(self.rows[i][x]for i in e)
        return e
    def representative(self,w):return self.reps.get(self.effect(w))

@dataclass(frozen=True)
class Copy:
    pass
COPY=Copy()
@dataclass(frozen=True)
class Template:
    start:int
    rows:tuple
    final:tuple
    slots:int
    def __post_init__(self):
        n=len(self.rows);assert 0<=self.start<n and len(self.final)==n and self.slots>=0
        def ok(w,copy):
            return isinstance(w,bytes)or isinstance(w,int)and 0<=w<self.slots or copy and isinstance(w,Copy)
        assert all(len(R)==256 and all(0<=q<n and ok(w,True)for q,w in R)for R in self.rows)
        assert all(ok(w,False)for w in self.final)
    def materialize(self,words):
        assert len(words)==self.slots and all(isinstance(w,bytes)for w in words)
        def f(w,x=None):return bytes([x])if isinstance(w,Copy)else words[w]if isinstance(w,int)else w
        return Transform(self.start,tuple(tuple((q,f(w,x))for x,(q,w)in enumerate(R))for R in self.rows),tuple(f(w)for w in self.final))
    def wire(self,words):
        assert len(words)==self.slots
        def tok(w):
            if isinstance(w,Copy):return b'\x02'
            if isinstance(w,int):return b'\x01'+var(w)
            return b'\x00'+literal_wire(w)
        def entry(q,w):return var(q)+tok(w)
        a=bytearray(b'OPM1')+var(len(self.rows))+var(self.start)+var(self.slots)
        for R in self.rows:
            n=Counter(R);q,w=min(n,key=lambda v:(-n[v],entry(*v)));v=(q,w)
            a+=entry(*v);ex=[i for i,r in enumerate(R)if r!=v];a+=var(len(ex))
            for i in ex:a+=bytes([i])+entry(*R[i])
        for w in self.final:a+=tok(w)
        for w in words:a+=literal_wire(w)
        return bytes(a)
    def slot_order(self):
        C=Counter(w for R in self.rows for q,w in R if isinstance(w,int));C.update(w for w in self.final if isinstance(w,int))
        return tuple(sorted(range(self.slots),key=lambda j:(-C[j],j)))

def unpack_template(cp):
    b=bytes(cp);assert b[:4]==b'OPM1';i=4
    def take(n):
        nonlocal i
        v=b[i:i+n];assert len(v)==n;i+=n;return v
    def uint():
        n=0;k=0
        while True:
            x=take(1)[0];n|=(x&127)<<k
            if x<128:return n
            k+=7
    def literal():return take(uint())
    def token():
        x=take(1)[0]
        if x==0:return literal()
        if x==1:return uint()
        if x==2:return COPY
        raise ValueError('native output token')
    def entry():return uint(),token()
    n=uint();start=uint();slots=uint();R=[]
    for _ in range(n):
        row=[entry()]*256;seen=set()
        for _ in range(uint()):
            x=take(1)[0];assert x not in seen;seen.add(x);row[x]=entry()
        R.append(tuple(row))
    T=Template(start,tuple(R),tuple(token()for _ in range(n)),slots)
    words=tuple(literal()for _ in range(slots));assert i==len(b)and T.wire(words)==b
    return T,words

class RelaxedSignature:
    """Unknown output chunk choices may vary across every application,
    byte position and starting observer state. Fixed deterministic
    controller topology. This is an upper relaxation of shared tied table.
    """
    def __init__(self,A,ops,predicates):
        # ops item = (fixed Transform) or (Template,partial tuple,all options)
        self.A=A;self.ops=tuple(ops);self.predicates=tuple(predicates)
        self.identity=tuple((self.start(o),tuple((q,)for q in A.moving))for o in ops),tuple(p.start for p in predicates)
    @staticmethod
    def start(o):return o.start if isinstance(o,Transform)else o[0].start
    def choices(self,o,q,x):
        if isinstance(o,Transform):
            if x is None:return ((q,o.final[q]),)
            a,b=o.rows[q][x];return ((a,b),)
        T,P,W=o
        if x is None:a,w=q,T.final[q]
        else:a,w=T.rows[q][x]
        if isinstance(w,int):c=W if P[w] is None else (P[w],)
        elif isinstance(w,Copy):c=(bytes([x]),)
        else:c=(w,)
        return tuple((a,b)for b in c)
    def next_effect(self,e,x):
        O,P=e;Q=[]
        for (q,m),o in zip(O,self.ops):
            c=self.choices(o,q,x);a=c[0][0];assert all(z==a for z,w in c)
            Q.append((a,tuple(tuple(sorted({self.A.emit(v,w)for v in R for j,w in c}))for R in m)))
        return tuple(Q),tuple(p.rows[q][x]for p,q in zip(self.predicates,P))
    def effect(self,w):
        e=self.identity
        for x in w:e=self.next_effect(e,x)
        return e
    def same(self,o):return self is o
    def test(self,e,p):return e[1][p]in self.predicates[p].accepted
    def outputs(self,e,k,q):
        if q not in self.A.pos:return (q,)
        s,m=e[0][k];c=self.choices(self.ops[k],s,None)
        return tuple(sorted({self.A.emit(v,w)for v in m[self.A.pos[q]]for a,w in c}))

def relaxed_upper(sources,P,ops,predicates,events,limits=None,allocation_cap=None):
    """Exact clairvoyant upper for fixed program/sources and partially
    shared transform outputs. Unknown chunk choices can adapt to full
    bound value colors and each stochastic branch, then max continuation.
    On cap, caller must use a separate valid coarse upper (not partial).
    """
    A=RewardObserver(events);S=RelaxedSignature(A,ops,predicates);sources=tuple(sources);m=len(sources);limits=limits or {}
    B=[];color=[];pmf=[];counts=[]
    for G in P.groups:
        K=tuple(sum(P.types[j]==t for j in G.labels)for t in range(m))
        if G.distinct:
            b=L.Bank(sources,K,S,G.forbidden,limits)
            if not b.Z:raise ValueError('semantic unavailable')
            B.append(b);color.append(b.colors);pmf.append(None);counts.append((0,)*(m*len(b.colors)))
        else:
            B.append(None);D={};Cset=set()
            for t,k in enumerate(K):
                if not k:continue
                a=tuple(int(i==t)for i in range(m));d,_=L.moment(sources,a,S,G.forbidden,**limits);z=sum(d.values(),F(0))
                if not z:raise ValueError('semantic unavailable')
                D[t]={c:w/z for c,w in d.items()};Cset.update(d)
            c=tuple(sorted(Cset));color.append(c);pmf.append({t:{i:d.get(v,F(0))for i,v in enumerate(c)if d.get(v,F(0))}for t,d in D.items()});counts.append(())
    weight=F(0);bound=F(0);visits=0;leaves=0
    def dp(R):
        V=[None]*len(P.nodes)
        for i in range(len(P.nodes)-1,-1,-1):
            N=P.nodes[i];bits=sum(int(S.test(R[j],p))<<k for k,(j,p)in enumerate(N.tests));c=N.cases[bits]
            W=[]
            for q in range(A.n):
                v=c.final*A.reward[q]
                for e in c.edges:
                    if not e.weight:continue
                    D={q}
                    for x in e.emits:
                        if isinstance(x,bytes):D={A.emit(a,x)for a in D}
                        else:D={b for a in D for b in S.outputs(R[x.label],x.operation,a)}
                    v+=e.weight*max(V[e.dst][a]for a in D)
                W.append(v)
            V[i]=W
        return V[0][A.start]
    def visit(j,R,K,w):
        nonlocal bound,weight,visits,leaves
        visits+=1
        if allocation_cap is not None and visits>allocation_cap:raise L.Limit('color allocation cap')
        if j==len(P.types):
            for g,b in enumerate(B):
                if b is not None:w*=b.completion(K[g])/b.Z
            if w:bound+=w*dp(R);weight+=w;leaves+=1
            return
        g=P.where[j];t=P.types[j];b=B[g]
        for i,c in enumerate(color[g]):
            if b is None:
                z=pmf[g][t].get(i,F(0))
                if z:visit(j+1,R+(c,),K,w*z)
            else:
                v=K[g];q=i*m+t;u=v[:q]+(v[q]+1,)+v[q+1:]
                if b.E[c].get(u[i*m:(i+1)*m],F(0)):visit(j+1,R+(c,),K[:g]+(u,)+K[g+1:],w)
    visit(0,(),tuple(counts),F(1));assert weight==1
    return bound,dict(color_allocation_visits=visits,color_tuple_leaves=leaves)

@dataclass
class Context:
    sources:tuple
    program:object
    operations:tuple # one entry None designates learned/shared template
    predicates:tuple
    events:dict

def synthesize(T,contexts,eta,incumbent=None,max_effects=None,work_cap=None,limits=None,allocation_cap=None,alphabet=range(256),max_literal_bytes=None,wire_cap=None):
    """Exact branch-and-bound over all observable output chunk effects for
    a declared finite controller skeleton; actual additive private wire.
    Unknown effect closure/candidate evaluations never certify optimality.
    """
    A=[RewardObserver(c.events)for c in contexts]
    eta=F(eta);assert eta>=0
    assert wire_cap is None or isinstance(wire_cap,int)and wire_cap>=0
    gross=sum((a.range()[1]for a in A),F(0));minfee=len(T.wire((b'',)*T.slots))
    # Actual wire bound from explicit resource or price/incumbent; no
    # assumed arbitrary maximum chunk length. Any omitted candidate
    # cannot beat the already available incumbent.
    if incumbent is not None and eta:
        cap=(gross-F(incumbent))//eta
        wire_cap=cap if wire_cap is None else min(wire_cap,cap)
    if wire_cap is not None and wire_cap<minfee:
        return dict(best=None,score=None if incumbent is None else F(incumbent),upper=None if incumbent is None else F(incumbent),status='infeasible_declared'if incumbent is None else 'optimal_declared',stats={'wire_cap':wire_cap,'minimum_wire':minfee})
    if wire_cap is not None and T.slots:
        lo=0;hi=wire_cap-minfee
        while lo<hi:
            d=(lo+hi+1)//2
            if len(var(d))+d-1<=wire_cap-minfee:lo=d
            else:hi=d-1
        max_literal_bytes=lo if max_literal_bytes is None else min(max_literal_bytes,lo)
    M=EffectSpace(A,max_effects,alphabet,max_literal_bytes)
    assert all(c.operations.count(None)==1 for c in contexts)
    W=M.words;order=T.slot_order();best=None;score=None if incumbent is None else F(incumbent);n=0;pruned=0;unknown=[];caps=0;exact=0;coarse=0
    # Wire lower bound empty representatives for all unassigned slots.
    def cost(P):return len(T.wire(tuple(b''if w is None else w for w in P)))
    def value(P):
        nonlocal exact
        t=T.materialize(P);r=F(0)
        for c in contexts:
            op=tuple(t if x is None else x for x in c.operations)
            z=Column(c.sources,c.program,op,c.predicates).price(c.events,limits=limits or {})
            if z['status']!='exact':return None
            r+=z['reward']
        exact+=1
        return r-eta*len(T.wire(P))
    def upper(P):
        nonlocal coarse
        u=F(0)
        for c,a in zip(contexts,A):
            op=tuple((T,P,W)if x is None else x for x in c.operations)
            try:z,_=relaxed_upper(c.sources,c.program,op,c.predicates,c.events,limits,allocation_cap);u+=z
            except L.Limit:coarse+=1;u+=a.range()[1]
        return u-eta*cost(P)
    # Complete effect closure is necessary for the relaxed option union to
    # dominate all arbitrary chunks. If incomplete, use global reward bound
    # for unresolved missing classes; explored classes remain valid lower.
    root=(None,)*T.slots;global_hi=sum((a.range()[1]for a in A),F(0))-eta*cost(root)
    if not M.complete:unknown.append(global_hi)
    stack=[root]
    while stack:
        P=stack.pop()
        if work_cap is not None and n>=work_cap:
            unknown.append(global_hi);caps+=len(stack)+1;break
        n+=1
        if wire_cap is not None and cost(P)>wire_cap:pruned+=1;continue
        if None not in P:
            r=value(P)
            if r is None:unknown.append(sum((a.range()[1]for a in A),F(0))-eta*cost(P));continue
            if score is None or r>score:score=r;best=P
            continue
        u=upper(P)
        if score is not None and u<=score:pruned+=1;continue
        j=next(j for j in order if P[j] is None)
        for w in reversed(W):stack.append(P[:j]+(w,)+P[j+1:])
    h=max(unknown+[score]if score is not None else unknown,default=None)
    return {'best':best,'score':score,'upper':h,'status':'optimal_declared'if score is not None and h==score else 'unresolved','stats':{'effects':M.stats,'nodes':n,'pruned':pruned,'unknown':len(unknown),'capped_frontier':caps,'exact_complete':exact,'coarse_bounds':coarse,'wire_cap':wire_cap}}

def test_effect():
    import random,time,json
    from pretrain_architecture_common_column_20261231 import finite_source,Program,Node,Case,Edge,Group,identity
    R=random.Random(20261231);checks=0;stats=[]
    for rep in range(12):
        E={}
        for k in range(8):
            w=bytes(R.randrange(3)for _ in range(R.randrange(5)))
            E[['prefix','stop'][R.randrange(2)],w]=F(R.randrange(-3,4))
        A=RewardObserver(E);M=EffectSpace([A],alphabet=range(3))
        assert M.complete
        D={}
        for n in range(7):
            for w in product(range(3),repeat=n):
                w=bytes(w);e=M.effect(w);r=M.representative(w);assert r is not None and len(r)<=n and M.effect(r)==e
                if e not in D:D[e]=w
                assert len(D[e])==len(r)
                checks+=1
        assert len(D)==len(M.words)
        # Every event-trie effect representative <= maximum event depth+1.
        depth=max((len(w)for k,w in E),default=0)
        assert max(map(len,M.words))<=depth+1
        stats.append(M.stats)
    # Shared tied output chunks, repeated transformed raw binding and
    # latent regular switching, exact finite prior. No quality claim.
    X=finite_source({b'a':F(3),b'b':F(2),b'ab':F(1)})[0]
    Y=L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
    P=Program((0,1),(Group((0,1),True),),(Node(((0,0),),(Case(F(0),(Edge(1,F(1),(Use(0),b':',Use(1,1))),)),Case(F(0),(Edge(1,F(1),(Use(0),b':',Use(0))),)))),Node((),(Case(F(1),()),))),2,1)
    pred=Predicate(0,((1,)*256,(0,)*256),frozenset({1}))
    T=Template(0,(tuple((0,0 if x==97 else 1 if x==98 else COPY)for x in range(256)),),(b'',),2)
    events={('prefix',b'x'):F(1),('stop',b'x:x'):F(3),('stop',b'y:y'):F(2),('prefix',b'xy:'):F(-2),('stop',b'zz:'):F(4)}
    ctx=Context((X,Y),P,(None,identity()),(pred,),events);M=EffectSpace([RewardObserver(events)])
    eta=F(1,10) # declared toy objective units, not tuned model threshold
    st=time.perf_counter();result=synthesize(T,[ctx],eta);tt=time.perf_counter()-st
    ref={};st=time.perf_counter()
    for a,b in product(M.words,repeat=2):
        t=T.materialize((a,b));r=Column((X,Y),P,(t,identity()),(pred,)).price(events)
        assert r['status']=='exact';ref[a,b]=r['reward']-eta*len(T.wire((a,b)))
    dt=time.perf_counter()-st
    assert result['status']=='optimal_declared'and result['score']==max(ref.values())
    # Every partial upper dominates all actual tied completions; complete
    # singleton choice has no relaxation gap.
    for a in M.words:
        u,_=relaxed_upper((X,Y),P,((T,(a,None),M.words),identity()),(pred,),events)
        assert all(u-eta*len(T.wire((a,b'')))>=ref[a,b]for b in M.words);checks+=1
    assert unpack_template(T.wire(result['best']))==(T,result['best']);checks+=1
    C=synthesize(T,[ctx],eta,incumbent=result['score']);assert C['status']=='optimal_declared'and C['score']==result['score'];checks+=1
    D=synthesize(T,[ctx],eta,wire_cap=len(T.wire((b'',b'')))-1);assert D['status']=='infeasible_declared';checks+=1
    a,b=result['best'];u,_=relaxed_upper((X,Y),P,((T,(a,b),M.words),identity()),(pred,),events)
    assert u-eta*len(T.wire((a,b)))==result['score'];checks+=1
    return {'effect_checks':checks,'random_max_effect_count':max(x['effect_count']for x in stats),'synthesis':{**result,'best':[x.hex()for x in result['best']],'score':str(result['score']),'upper':str(result['upper'])},'brute_all_effect_assignments':len(ref),'synthesis_seconds':tt,'strong_brute_seconds':dt,'wire_bytes':len(T.wire(result['best']))}
if __name__=='__main__':
 import json
 print(json.dumps(test_effect(),sort_keys=True))
