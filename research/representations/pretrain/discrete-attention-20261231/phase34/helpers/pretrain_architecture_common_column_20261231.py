"""Common exact typed raw program column: old archive/finite native outputs
and infinite lexical sources, independent or joint distinct allocation,
finite value transforms/regular predicates, exact signed event observer.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import prod
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as FP
from math import factorial

class RewardObserver:
    """Finite raw-prefix trie. Terminal reward=sum signed cylinder events."""
    def __init__(self,events):
        self.events=tuple(sorted((kind,bytes(w),F(c))for (kind,w),c in events.items()if c))
        T=[{}];P=[F(0)];C=[F(0)]
        for kind,w,c in self.events:
            assert kind in ('prefix','stop')
            q=0
            for x in w:
                if x not in T[q]:T[q][x]=len(T);T.append({});P.append(F(0));C.append(F(0))
                q=T[q][x]
            if kind=='prefix':P[q]+=c
            else:C[q]+=c
        S=P.copy()
        for q,a in enumerate(T):
            for j in a.values():S[j]+=S[q]
        self.moving=tuple(range(len(T)));self.pos={q:q for q in self.moving};self.start=0
        self.sinks={};self.reward=[a+b for a,b in zip(S,C)];self.rows=[]
        for q,a in enumerate(T):
            if S[q]not in self.sinks:self.sinks[S[q]]=len(self.reward);self.reward.append(S[q])
            self.rows.append(tuple(a.get(x,self.sinks[S[q]])for x in range(256)))
        self.n=len(self.reward)
    def step(self,q,x):return self.rows[q][x]if q<len(self.rows)else q
    def emit(self,q,w):
        for x in w:q=self.step(q,x)
        return q
    def same(self,o):return type(o)is RewardObserver and self.events==o.events
    def score(self,O):return sum((self.reward[q]*w for q,w in O.items()),F(0))
    def range(self):return min(self.reward),max(self.reward)

@dataclass(frozen=True)
class Transform:
    start:int
    rows:tuple # each state has 256 entries (new state, emitted raw bytes)
    final:tuple # final output suffix per state
    def __post_init__(self):
        n=len(self.rows);assert len(self.final)==n and 0<=self.start<n
        assert all(isinstance(w,bytes)for w in self.final)
        assert all(len(a)==256 and all(isinstance(q,int)and 0<=q<n and isinstance(w,bytes)for q,w in a)for a in self.rows)
    def apply(self,w):
        q=self.start;o=[]
        for x in w:q,z=self.rows[q][x];o.append(z)
        return b''.join(o)+self.final[q]
def identity():return Transform(0,(tuple((0,bytes([x]))for x in range(256)),),(b'',))
@dataclass(frozen=True)
class Predicate:
    start:int
    rows:tuple
    accepted:frozenset
    def __post_init__(self):
        n=len(self.rows);assert 0<=self.start<n and self.accepted<=frozenset(range(n))
        assert all(len(a)==256 and all(isinstance(q,int)and 0<=q<n for q in a)for a in self.rows)
    def apply(self,w):
        q=self.start
        for x in w:q=self.rows[q][x]
        return q in self.accepted

class Signature:
    """Finite observer coefficient color for all declared future uses.
    Tracks actual transform state+effect and raw predicate state. No value
    is replaced by just a color when a future operation isn't represented.
    """
    def __init__(self,observer,ops,predicates=()):
        self.A=observer;self.ops=tuple(ops);self.predicates=tuple(predicates)
        self.identity=(tuple((o.start,tuple(observer.moving))for o in self.ops),tuple(p.start for p in self.predicates))
    def next_effect(self,e,x):
        Z=[];Q,P=e
        for (q,m),o in zip(Q,self.ops):
            r,w=o.rows[q][x];Z.append((r,tuple(self.A.emit(v,w)for v in m)))
        return tuple(Z),tuple(p.rows[q][x]for p,q in zip(self.predicates,P))
    def effect(self,w):
        e=self.identity
        for x in w:e=self.next_effect(e,x)
        return e
    def transformed(self,e,operation,q):
        s,m=e[0][operation]
        v=m[self.A.pos[q]]if q in self.A.pos else q
        return self.A.emit(v,self.ops[operation].final[s])
    def test(self,e,p):return e[1][p]in self.predicates[p].accepted
    def same(self,o):
        return type(o)is Signature and self.A.same(o.A)and self.ops==o.ops and self.predicates==o.predicates

def weighted_source(initial,edges,final,order):
    """Positive finite weighted DAG (possibly hidden/epsilon). Normalize with
    exact backward completion; eliminate hidden arcs until first byte/STOP.
    Returns proper epsilon-free lexical source and unnormalized mass.
    """
    n=len(edges);assert len(final)==n and sorted(order)==list(range(n))
    rank={i:j for j,i in enumerate(order)}
    assert all(F(w)>=0 for w in initial.values())and all(F(w)>=0 for w in final)
    Z=[F(0)]*n
    for i in reversed(order):
        Z[i]=F(final[i])
        for j,x,w in edges[i]:
            assert rank[j]>rank[i] and (x is None or isinstance(x,int)and 0<=x<256)and F(w)>=0
            Z[i]+=F(w)*Z[j]
    z=sum((F(w)*Z[i]for i,w in initial.items()),F(0))
    if not z:return None,z
    live=[i for i in order if Z[i]>0];ix={i:j for j,i in enumerate(live)}
    T={};E={}
    for i in reversed(order):
        if i not in ix:continue
        t=F(final[i]);R=defaultdict(F)
        # Unnormalized hidden closure to the first raw event. For visible
        # edge attach complete destination mass; for epsilon integrate its
        # raw event weights, then normalize by Z_i.
        for j,x,w in edges[i]:
            w=F(w)
            if not w or j not in ix:continue
            if x is None:
                t+=w*T[j]
                for a,v in E[j].items():R[a]+=w*v
            else:R[x,j]+=w*Z[j]
        assert t+sum(R.values(),F(0))==Z[i]
        T[i]=t;E[i]=dict(R)
    A=tuple(F(initial.get(i,0))*Z[i]/z for i in live)
    stop=tuple(T[i]/Z[i]for i in live)
    R=tuple(tuple((x,ix[j],w/Z[i])for (x,j),w in E[i].items()if w)for i in live)
    return L.Source(A,stop,R),z

def finite_source(weights):
    T=[{}];end=[F(0)]
    for w,m in weights.items():
        m=F(m);assert m>=0
        q=0
        for x in bytes(w):
            if x not in T[q]:T[q][x]=len(T);T.append({});end.append(F(0))
            q=T[q][x]
        end[q]+=m
    return weighted_source({0:F(1)},[[(j,x,F(1))for x,j in R.items()]for R in T],end,list(range(len(T))))
def archive_source(C,j):
    # C is existing Bindings(raw, sources); source j stationary
    # weighted matrix+occurrence counts at actual causal cutoff.
    x=C.src[j];m=x.M.n;n=len(C.A.l);E=[[]for _ in range(n*m)];T=[F(0)]*(n*m)
    for a in C.order:
        for q in range(m):
            T[a*m+q]=F(C.count[x.cut][a])*F(x.u[q])if a else F(0)
        for b,c in C.A.to[a].items():
            for q,r,w,ft in x.M.E.get(b,()):
                E[a*m+q].append((c*m+r,b,F(w)))
    return weighted_source({q:F(w)for q,w in enumerate(x.v)},E,T,[a*m+q for a in C.order for q in range(m)])
def factor_source(C,j):
    # Convert fully compiled arbitrary finite weighted relation output j.
    # Source probability only, not additive parameter moments.
    if C.graph is None:raise ValueError('factor graph not compiled')
    I,E,T,Z,O=C.graph
    assert all(sum(a==j for a,x in emit)<=1 for R in E for q,emit,w in R), 'one visible byte per edge required'
    return weighted_source({i:w[0]for i,w in I.items()},
       [[(q,next((x for a,x in emit if a==j),None),w[0])for q,emit,w in R]for R in E],
       [w[0]for w in T],O)
def mixture_source(S,p):
    S=tuple(S);p=tuple(map(F,p));assert len(S)==len(p)and sum(p)==1 and min(p)>=0
    a=[];t=[];E=[];at=0
    for s,w in zip(S,p):
        if not w:continue
        a.extend(w*x for x in s.alpha);t.extend(s.stop)
        E.extend(tuple((x,at+j,q)for x,j,q in row)for row in s.edges);at+=s.n
    return L.Source(tuple(a),tuple(t),tuple(E))
def markov_source(base):
    # Actual positive raw Markov provider with EOS id256 and BOS256.
    return L.Source(tuple(F(i==256)for i in range(257)),tuple(base.token(i,256)for i in range(257)),
        tuple(tuple((x,x,base.token(i,x))for x in range(256))for i in range(257)))

@dataclass(frozen=True)
class Use:
    label:int
    operation:int=0
@dataclass(frozen=True)
class Edge:
    dst:int
    weight:F
    emits:tuple
@dataclass(frozen=True)
class Case:
    final:F
    edges:tuple
@dataclass(frozen=True)
class Node:
    tests:tuple # (binder label, predicate index)
    cases:tuple # bit mask of tests; all row probabilities normalized for every case
@dataclass(frozen=True)
class Group:
    labels:tuple
    distinct:bool
    forbidden:tuple=()
class Program:
    def __init__(self,types,groups,nodes,nops,npred):
        self.types=tuple(types);self.groups=tuple(groups);self.nodes=tuple(nodes);m=len(types);n=len(nodes)
        assert n>0 and sorted(j for G in groups for j in G.labels)==list(range(m))
        assert all(isinstance(t,int)and t>=0 for t in types)
        self.where={j:g for g,G in enumerate(groups)for j in G.labels}
        self.future=[0]*n
        for i in range(n-1,-1,-1):
            v=nodes[i];assert len(v.cases)==1<<len(v.tests)
            U=0
            for j,p in v.tests:assert 0<=j<m and 0<=p<npred;U|=1<<j
            for c in v.cases:
                assert isinstance(c.final,F)and c.final>=0 and c.final+sum(e.weight for e in c.edges)==1
                for e in c.edges:
                    assert isinstance(e.weight,F)and e.weight>=0 and i<e.dst<n
                    U|=self.future[e.dst]
                    for x in e.emits:
                        assert isinstance(x,bytes)or isinstance(x,Use)and 0<=x.label<m and 0<=x.operation<nops
                        if isinstance(x,Use):U|=1<<x.label
            self.future[i]=U

class Column:
    """Joint proper program, exact event/reward evaluation. All sources and
    group priors determined by input-only context; caller must not inject
    target answer into them. Resource cap exhaustion is unresolved, never0.
    """
    def __init__(self,sources,program,ops,predicates=()):
        self.sources=tuple(sources);self.P=program;self.ops=tuple(ops);self.predicates=tuple(predicates)
        assert all(t<len(self.sources)for t in program.types)
    def exact(self,events,limits=None,work_limit=None,record_limit=None,enumeration_budget=None):
        A=RewardObserver(events);S=Signature(A,self.ops,self.predicates);limits=limits or {}
        B=[];colors=[];pmf=[];m=len(self.sources);P=self.P;stats={'source_moments':[],'work':0,'peak_records':1}
        totals=[];den=[];knownmass=[];type_mass=[];available=True;unresolved=False
        # Exact groups or certified positive known lexical submeasures.
        # When partial, all declared unused binders still contribute known
        # allocation mass at termination; never silently marginalize to1.
        for G in P.groups:
            counts=tuple(sum(P.types[j]==t for j in G.labels)for t in range(m))
            totals.append(counts)
            if G.distinct:
                if enumeration_budget is None:
                    v=L.Bank(self.sources,counts,S,G.forbidden,limits);z=v.Z;st=v.stats
                else:
                    X=FP.Enumerator(self.sources,counts,S,G.forbidden);X.advance(enumeration_budget)
                    v=FP.KnownBank(self.sources,counts,S,G.forbidden,X.E)
                    U={a:prod((X.rem[t]**k/F(factorial(k))for t,k in enumerate(a)if k),start=F(1))for a in L.indices(counts)}
                    z=min(F(1),L.fp(counts)*L.poly_mul(v.total,U,counts).get(counts,F(0)))
                    assert z>=v.Z
                    st={'enumerated_prefixes':X.expanded,'known_words':X.words,'normalizer_lower':v.Z,'normalizer_upper':z}
                if not z:return dict(status='unavailable')
                if not v.Z:unresolved=True
                B.append(v);colors.append(v.colors);pmf.append(None);den.append(z);knownmass.append(v.Z/z);type_mass.append(None);stats['source_moments'].append(st)
            else:
                B.append(None);D={};Cset=set();ss={};M=[F(1)]*m
                for t,k in enumerate(counts):
                    if not k:continue
                    a=tuple(int(i==t)for i in range(m))
                    if enumeration_budget is None:
                        d,st=L.moment(self.sources,a,S,G.forbidden,**limits);z=sum(d.values(),F(0))
                    else:
                        X=FP.Enumerator((self.sources[t],),(1,),S,G.forbidden);X.advance(enumeration_budget)
                        d={c:p.get((1,),F(0))for c,p in X.E.items()}
                        z=1-sum((self.sources[t].word(w)for w in set(G.forbidden)),F(0))
                        st={'enumerated_prefixes':X.expanded,'known_words':X.words,'known_mass':sum(d.values(),F(0))}
                    if not z:return dict(status='unavailable')
                    D[t]={c:w/z for c,w in d.items()if w};M[t]=sum(D[t].values(),F(0));Cset.update(D[t]);ss[a]=st
                c=tuple(sorted(Cset));colors.append(c);pmf.append({t:{i:d.get(w,F(0))for i,w in enumerate(c)if d.get(w,F(0))}for t,d in D.items()})
                type_mass.append(tuple(M));den.append(None);knownmass.append(prod((z**k for z,k in zip(M,counts)if k),start=F(1)));stats['source_moments'].append(ss)
        def charge(k=1):
            stats['work']+=k
            if work_limit is not None and stats['work']>work_limit:raise L.Limit('program primitive work')
        def record(R):
            stats['peak_records']=max(stats['peak_records'],len(R))
            if record_limit is not None and len(R)>record_limit:raise L.Limit('program records')
        def materialize(st,j):
            d,M,V=st
            if j in dict(M):yield st,F(1);return
            g=P.where[j];t=P.types[j];b=B[g]
            for i,col in enumerate(colors[g]):
                charge();V2=V
                if b is None:
                    w=pmf[g][t].get(i,F(0))
                    if not w:continue
                    v=V[g];v2=v[:t]+(v[t]+1,)+v[t+1:];V2=V[:g]+(v2,)+V[g+1:]
                else:
                    v=V[g];k=i*m+t;v2=v[:k]+(v[k]+1,)+v[k+1:]
                    if not b.E[col].get(v2[i*m:(i+1)*m],F(0)):continue
                    V2=V[:g]+(v2,)+V[g+1:];w=F(1)
                yield (d,tuple(sorted(M+((j,i),))),V2),w
        def complete(V):
            z=F(1)
            for g,(b,v)in enumerate(zip(B,V)):
                if b is not None:z*=b.completion(v)/den[g]
                else:z*=prod((w**(n-k)for w,n,k in zip(type_mass[g],totals[g],v)if n>k),start=F(1))
            return z
        rows=[defaultdict(F)for _ in P.nodes]
        rows[0][(A.start,(),tuple((0,)*(len(c)*m)if b is not None else (0,)*m for b,c in zip(B,colors)))]=F(1)
        O=defaultdict(F)
        for i,node in enumerate(P.nodes):
            R=dict(rows[i]);rows[i].clear()
            for j,p in node.tests:
                D=defaultdict(F)
                for st,w in R.items():
                    for q,z in materialize(st,j):D[q]+=w*z
                R=dict(D);record(R)
            for st,w in R.items():
                d,M,V=st;am=dict(M);bits=0
                for k,(j,p)in enumerate(node.tests):
                    bits|=int(S.test(colors[P.where[j]][am[j]],p))<<k
                c=node.cases[bits]
                if c.final:
                    charge();O[d]+=w*c.final*complete(V)
                for e in c.edges:
                    if not e.weight:continue
                    Q={st:w*e.weight}
                    for x in e.emits:
                        D=defaultdict(F)
                        for st2,v in Q.items():
                            if isinstance(x,bytes):
                                a,m0,u=st2;charge();D[A.emit(a,x),m0,u]+=v
                            else:
                                for (a,m0,u),z in materialize(st2,x.label):
                                    col=colors[P.where[x.label]][dict(m0)[x.label]]
                                    charge();D[S.transformed(col,x.operation,a),m0,u]+=v*z
                        Q=dict(D);record(Q)
                    for (a,m0,u),v in Q.items():
                        charge();m0=tuple((j,k)for j,k in m0 if P.future[e.dst]>>j&1)
                        rows[e.dst][a,m0,u]+=v
                    record(rows[e.dst])
        mass=prod(knownmass,start=F(1));assert sum(O.values(),F(0))==mass
        reward=A.score(O)
        if mass==1:return dict(status='exact',reward=reward,output=dict(O),stats=stats)
        lo,hi=A.range();r=(reward+(1-mass)*lo,reward+(1-mass)*hi)
        return dict(status='unresolved'if unresolved else 'bounded',reward_interval=r,known_mass=mass,known_reward=reward,known_output=dict(O),stats=stats)
    def price(self,events,enumeration_budget=None,**limits):
        try:return self.exact(events,**limits)
        except L.Limit:
            if enumeration_budget is not None:
                try:return self.exact(events,enumeration_budget=enumeration_budget,**limits)
                except L.Limit:pass
            a=RewardObserver(events);lo,hi=a.range();return dict(status='unresolved',reward_interval=(lo,hi),reason='compiler cap; feasibility not certified')
    def law(self,kind,w,**limits):
        r=self.price({(kind,bytes(w)):F(1)},**limits)
        if r['status']=='exact':return r['reward']
        if r['status']=='bounded':return r['reward_interval']
        return None

def event_mass(S,kind,w):
    v=S.initial()
    for x in w:v=S.step(v,x)
    if kind=='prefix':return sum(v.values(),F(0))
    assert kind=='stop'
    return sum((p*S.stop[i]for i,p in v.items()),F(0))
class SourceColumn:
    """Strong direct fallback for proper lexical Source with no extra
    shared-binding program. Share requested raw event trie prefixes."""
    def __init__(self,source):self.source=source
    def price(self,events,**limits):
        S=self.source;T=[{}];A=[F(0)];B=[F(0)]
        for (kind,w),c in events.items():
            assert kind in ('prefix','stop');q=0
            for x in bytes(w):
                if x not in T[q]:T[q][x]=len(T);T.append({});A.append(F(0));B.append(F(0))
                q=T[q][x]
            if kind=='prefix':A[q]+=F(c)
            else:B[q]+=F(c)
        V={0:S.initial()};r=F(0);steps=0
        for i,row in enumerate(T):
            v=V.pop(i)
            r+=A[i]*sum(v.values(),F(0))+B[i]*sum((p*S.stop[j]for j,p in v.items()),F(0))
            for x,q in row.items():V[q]=S.step(v,x);steps+=1
        return dict(status='exact',reward=r,stats={'requested_trie_nodes':len(T),'prefix_steps':steps})
    def law(self,kind,w,**limits):return event_mass(self.source,kind,bytes(w))
def as_column(x):
    if isinstance(x,L.Source):return SourceColumn(x)
    if isinstance(x,(Column,SourceColumn)):return x
    if x is None:return None
    raise TypeError('factory must return proper Source or declared Column')
class CandidateABI:
    """Input-only context factory. A declared semantic-unavailable fallback
    is distinct from computational cap/unknown; caller may not admit the
    latter as a proven feasible column. Fee is actual candidate-private
    wire-byte cost, converted to the master optimizer's declared units."""
    def __init__(self,name,fee,factory,fallback=None,limits=None):
        assert isinstance(fee,int)and fee>=0
        self.name=name;self.fee=fee;self.factory=factory;self.fallback=fallback;self.limits=limits or {}
        self.cache={}
    def get(self,context):
        if context not in self.cache:self.cache[context]=as_column(self.factory(context))
        return self.cache[context]
    def signed(self,context,events):
        C=self.get(context);r=C.price(events,**self.limits)if C is not None else dict(status='unavailable')
        if r['status']=='unavailable' and self.fallback is not None:
            C=as_column(self.fallback(context));r=C.price(events,**self.limits)if C is not None else r
        return r
    def mass(self,context,event):
        r=self.signed(context,{(event.kind,event.raw):F(1)})
        if r['status']=='exact':return r['reward']
        if r['status']=='bounded':return r['reward_interval']
        # Feasibility unresolved is not valid mass interval for a proven
        # candidate; master must retain unresolved search branch, not admit.
        raise ValueError('candidate not certified available: '+r['status'])

def brute_program(P,ops,pred,values):
    H=defaultdict(F)
    def go(i,w,p):
        v=P.nodes[i];k=sum(int(pred[j].apply(values[x]))<<b for b,(x,j)in enumerate(v.tests))
        c=v.cases[k]
        if c.final:H[w]+=p*c.final
        for e in c.edges:
            z=b''.join(x if isinstance(x,bytes)else ops[x.operation].apply(values[x.label])for x in e.emits)
            go(e.dst,w+z,p*e.weight)
    go(0,b'',F(1));return H
def test_column():
    import random,json,time
    R=random.Random(20261231);checks=0
    # Weighted epsilon DAG with ambiguous paths and terminal mass.
    I={0:F(1),1:F(2)}
    E=[[(1,None,F(2)),(2,97,F(3))],[(2,97,F(1)),(3,98,F(2))],[(3,None,F(4))],[]]
    T=[F(1),F(2),F(0),F(1)];S,Z=weighted_source(I,E,T,[0,1,2,3])
    W=defaultdict(F)
    def walk(i,w,p):
        W[w]+=p*T[i]
        for j,x,v in E[i]:walk(j,w+(b''if x is None else bytes([x])),p*v)
    for i,v in I.items():walk(i,b'',v)
    assert Z==sum(W.values())
    for w,v in W.items():assert S.word(w)==v/Z;checks+=1
    # Stateful subsequential transform (emit swapped bytes only on odd
    # state, final raw suffix); total no hidden value parser.
    A=identity()
    B=Transform(0,(tuple((1,bytes([(x+1)%256]))for x in range(256)),tuple((0,bytes([x,x]))for x in range(256))),(b'!',b'?'))
    pred=Predicate(0,((1,)*256,(0,)*256),frozenset({1})) # odd raw length
    ops=(A,B);preds=(pred,)
    for _ in range(8):
        W=[{b'a':F(1,3),b'b':F(2,3)},{b'a':F(1,4),b'c':F(1,4),b'aa':F(1,2)},{b'x':F(2,5),b'':F(3,5)}]
        S=tuple(finite_source(w)[0]for w in W)
        nodes=(Node(((0,0),),(Case(F(1,4),(Edge(2,F(3,4),(Use(1),)),)),Case(F(0),(Edge(1,F(1),(Use(0),b':',Use(1,1))),)))),
               Node((),(Case(F(1,5),(Edge(3,F(4,5),(Use(0,1),Use(2))),)),)),
               Node((),(Case(F(0),(Edge(3,F(1),(Use(1,1),Use(3))),)),)),
               Node((),(Case(F(1),()),)))
        P=Program((0,1,2,0),(Group((0,1),True,(b'b',)if _%2 else ()),Group((2,3),False)),nodes,2,1)
        C=Column(S,P,ops,preds);out=defaultdict(F);Z=F(0)
        for y in product(W[0],W[1],W[2],W[0]):
            if y[0]==y[1]or any(v in P.groups[0].forbidden for v in y[:2]):continue
            p=prod((W[t][v]for t,v in zip(P.types,y)),start=F(1));Z+=p
            for w,z in brute_program(P,ops,preds,y).items():out[w]+=p*z
        out={w:v/Z for w,v in out.items()};assert sum(out.values())==1
        events={('prefix',b''):F(1,3),('stop',b''):F(-2),('prefix',b'a'):F(2),('prefix',b'c'):F(-3)}
        for w in out:
            if R.randrange(2):events['stop',w]=F(R.randrange(-3,4),2)
        O=RewardObserver(events);ref=sum((p*O.reward[O.emit(0,w)]for w,p in out.items()),F(0))
        v=C.exact(events);assert v['reward']==ref;checks+=1
        # Exact expectation and positive incomplete-name enclosures.
        for b in range(5):
            u=C.exact(events,enumeration_budget=b)
            if u['status']=='exact':assert u['reward']==ref
            else:
                lo,hi=u['reward_interval'];assert lo<=ref<=hi
            checks+=1
        for w in [b'',b'a',b'c',b'not present']:
            assert C.law('prefix',w)==sum(p for s,p in out.items()if s.startswith(w));checks+=1
    # Infinite proper lexical prior mixed in same distinct allocation with
    # finite native output; exact colors + finite-prefix interval fallback.
    X=L.Source((F(1),),(F(1,2),),(((97,0,F(1,4)),(98,0,F(1,4))),))
    Y=finite_source({b'a':F(1),b'b':F(2)})[0]
    P=Program((0,1),(Group((0,1),True),),(Node(((1,0),),(Case(F(0),(Edge(1,F(1),(Use(1),Use(0,1))),)),Case(F(0),(Edge(1,F(1),(Use(0),Use(1,1),Use(0))),)))),Node((),(Case(F(1),()),))),2,1)
    C=Column((Y,X),P,ops,preds);events={('prefix',b'a'):F(3,2),('prefix',b'b'):F(-2),('stop',b'a!'):F(5)}
    st=time.perf_counter();V=C.exact(events);secs=time.perf_counter()-st
    assert V['status']=='exact'
    bounds=[]
    for k in [0,1,2,4,8,16,32]:
        u=C.exact(events,enumeration_budget=k);checks+=1
        if u['status']=='exact':assert u['reward']==V['reward'];bounds.append([str(u['reward'])]*2)
        else:
            l,h=u['reward_interval'];assert l<=V['reward']<=h;bounds.append([str(l),str(h)])
    return {'exact_checks':checks,'infinite_reward':str(V['reward']),'infinite_seconds':secs,'bounds':bounds,'infinite_stats':{'work':V['stats']['work'],'peak_records':V['stats']['peak_records'],'source_moments':[[{'degree':a,**v}for a,v in x.items()]for x in V['stats']['source_moments']]}}
if __name__=='__main__':
 import json
 print(json.dumps(test_column(),default=str,sort_keys=True))
