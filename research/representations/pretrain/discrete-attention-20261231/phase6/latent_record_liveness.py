"""Exact evidence-conditioned map-memory quotient for finite causal control DAGs.
Contracts: hashable finite keys/values; None=missing. Read footprints determine
entire edge weights and write deltas (including addresses); must-write subset
and possible values are sound globally for positive transitions. All control
needed by the interpreter is explicit in the node. Exact Fraction reference.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from functools import lru_cache

@dataclass
class Edge:
    dst: int
    read: frozenset
    must: frozenset
    may: dict
    step: object
    lo: F
    hi: F

@dataclass
class Terminal:
    read: frozenset
    weight: object
    lo: F
    hi: F

class Graph:
    def __init__(self,n,initial=None):
        self.out=[[] for _ in range(n)]
        self.term=[None for _ in range(n)]
        self.initial=dict(initial or {})
    def incoming(self):
        inc=[[] for _ in self.out]
        reachable={0}
        for i,es in enumerate(self.out):
            if i not in reachable: continue
            for e in es:
                assert i<e.dst<len(self.out) and e.must<=e.may.keys() and 0<=e.lo<=e.hi
                if e.hi:
                    inc[e.dst].append((i,e)); reachable.add(e.dst)
        return inc,reachable

def live(g):
    a=[set() for _ in g.out]
    for i in reversed(range(len(a))):
        if g.term[i] is not None and g.term[i].hi: a[i].update(g.term[i].read)
        for e in g.out[i]:
            if e.hi: a[i].update(e.read | (a[e.dst]-e.must))
    return a

def mayvalues(g):
    inc,reach=g.incoming()
    @lru_cache(None)
    def get(i,k):
        if i==0: return frozenset([g.initial.get(k)])
        result=set()
        for j,e in inc[i]:
            result.update(e.may.get(k,()))
            if k not in e.must: result.update(get(j,k))
        return frozenset(result)
    return get,reach

def bounds(g):
    l=[F(0) for _ in g.out]; u=l.copy()
    for i in reversed(range(len(l))):
        if g.term[i] is not None:
            l[i]=g.term[i].lo;u[i]=g.term[i].hi
        for e in g.out[i]:
            l[i]+=e.lo*l[e.dst];u[i]+=e.hi*u[e.dst]
    return l,u

def checked_step(e,value):
    def read(k):
        assert k in e.read, ('undeclared read',k)
        return value(k)
    w,d=e.step(read)
    assert e.lo<=w<=e.hi
    if w:
        assert e.must<=d.keys()<=e.may.keys()
        assert all(v in e.may[k] for k,v in d.items())
    return w,d

def checked_term(t,value):
    if t is None or not t.hi:return F(0)
    def read(k):
        assert k in t.read
        return value(k)
    p=t.weight(read)
    assert t.lo<=p<=t.hi
    return p

def full_score(g):
    # No use of projected keys or may information in state identity.
    front=[defaultdict(F) for _ in g.out]
    front[0][frozenset((k,v) for k,v in g.initial.items() if v is not None)]=F(1)
    answer=F(0); peak=1; visits=0
    for i,es in enumerate(g.out):
        now=front[i]; front[i]={}
        for key,p in now.items():
            m=dict(key); visits+=1
            answer+=p*checked_term(g.term[i],m.get)
            for e in es:
                if not e.hi:continue
                w,d=checked_step(e,m.get)
                if not w:continue
                out=m.copy()
                for k,v in d.items():
                    if v is None:out.pop(k,None)
                    else:out[k]=v
                front[e.dst][frozenset(out.items())]+=p*w
        peak=max(peak,sum(map(len,front)))
    return answer,{'visits':visits,'pending_peak':peak}

def projected_score(g,cap=None,constants=True,collector=None):
    # cap is a retained frontier-entry cap, not bytes/total memory.
    assert cap is None or cap>=1
    L=live(g); may,reach=mayvalues(g); lo,hi=bounds(g)
    fixed=[{} for _ in L]; ambiguous=[set() for _ in L]
    for i in reach:
        for k in L[i]:
            v=may(i,k) if constants else ()
            if constants:
                assert v
            if len(v)==1: fixed[i][k]=next(iter(v))
            else:ambiguous[i].add(k)
    front=[defaultdict(F) for _ in g.out]
    front[0][frozenset((k,g.initial.get(k)) for k in ambiguous[0])]=F(1)
    answer=F(0); dropped_l=F(0); dropped_u=F(0); peak=1; visits=0; dropped=0
    # Each addition maintains cap after atomically aggregating one mass record.
    total=1
    def offer(i,key,p):
        nonlocal total,peak,dropped_l,dropped_u,dropped
        if not p:return
        if key not in front[i]:total+=1
        front[i][key]+=p
        if cap is not None and total>cap:
            j,k=min(((j,k) for j,b in enumerate(front) for k in b),
                    key=lambda x:front[x[0]][x[1]]*hi[x[0]])
            mass=front[j].pop(k);total-=1;dropped+=1
            dropped_l+=mass*lo[j];dropped_u+=mass*hi[j]
        peak=max(peak,total)
    for i,es in enumerate(g.out):
        now=front[i];front[i]={};total-=len(now)
        for key,p in now.items():
            m=dict(key);visits+=1
            def value(k):
                assert k in L[i], ('cannot recover dead key',i,k)
                return fixed[i][k] if k in fixed[i] else m[k]
            terminal=checked_term(g.term[i],value)
            answer+=p*terminal
            if collector is not None and terminal:
                collector(g.term[i],value,p,terminal)
            for e in es:
                if not e.hi:continue
                w,d=checked_step(e,value)
                if w:
                    dst=frozenset((k,d[k] if k in d else value(k)) for k in ambiguous[e.dst])
                    offer(e.dst,dst,p*w)
    return (answer+dropped_l,answer+dropped_u),{'visits':visits,'pending_peak':peak,
            'dropped':dropped,'live_max':max(map(len,L),default=0),
            'ambiguous_max':max(map(len,ambiguous),default=0),
            'singleton_count':sum(map(len,fixed)),'may_cache':may.cache_info().currsize}

def abstract_fold(fields, key_arity, possible, fmt):
    # Query chain keyed by (current accumulator, next key_arity-1 fields).
    # None represents unavailable; propagate as abstention. A may-analysis
    # can have false-positive outputs, never a false-negative real output.
    stride=key_arity-1
    if stride<=0 or not fields or (len(fields)-1)%stride:return frozenset([None]),frozenset()
    vals={fields[0]}; reads=set()
    for z in range(1,len(fields),stride):
        nextvals=set()
        for acc in vals:
            if acc is None: nextvals.add(None);continue
            k=(acc,)+fields[z:z+stride];reads.add(k); nextvals.update(possible(k))
        vals=nextvals
    return frozenset(None if q is None else fmt(q) for q in vals),frozenset(reads)

def latent_record_graph(doc,q,parse_options,write,key_arity,gate,length_end,length_survival,fmt,query_fields=lambda f:f,one_step=False):
    """All positive-length latent record boundaries, and finite normalized parse
    alternatives completed only after the emitted segment. Last segment is
    censored at observed prefix T, NOT forced boundary. q[t] is frozen causal
    next observed byte probability. length_* are positive proper law tables
    independent of byte values, or conditional on control if caller extends it.
    gate(fields) in [0,1], missing proposal uses pure BG. fmt is pure and
    produces nonempty finite bytes; all supplied laws must hold for every
    possible complete emitted segment, not just observed substrings.
    write(fields) returns exogenous finite exact writes. Scope arbitrary hidden
    segmentation plus finite literal role parses, not arbitrary memory-dependent writes.
    """
    T=len(doc)
    assert T==len(q)
    if not T and not one_step:
        g=Graph(1);g.term[0]=Terminal(frozenset(),lambda read:F(1),F(1),F(1))
        return g,{'controls':1,'arcs':0,'compiled_may':0}
    nodes=[(0,0,())]; ends=[[] for _ in range(T+1)];ends[0]=[(0,(),F(1))]
    # Current control includes previous span and its parsed field interpretation.
    options={}
    for t in range(1,T+int(one_step)):
        for s in range(t):
            opts=list(parse_options(doc[s:t]))
            assert opts and sum(p for _,p in opts)==1 and all(p>=0 for _,p in opts)
            for fields,p in opts:
                if p:
                    fields=tuple(fields);idx=len(nodes);nodes.append((t,s,fields))
                    options.setdefault((s,t),[]).append((idx,fields,p))
    sink=None if one_step else len(nodes);g=Graph(len(nodes)+int(not one_step))
    if not one_step:g.term[sink]=Terminal(frozenset(),lambda read:F(1),F(1),F(1))
    # Draft union graph for dataflow; all structural possibilities retained.
    draft=[]
    bg=[F(1)]
    for p in q:
        assert 0<p<=1;bg.append(bg[-1]*p)
    for i,(s,_,fields) in enumerate(nodes):
        for t in range(s+1,T+1):
            w=doc[s:t]
            censored=t==T and not one_step
            b=bg[t]/bg[s]*(length_survival(t-s) if censored else length_end(t-s))
            assert 0<=b<=1
            opts=[(sink,(),F(1))] if censored else options[(s,t)]
            for dst,fs,ip in opts:
                updates={} if dst==sink else write(fs)
                e=Edge(dst,frozenset(),frozenset(updates),{k:frozenset([v]) for k,v in updates.items()},None,F(0),F(1))
                g.out[i].append(e);draft.append((i,e,w,b,ip,updates,censored))
    # Use may on superset before changing edge bounds. No recomputation required
    # if a possible edge is later eliminated. Footprint is globally sound.
    may,reach=mayvalues(g); proposals=[]
    for i,(_,_,fields) in enumerate(nodes):
        a=gate(fields);assert 0<=a<=1
        if not a: props,read=frozenset([None]),frozenset()
        else: props,read=abstract_fold(tuple(query_fields(fields)),key_arity,lambda k:may(i,k),fmt)
        assert props and all(p is None or (isinstance(p,bytes) and p) for p in props)
        if len(props)==1: read=frozenset()
        proposals.append((a,props,read))
    def actual_proposal(i):
        _,props,_=proposals[i]
        fields=tuple(query_fields(nodes[i][2]))
        def get(rd):
            if len(props)==1:return next(iter(props))
            p=fields[0];stride=key_arity-1
            for z in range(1,len(fields),stride):
                if p is None:break
                p=rd((p,)+fields[z:z+stride])
            return None if p is None else fmt(p)
        return get
    get=[actual_proposal(i) for i in range(len(nodes))]
    for i,e,w,b,ip,updates,terminal in draft:
        a,props,read=proposals[i];e.read=read
        def weight(p,b=b,a=a,w=w,ip=ip,terminal=terminal):
            match=(p.startswith(w) if terminal else p==w) if p is not None else False
            return ip*(b if p is None else (1-a)*b+a*int(match))
        vv=[weight(p) for p in props]
        e.lo=min(vv);e.hi=max(vv)
        def step(rd,prop=get[i],weight=weight,updates=updates):
            return weight(prop(rd)),updates
        e.step=step
    if one_step:
        # Boundary at T belongs to graph; a terminal contribution means
        # the next segment strictly continues beyond observed prefix.
        # Decompose its extension vector into common raw q_next and atom.
        for i,(s,_,_) in enumerate(nodes):
            a,props,read=proposals[i];w=doc[s:T];k=T-s
            b=bg[T]/bg[s]*length_survival(k+1)
            assert 0<=b<=1
            def reward(p,b=b,a=a,w=w,k=k):
                A=b if p is None else (1-a)*b
                atom=(p[k],a) if p is not None and len(p)>k and p.startswith(w) else (None,F(0))
                return A,atom
            def total(p,r=reward):
                A,(_,v)=r(p);return A+v
            vv=[total(p) for p in props]
            term=Terminal(read,lambda rd,prop=get[i],v=total:v(prop(rd)),min(vv),max(vv))
            term.reward=lambda rd,prop=get[i],r=reward:r(prop(rd))
            g.term[i]=term
    return g,{'controls':len(g.out),'arcs':len(draft),'compiled_may':may.cache_info().currsize,
              'constant_fold_controls':sum(len(p)==1 for _,p,_ in proposals)}

def controls():
    import random
    rng=random.Random(0);ncase=0;caps=0
    for _ in range(48):
        n=rng.randint(3,9);g=Graph(n)
        for i in range(n-1):
            dsts=rng.sample(range(i+1,n),rng.randint(1,min(3,n-i-1)))
            for j in dsts:
                rk=rng.randrange(4);wk=rng.randrange(4);other=(wk+1)%4;deg=len(dsts)
                def step(rd,rk=rk,wk=wk,other=other,deg=deg):
                    x=rd(rk)
                    x=0 if x is None else x
                    return F(1+x,2*deg),{(wk if x==0 else other):1-x}
                g.out[i].append(Edge(j,frozenset([rk]),frozenset(),
                          {wk:frozenset([0,1]),other:frozenset([0,1])},step,F(1,2*deg),F(1,deg)))
        g.term[-1]=Terminal(frozenset([0]),lambda rd:F(1,3) if rd(0) else F(2,3),F(1,3),F(2,3))
        a,_=full_score(g)
        for c in (False,True):
            z,_=projected_score(g,constants=c);assert z==(a,a)
        for k in (1,2,4):
            z,_=projected_score(g,cap=k);assert z[0]<=a<=z[1];caps+=1
        ncase+=1
    # Exact witness: independent discarded map writes are nuisance branches.
    n=14;g=Graph(n+1)
    for i in range(n):
        for x in (0,1):
            g.out[i].append(Edge(i+1,frozenset(),frozenset([i]),{i:frozenset([x])},
                 lambda rd,i=i,x=x:(F(1,2),{i:x}),F(1,2),F(1,2)))
    g.term[-1]=Terminal(frozenset([0,7]),lambda rd:F(1) if rd(0)==rd(7) else F(1,4),F(1,4),F(1))
    a,A=full_score(g);z,Z=projected_score(g);assert z==(a,a)==(F(5,8),)*2
    # Latent raw record spans with alternate roles and no gold cut, including
    # a copy with nontrivial multi-hop lookup at intermediate raw prefixes.
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(1,2)),(tuple(reversed(f)),F(1,2))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    def gate(f):return F(1,4) if len(f)!=3 else F(0)
    latent=0
    for s in (b'a b x!',b'a b x a!'):
        for j in range(len(s)+1):
            d=s[:j];g,G=latent_record_graph(d,[F(1,256)]*j,parser,write,2,gate,
                    lambda k:F(1,2**k),lambda k:F(1,2**(k-1)),lambda x:x+b'!')
            a,_=full_score(g);z,_=projected_score(g);assert z==(a,a)
            z,_=projected_score(g,cap=1);assert z[0]<=a<=z[1];latent+=1
    return {'random_graphs':ncase,'cap_checks':caps,'latent_prefixes':latent,
            'dead_write_witness':str(F(5,8)),'full':A,'projected':Z}

def literal_latent_prefix(doc,q,parse_options,write,key_arity,gate,length_end,length_survival,fmt):
    # Independent direct cut/parse enumeration. No graph, may, liveness,
    # interval bounds, declared footprint, or abstract proposal.
    T=len(doc)
    def rec(s,fields,m):
        if s==T:return F(1)
        a=gate(fields);r=None;stride=key_arity-1
        if a and fields and stride>0 and (len(fields)-1)%stride==0:
            r=fields[0]
            for z in range(1,len(fields),stride):
                r=m.get((r,)+fields[z:z+stride])
                if r is None:break
            if r is not None:r=fmt(r)
        b=F(1); ans=F(0)
        for t in range(s+1,T+1):
            b*=q[t-1]
            mass=b*(length_survival(t-s) if t==T else length_end(t-s))
            w=doc[s:t]
            if r is not None:
                match=r.startswith(w) if t==T else r==w
                mass=(1-a)*mass+a*int(match)
            if t==T:ans+=mass
            elif mass:
                for f,ip in parse_options(w):
                    if ip:
                        out=m.copy();out.update(write(f))
                        ans+=ip*mass*rec(t,tuple(f),out)
        return ans
    return rec(0,(),{})

def latent_independent_controls():
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(2,3)),(tuple(reversed(f)),F(1,3))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    def gate(f):return F(3,4) if len(f)!=3 else F(0)
    n=0; visited=0
    for text in (b'a b x a b x!', b'b a x b a x!', b'a a x a!'):
        for T in range(len(text)+1):
            args=(text[:T],[F(1,256)]*T,parser,write,2,gate,
                    lambda k:F(1,2**k),lambda k:F(1,2**(k-1)),lambda x:x+b'!')
            truth=literal_latent_prefix(*args)
            g,_=latent_record_graph(*args)
            z,meta=projected_score(g);assert z==(truth,truth)
            y,_=projected_score(g,cap=2);assert y[0]<=truth<=y[1]
            n+=1;visited+=meta['visits']
    return {'independent_latent_prefixes':n,'projected_control_visits':visited}

def predict_sparse(g,cap=None):
    """Exact or certified sparse extension measure.
    Requires graph from latent_record_graph(...,one_step=True).
    Returns A, atoms, denominator interval, independent omitted mass bound.
    q_next need not be materialized: retained mass on next byte y is
    A*q_next(y)+atoms.get(y,0), and omitted mass is nonnegative.
    """
    A=F(0);atoms=defaultdict(F)
    def collect(term,value,p,w):
        def read(k):
            assert k in term.read
            return value(k)
        nonlocal A
        a,(y,b)=term.reward(read)
        assert a>=0 and b>=0 and a+b==w
        A+=p*a
        if b:atoms[y]+=p*b
    z,meta=projected_score(g,cap=cap,collector=collect)
    retained=A+sum(atoms.values())
    assert 0<=retained<=z[0]<=z[1]
    return A,dict(atoms),z,(z[0]-retained,z[1]-retained),meta

def predictive_controls():
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(2,5)),(tuple(reversed(f)),F(3,5))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    def gate(f):return F(1,2) if len(f)!=3 else F(0)
    le=lambda k:F(1,2**k);ls=lambda k:F(1,2**(k-1));fmt=lambda x:x+b'!'
    n=0;vectors=0;atom_nonzero=0
    for text in (b'',b'a',b'a b x',b'a b xa b x!',b'a b x a b x!'):
        args=(text,[F(1,256)]*len(text),parser,write,2,gate,le,ls,fmt)
        g,_=latent_record_graph(*args,one_step=True)
        A,b,z,o,_=predict_sparse(g)
        truth=literal_latent_prefix(*args)
        assert z==(truth,truth) and o==(0,0) and A+sum(b.values())==truth
        atom_nonzero+=bool(b)
        aa,bb,zz,oo,_=predict_sparse(g,cap=2)
        assert zz[0]<=truth<=zz[1]
        # All 256 on short prefixes; every active atom and representatives
        # of nonatoms on longer prefixes. Sum identity covers normalization.
        ys=range(256) if len(text)<=5 else sorted(set(b)|set(bb)|{0,32,ord('a'),ord('x'),ord('!')})
        for y in ys:
            args2=(text+bytes([y]),[F(1,256)]*(len(text)+1),parser,write,2,gate,le,ls,fmt)
            exact=literal_latent_prefix(*args2)
            assert A/F(256)+b.get(y,0)==exact
            v=aa/F(256)+bb.get(y,0)
            assert v<=exact<=v+oo[1]
            n+=1
        vectors+=1
    assert atom_nonzero
    return {'predictive_vectors':vectors,'predictive_checks':n,'with_copy_atoms':atom_nonzero}
