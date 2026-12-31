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

def latent_hub_graph(doc,q,parse_options,write,key_arity,gate,length_end,length_survival,fmt,
                     query_fields=lambda f:f,one_step=False,relative=False,hazard=None):
    """Same latent law as latent_record_graph, factoring the common BG fan-out.
    All writes/parse choices for the next segment are independent of prior
    control; q and duration law common at fixed start. If not, don't use this
    hub without a certified equivalent background-profile partition.
    """
    T=len(doc);assert T==len(q)
    if not T and not one_step:
        g=Graph(1);g.term[0]=Terminal(frozenset(),lambda read:F(1),F(1),F(1))
        return g,{'controls':1,'arcs':0,'compiled_may':0}
    nodes=[];source={};hub={};options={};last=T if one_step else T-1
    for t in range(last+1):
        if not t:
            i=len(nodes);nodes.append((0,()));source[i]=(0,())
        else:
            for s in range(t):
                opts=list(parse_options(doc[s:t]))
                assert opts and all(p>=0 for _,p in opts) and sum(p for _,p in opts)==1
                for fields,p in opts:
                    if p:
                        f=tuple(fields);i=len(nodes);nodes.append((t,f));source[i]=(t,f)
                        options.setdefault((s,t),[]).append((i,p,write(f)))
        hub[t]=len(nodes);nodes.append((t,None))
    sink=None if one_step else len(nodes)
    g=Graph(len(nodes)+int(not one_step))
    if not one_step:g.term[sink]=Terminal(frozenset(),lambda rd:F(1),F(1),F(1))
    assert all(0<p<=1 for p in q)
    base_calls=set()
    @lru_cache(None)
    def block(s,n):
        if n==1:return q[s]
        h=n//2;return block(s,h)*block(s+h,h)
    @lru_cache(None)
    def range_base(s,t):
        base_calls.add((s,t))
        v=F(1)
        while s<t:
            remaining=t-s
            n=1<<(remaining.bit_length()-1)
            if s:n=min(n,s&-s)
            v*=block(s,n);s+=n
        return v
    bg=[F(1)]
    if not relative:
        for p in q:bg.append(bg[-1]*p)
    def baseline(s,t):return range_base(s,t) if relative else bg[t]/bg[s]
    # Union support skeleton: even zero actual BG duration probabilities may
    # be reachable via a copy, so retain every possible complete target here.
    source_edge={}
    for i,(s,_) in source.items():
        e=Edge(hub[s],frozenset(),frozenset(),{},None,F(0),F(1));g.out[i].append(e);e.kind='bg_select';source_edge[i]=e
    targets={};bg_edges=[];through={}
    for s,j in hub.items():
        surv=F(1)
        for t in range(s+1,T+1):
            censored=t==T and not one_step
            if hazard is None:b=(length_survival(t-s) if censored else length_end(t-s))
            else:
                # h is decided AFTER byte t. A final observed-prefix
                # cylinder does not observe this last decision.
                if censored:b=surv
                else:
                    h=hazard(s,doc[:t]);assert 0<=h<=1
                    b=surv*h;surv*=1-h
            if not relative:b*=baseline(s,t)
            assert 0<=b<=1
            opts=[(sink,F(1),{})] if censored else options[s,t]
            targets[s,t]=opts
            for dst,ip,d in opts:
                e=Edge(dst,frozenset(),frozenset(d),{k:frozenset([v]) for k,v in d.items()},None,F(0),F(1))
                g.out[j].append(e);e.kind='bg_target';e.span=(s,t,censored);bg_edges.append((e,b*ip,d))
        through[s]=surv
    may,_=mayvalues(g);proposals={}
    for i,(s,f) in source.items():
        a=gate(f);assert 0<=a<=1
        fields=tuple(query_fields(f))
        if a:props,read=abstract_fold(fields,key_arity,lambda k:may(i,k),fmt)
        else:props,read=frozenset([None]),frozenset()
        assert props and all(p is None or (isinstance(p,bytes) and p) for p in props)
        def actual(rd,props=props,fields=fields):
            if len(props)==1:return next(iter(props))
            p=fields[0];stride=key_arity-1
            for z in range(1,len(fields),stride):
                if p is None:break
                p=rd((p,)+fields[z:z+stride])
            return None if p is None else fmt(p)
        proposals[i]=(a,props,read,actual)
    for e,w,d in bg_edges:e.lo=e.hi=w;e.step=lambda rd,w=w,d=d:(w,d)
    copy_arcs=0;copy_terminal=0
    for i,(s,f) in source.items():
        a,props,read,get=proposals[i];suffix=doc[s:];rem=T-s
        def bgcoef(p,a=a):return F(1) if p is None else 1-a
        weights=frozenset(bgcoef(p) for p in props)
        e=source_edge[i];e.lo=min(weights);e.hi=max(weights)
        if len(weights)==1:e.step=lambda rd,w=next(iter(weights)):(w,{})
        else:e.read=read;e.step=lambda rd,f=bgcoef,get=get:(f(get(rd)),{})
        # Each possible proposal yields at most one matching complete target
        # boundary or one censored final target. No all-to-all scan.
        compatible=defaultdict(set)
        if a:
            for p in props:
                if p is None:continue
                n=len(p)
                if not one_step and n>=rem and p.startswith(suffix):compatible[T].add(p)
                elif n<=rem and suffix.startswith(p):compatible[s+n].add(p)
        for t,ps in compatible.items():
            allhit=ps==props
            for dst,ip,d in targets[s,t]:
                w=a*ip/(baseline(s,t) if relative else F(1));r=frozenset() if allhit else read
                def step(rd,w=w,d=d,ps=ps,allhit=allhit,get=get):
                    return (w if allhit or get(rd) in ps else F(0)),d
                e=Edge(dst,r,frozenset(d),{k:frozenset([v]) for k,v in d.items()},step,w if allhit else F(0),w)
                e.kind='copy_target';e.span=(s,t,t==T and not one_step);g.out[i].append(e);copy_arcs+=1
        if one_step:
            def atom(p,a=a,suffix=suffix,rem=rem,s=s):
                if p is None or len(p)<=rem or not p.startswith(suffix) or not a:return F(0),(None,F(0))
                return F(0),(p[rem],a/(baseline(s,T) if relative else F(1)))
            vset=frozenset(atom(p) for p in props)
            weights=frozenset(w for _,(_,w) in vset)
            read2=frozenset() if len(vset)==1 else read
            if len(vset)==1:reward=lambda rd,v=next(iter(vset)):v
            else:reward=lambda rd,get=get,atom=atom:atom(get(rd))
            term=Terminal(read2,lambda rd,r=reward:r(rd)[1][1],min(weights),max(weights))
            term.reward=reward;g.term[i]=term
            copy_terminal+=bool(term.hi)
    if one_step:
        for s,j in hub.items():
            b=length_survival(T-s+1) if hazard is None else through[s]
            if not relative:b*=baseline(s,T)
            assert 0<=b<=1
            term=Terminal(frozenset(),lambda rd,b=b:b,b,b)
            term.reward=lambda rd,b=b:(b,(None,F(0)))
            g.term[j]=term
    return g,{'controls':len(g.out),'arcs':sum(map(len,g.out)),'active_arcs':sum(bool(e.hi) for es in g.out for e in es),
              'hubs':len(hub),'bg_target_arcs':len(bg_edges),'copy_arcs':copy_arcs,'copy_terminal':copy_terminal,
              'compiled_may':may.cache_info().currsize,
              'constant_fold_controls':sum(len(p)==1 for _,p,_,_ in proposals.values()),
              'relative':relative,'baseline_ranges':len(base_calls),'baseline_blocks':block.cache_info().currsize}

def hub_controls():
    n=0;by=0;positive_atoms=0
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(2,5)),(tuple(reversed(f)),F(3,5))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    fmt=lambda x:x+b'!'
    # Include zero background duration support, gate endpoint, unsupported
    # copy, empty prefix, multi-role completed writes and sparse readout.
    for gval in (F(0),F(1,2),F(1)):
        gate=lambda f,gval=gval:gval if len(f)!=3 else F(0)
        for le,ls in ((lambda k:F(1,2**k),lambda k:F(1,2**(k-1))),
                      (lambda k:F(int(k==1)),lambda k:F(int(k<=1)))):
            for text in (b'',b'a',b'a b x',b'a b xa b x!',b'a b x a b x!'):
                args=(text,[F(1,256)]*len(text),parser,write,2,gate,le,ls,fmt)
                truth=literal_latent_prefix(*args)
                g,H=latent_hub_graph(*args);d,D=latent_record_graph(*args)
                z,_=projected_score(g);x,_=projected_score(d);assert x==z==(truth,truth)
                y,_=projected_score(g,cap=2);assert y[0]<=truth<=y[1];n+=1
                g,_=latent_hub_graph(*args,one_step=True);d,_=latent_record_graph(*args,one_step=True)
                A,C,z,o,_=predict_sparse(g);a,c,x,oo,_=predict_sparse(d)
                assert (A,C,z,o)==(a,c,x,oo) and z==(truth,truth)
                aa,cc,zz,omit,_=predict_sparse(g,cap=2);assert zz[0]<=truth<=zz[1]
                for y in set(C)|set(cc)|{0,32,97,120}:
                    ref=A/F(256)+C.get(y,0);v=aa/F(256)+cc.get(y,0)
                    assert v<=ref<=v+omit[1];by+=1
                positive_atoms+=bool(C)
    return {'hub_prefix_and_vector_cases':n,'hub_bounded_components':by,'hub_atom_vectors':positive_atoms}

def relative_controls():
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(2,3)),(tuple(reversed(f)),F(1,3))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    le=lambda k:F(1,2**k);ls=lambda k:F(1,2**(k-1));fmt=lambda x:x+b'!'
    checks=0
    for text in (b'',b'a',b'a b x',b'a b xa b x!',b'a b x a b x!'):
        # Nonuniform rational base likelihood from a proper byte law:
        # P(byte y)=(y+1)/(256*257/2). Raw-only, all positive.
        q=[F(y+1,256*257//2) for y in text]
        base=F(1)
        for p in q:base*=p
        for gate in (lambda f:F(1,2) if len(f)!=3 else F(0),lambda f:F(int(len(f)!=3))):
            args=(text,q,parser,write,2,gate,le,ls,fmt)
            exact=literal_latent_prefix(*args)
            for cap in (None,2):
                g,_=latent_hub_graph(*args,relative=True);z,_=projected_score(g,cap=cap)
                assert z[0]*base<=exact<=z[1]*base
                if cap is None:assert z[0]*base==exact==z[1]*base
                g,_=latent_hub_graph(*args,relative=True,one_step=True)
                A,C,zz,o,_=predict_sparse(g,cap=cap)
                assert zz[0]*base<=exact<=zz[1]*base
                if cap is None:
                    g,_=latent_hub_graph(*args,one_step=True)
                    a,c,x,oo,_=predict_sparse(g)
                    assert (A*base,{y:v*base for y,v in C.items()},tuple(v*base for v in zz))==(a,c,x)
                checks+=1
    return {'relative_exact_or_bounded_controls':checks}

def projected_edge_flows(g):
    """Exact unnormalized posterior edge-flow numerators for scalar evidence.
    Extra memory: all reachable projected Alpha and Beta state entries, not
    bounded pending records. Recompute transitions in backward pass to avoid
    storing expanded transition tables. Generic graph semantic contract.
    """
    L=live(g);may,reach=mayvalues(g)
    fixed=[{} for _ in L];ambiguous=[set() for _ in L]
    for i in reach:
        for k in L[i]:
            v=may(i,k);assert v
            if len(v)==1:fixed[i][k]=next(iter(v))
            else:ambiguous[i].add(k)
    a=[defaultdict(F) for _ in L];b=[{} for _ in L]
    key0=frozenset((k,g.initial.get(k)) for k in ambiguous[0])
    a[0][key0]=F(1)
    def accessor(i,key):
        m=dict(key)
        def read(k):
            assert k in L[i]
            return fixed[i][k] if k in fixed[i] else m[k]
        return read
    def arcs(i,key,read):
        for j,e in enumerate(g.out[i]):
            if not e.hi:continue
            w,d=checked_step(e,read)
            if w:
                dest=frozenset((k,d[k] if k in d else read(k)) for k in ambiguous[e.dst])
                yield j,e.dst,w,dest
    Z=F(0);trans=0
    for i,states in enumerate(a):
        for key,mass in states.items():
            read=accessor(i,key)
            Z+=mass*checked_term(g.term[i],read)
            for _,dst,w,nxt in arcs(i,key,read):
                a[dst][nxt]+=mass*w;trans+=1
    ef=[defaultdict(F) for _ in L];tf=[F(0) for _ in L]
    for i in reversed(range(len(L))):
        for key,mass in a[i].items():
            read=accessor(i,key);v=checked_term(g.term[i],read)
            tf[i]+=mass*v
            for j,dst,w,nxt in arcs(i,key,read):
                u=w*b[dst][nxt];v+=u;ef[i][j]+=mass*u
            b[i][key]=v
    assert b[0][key0]==Z==sum(tf)
    return Z,ef,tf,{'alpha_entries':sum(map(len,a)),'beta_entries':sum(map(len,b)),
                    'expanded_positive_transitions_per_pass':trans}

def latent_hazard_counts(g,doc,feature):
    """Posterior stop/continue counts by actual causal feature identity,
    from hub arc flows for OBSERVED-PREFIX scalar evidence graph. No final
    unobserved boundary decision, no hazard count on deterministic copy.
    """
    Z,ef,tf,meta=projected_edge_flows(g)
    if not Z:raise ValueError('posterior undefined at zero evidence likelihood')
    end=defaultdict(lambda:defaultdict(F));stop=defaultdict(lambda:defaultdict(F))
    for i,es in enumerate(g.out):
        if not ef[i]:continue
        for j,mass in ef[i].items():
            e=es[j]
            if getattr(e,'kind',None)!='bg_target':continue
            s,t,censored=e.span;end[s][t]+=mass
            if not censored:stop[s][t]+=mass
    cnt=defaultdict(lambda:[F(0),F(0)])
    for s,by in end.items():
        future=sum(by.values())
        for t in range(s+1,max(by)+1):
            future-=by[t]
            stopped=stop[s][t]
            if future or stopped:
                f=feature(s,doc[:t]);cnt[f][0]+=stopped;cnt[f][1]+=future
        assert not future
    return Z,{k:tuple(v/Z for v in w) for k,w in cnt.items()},meta

def literal_hazard_counts(doc,q,parse_options,write,key_arity,gate,hazard,fmt,feature,
                          query_fields=lambda f:f):
    # Independent latent branching oracle (no state quotient/DAG, split BG
    # vs copy before taking role choice). For small controls only.
    T=len(doc);Z=F(0);cnt=defaultdict(lambda:[F(0),F(0)])
    def rec(s,fields,m,weight,events):
        nonlocal Z
        if s==T:
            Z+=weight
            for key,j in events:cnt[key][j]+=weight
            return
        a=gate(fields);r=None;f=tuple(query_fields(fields));stride=key_arity-1
        if a and f and stride>0 and (len(f)-1)%stride==0:
            r=f[0]
            for z in range(1,len(f),stride):
                r=m.get((r,)+f[z:z+stride])
                if r is None:break
            if r is not None:r=fmt(r)
        def finish(t,w,ev):
            if not w:return
            if t==T:rec(t,(),m,w,ev)
            else:
                span=doc[s:t]
                for nf,ip in parse_options(span):
                    if ip:
                        out=m.copy();out.update(write(nf));rec(t,tuple(nf),out,w*ip,ev)
        # BG branch, explicit stop/continue latent decisions.
        b=weight*(1 if r is None else 1-a);ev=list(events)
        for t in range(s+1,T+1):
            b*=q[t-1]
            if not b:break
            if t==T:finish(t,b,ev);break
            h=hazard(s,doc[:t]);key=feature(s,doc[:t])
            if h:finish(t,b*h,ev+[(key,0)])
            b*=1-h;ev.append((key,1))
        if r is not None:
            rem=T-s
            if len(r)>=rem and r.startswith(doc[s:]):finish(T,weight*a,events)
            elif len(r)<rem and doc[s:].startswith(r):finish(s+len(r),weight*a,events)
    rec(0,(),{},F(1),[])
    if not Z:return Z,{}
    return Z,{k:tuple(v/Z for v in w) for k,w in cnt.items()}

def hazard_controls():
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(3,5)),(tuple(reversed(f)),F(2,5))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    fmt=lambda x:x+b'!';gate=lambda f:F(1,2) if len(f)!=3 else F(0)
    feature=lambda s,p:(p[-1],len(p)-s==1)
    # Arbitrary proper causal minimum hazard (control only, not fitted).
    hazard=lambda s,p:F(3,4) if feature(s,p)[0]==32 else F(1,4)
    n=0;vec=0;cnt=0
    for text in (b'',b'a',b'a b x',b'a b xa b x!',b'a b x a b x!'):
        q=[F(y+1,256*257//2) for y in text]
        for hh in (hazard,lambda s,p:F(1,2)):
            exact,counts=literal_hazard_counts(text,q,parser,write,2,gate,hh,fmt,feature)
            for relative in (False,True):
                g,_=latent_hub_graph(text,q,parser,write,2,gate,None,None,fmt,hazard=hh,relative=relative)
                z,C,M=latent_hazard_counts(g,text,feature)
                base=F(1)
                if relative:
                    for p in q:base*=p
                assert z*base==exact and C==counts
                n+=1;cnt+=len(C)
                g,_=latent_hub_graph(text,q,parser,write,2,gate,None,None,fmt,hazard=hh,relative=relative,one_step=True)
                A,atoms,zz,o,_=predict_sparse(g)
                assert zz==(z,z)
                for y in set(atoms)|{0,32,ord('x')}:
                    ext=text+bytes([y]);e,_=literal_hazard_counts(ext,q+[F(y+1,256*257//2)],parser,write,2,gate,hh,fmt,feature)
                    assert (A*F(y+1,256*257//2)+atoms.get(y,0))*base==e;vec+=1
    return {'hazard_posterior_cases':n,'hazard_feature_count_checks':cnt,'hazard_extension_checks':vec}

def latent_reachable_hub_graph(doc,q,parse_options,write,key_arity,gate,length_end,length_survival,fmt,
                              query_fields=lambda f:f,one_step=False,relative=True,hazard=None,
                              abstract_proposal=None,concrete_proposal=None):
    """Forward reachable-support compiler. Supports arbitrary declared pure
    memory read operator via abstract_proposal(fields,possible) -> (outputs,
    read footprint) and concrete_proposal(fields,read)->bytes/None.
    Default binary/arity-k fold as before. Sound abstract envelope required.
    """
    T=len(doc);assert T==len(q) and all(0<p<=1 for p in q)
    if not T and not one_step:
        g=Graph(1);g.term[0]=Terminal(frozenset(),lambda rd:F(1),F(1),F(1))
        return g,{'controls':1,'arcs':0,'reachable_span_parses':0}
    assert (abstract_proposal is None)==(concrete_proposal is None)
    times=[];out=[];inc=[];terms=[];bucket=defaultdict(list);target_cache={}
    def node(t,phase):
        i=len(times);times.append((t,phase,i));out.append([]);inc.append([]);terms.append(None);return i
    root=node(0,0);bucket[0].append((root,()))
    sink=None if one_step else node(T,2)
    if sink is not None:terms[sink]=Terminal(frozenset(),lambda rd:F(1),F(1),F(1))
    def edge(src,dst,read,d,step,lo,hi,kind,span=None):
        assert 0<=lo<=hi
        if not hi:return
        e=Edge(dst,frozenset(read),frozenset(d),{k:frozenset([v]) for k,v in d.items()},step,lo,hi)
        e.kind=kind
        if span is not None:e.span=span
        out[src].append(e);inc[dst].append((src,e))
    def targets(s,t):
        if t==T and not one_step:return [(sink,F(1),{})]
        key=(s,t)
        if key not in target_cache:
            opts=list(parse_options(doc[s:t]));assert opts and all(p>=0 for _,p in opts) and sum(p for _,p in opts)==1
            r=[]
            for f,p in opts:
                if p:
                    f=tuple(f);i=node(t,0);bucket[t].append((i,f));r.append((i,p,write(f)))
            target_cache[key]=r
        return target_cache[key]
    @lru_cache(None)
    def may(i,k):
        # Calls only for a layer whose incoming list is finalized. Recursive
        # calls are strictly earlier topological (incl phase0→same-time hub).
        if i==root:return frozenset([None])
        r=set()
        for j,e in inc[i]:
            r.update(e.may.get(k,()))
            if k not in e.must:r.update(may(j,k))
        return frozenset(r)
    base_calls=set()
    @lru_cache(None)
    def block(s,n):
        if n==1:return q[s]
        h=n//2;return block(s,h)*block(s+h,h)
    @lru_cache(None)
    def base(s,t):
        base_calls.add((s,t));v=F(1)
        while s<t:
            n=1<<((t-s).bit_length()-1)
            if s:n=min(n,s&-s)
            v*=block(s,n);s+=n
        return v
    def proposal(i,f):
        a=gate(f);assert 0<=a<=1
        fields=tuple(query_fields(f))
        if not a:p,read=frozenset([None]),frozenset()
        elif abstract_proposal is not None:p,read=abstract_proposal(f,lambda k:may(i,k))
        else:p,read=abstract_fold(fields,key_arity,lambda k:may(i,k),fmt)
        p=frozenset(p);read=frozenset(read)
        assert p and all(x is None or (isinstance(x,bytes) and x) for x in p)
        def actual(rd):
            if len(p)==1:return next(iter(p))
            if concrete_proposal is not None:return concrete_proposal(f,rd)
            r=fields[0];stride=key_arity-1
            for z in range(1,len(fields),stride):
                if r is None:break
                r=rd((r,)+fields[z:z+stride])
            return None if r is None else fmt(r)
        return a,p,read,actual
    hubs=0;copy_arcs=0;bg_arcs=0;constant_count=0;hazard_calls=0
    for s in range(T+int(one_step)):
        sources=bucket.get(s,())
        if not sources:continue
        H=None;suffix=doc[s:];rem=T-s
        for i,f in sources:
            a,props,read,get=proposal(i,f);constant_count+=len(props)==1
            def coefficient(p,a=a):return F(1) if p is None else 1-a
            ws=frozenset(coefficient(p) for p in props)
            if max(ws)>0:
                if H is None:H=node(s,1);hubs+=1
                if len(ws)==1:
                    w=next(iter(ws));edge(i,H,(),{},lambda rd,w=w:(w,{}),w,w,'bg_select')
                else:edge(i,H,read,{},lambda rd,get=get,c=coefficient:(c(get(rd)),{}),min(ws),max(ws),'bg_select')
            hits=defaultdict(set)
            if a:
                for p in props:
                    if p is None:continue
                    n=len(p)
                    if not one_step and n>=rem and p.startswith(suffix):hits[T].add(p)
                    elif n<=rem and suffix.startswith(p):hits[s+n].add(p)
            for t,hit in hits.items():
                allhit=hit==props;sc=a/(base(s,t) if relative else F(1))
                for dst,p,d in targets(s,t):
                    w=sc*p
                    def step(rd,w=w,d=d,hit=hit,allhit=allhit,get=get):return (w if allhit or get(rd) in hit else F(0)),d
                    edge(i,dst,() if allhit else read,d,step,w if allhit else F(0),w,'copy_target',(s,t,t==T and not one_step))
                    copy_arcs+=1
            if one_step:
                def atom(p,a=a,suffix=suffix,rem=rem,s=s):
                    if p is None or not a or len(p)<=rem or not p.startswith(suffix):return F(0),(None,F(0))
                    return F(0),(p[rem],a/(base(s,T) if relative else F(1)))
                vs=frozenset(atom(p) for p in props);ws=frozenset(w for _,(_,w) in vs)
                if max(ws)>0:
                    if len(vs)==1:rew=lambda rd,v=next(iter(vs)):v
                    else:rew=lambda rd,get=get,atom=atom:atom(get(rd))
                    term=Terminal(frozenset() if len(vs)==1 else read,lambda rd,r=rew:r(rd)[1][1],min(ws),max(ws))
                    term.reward=rew;terms[i]=term
        if H is None:continue
        surv=F(1)
        for t in range(s+1,T+1):
            cens=t==T and not one_step
            if hazard is None:
                surv=length_survival(t-s)
                if not surv:break
                b=surv if cens else length_end(t-s)
            else:
                if not surv:break
                if cens:b=surv
                else:
                    h=hazard(s,doc[:t]);hazard_calls+=1;assert 0<=h<=1
                    b=surv*h;surv*=1-h
            if not b:continue
            if not relative:b*=base(s,t)
            for dst,p,d in targets(s,t):
                w=b*p
                edge(H,dst,(),d,lambda rd,w=w,d=d:(w,d),w,w,'bg_target',(s,t,cens))
                bg_arcs+=1
        if one_step:
            b=length_survival(T-s+1) if hazard is None else surv
            if b:
                if not relative:b*=base(s,T)
                term=Terminal(frozenset(),lambda rd,b=b:b,b,b);term.reward=lambda rd,b=b:(b,(None,F(0)))
                terms[H]=term
    ordered=sorted(range(len(times)),key=lambda i:times[i]);rid={i:j for j,i in enumerate(ordered)}
    assert rid[root]==0;g=Graph(len(ordered));g.raw_times=[times[i][:2] for i in ordered]
    for i in ordered:
        j=rid[i];g.term[j]=terms[i]
        for e in out[i]:
            e.dst=rid[e.dst];assert j<e.dst;g.out[j].append(e)
    return g,{'controls':len(g.out),'arcs':sum(map(len,g.out)),'hubs':hubs,
              'copy_arcs':copy_arcs,'bg_target_arcs':bg_arcs,'compiled_may':may.cache_info().currsize,
              'constant_fold_controls':constant_count,'reachable_span_parses':len(target_cache),
              'hazard_calls':hazard_calls,'baseline_ranges':len(base_calls),'baseline_blocks':block.cache_info().currsize,
              'relative':relative}

def reachable_controls():
    def parser(w):
        f=tuple(w.split(b' '))
        return [(f,F(3,5)),(tuple(reversed(f)),F(2,5))] if len(f)==3 else [(f,F(1))]
    def write(f):return {(f[0],f[1]):f[2]} if len(f)==3 else {}
    fmt=lambda x:x+b'!';feature=lambda s,p:(p[-1],len(p)-s==1)
    cases=0;cnt=0;arcs=0;dense=0
    hazards=(lambda s,p:F(1,2),lambda s,p:F(1) if p[-1]==32 else F(0),
             lambda s,p:F(1,4) if p[-1]==32 else F(0))
    for text in (b'',b'a',b'a b x',b'a b xa b x!',b'a b x a b x!'):
        q=[F(y+1,256*257//2) for y in text]
        for h in hazards:
            for gv in (F(1,2),F(1)):
                gate=lambda f,gv=gv:gv if len(f)!=3 else F(0)
                args=(text,q,parser,write,2,gate,None,None,fmt)
                g,G=latent_reachable_hub_graph(*args,hazard=h)
                d,D=latent_hub_graph(*args,hazard=h,relative=True)
                z,c,_=latent_hazard_counts(g,text,feature);x,k,_=latent_hazard_counts(d,text,feature)
                assert (z,c)==(x,k);cnt+=len(c)
                g,G=latent_reachable_hub_graph(*args,hazard=h,one_step=True)
                d,D=latent_hub_graph(*args,hazard=h,relative=True,one_step=True)
                a,b,u,_,_=predict_sparse(g);A,B,U,_,_=predict_sparse(d)
                assert (a,b,u)==(A,B,U) and u==(z,z)
                arcs+=G['arcs'];dense+=D.get('active_arcs',D['arcs']);cases+=1
    return {'reachable_cases':cases,'reachable_count_features':cnt,'reachable_arcs':arcs,'draft_hub_active_arcs':dense}
