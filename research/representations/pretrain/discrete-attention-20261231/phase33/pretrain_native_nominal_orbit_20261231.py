"""Exact observer-specific orbit compiler for finite typed atom alphabets.

Model ABI: anchors are concrete atom ids fixed throughout; the control state
and register tuple are the entire hidden state. A row is keyed by equality
type of registers relative to anchors (NOT observer identities), and by type
of each nonanchor live class. Actions carry exact rational row weights.
New atom classes are sampled uniformly without replacement within each
intrinsic type, excluding anchor and live atoms of that type; old dead atoms
can be picked again. A byte-valued Literal and int-valued atom reference are
different. Finite horizon with explicit unresolved mass. Not a time bound.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import permutations,product

def falling(n,k):
    if not 0<=k<=n: return 0
    z=1
    for i in range(k):z*=n-i
    return z

@dataclass(frozen=True)
class Action:
    w:F
    control:object
    regs:tuple
    emit:tuple
    new_types:tuple=()
    stop:bool=False

@dataclass(frozen=True)
class DFA:
    n:int
    start:int
    accepting:frozenset
    step:object
    def effect(self,w):
        out=[]
        for i in range(self.n):
            for c in w:i=self.step(i,c)
            out.append(i)
        return tuple(out)

def byte_observer(w,prefix=True):
    w=bytes(w);n=len(w)+2;dead=n-1;end=n-2
    def step(i,c):
        if i==dead:return dead
        if i==end:return end if prefix else dead
        return i+1 if c==w[i] else dead
    return DFA(n,0,frozenset((end,)),step)

def model_key(q,regs,a,typ):
    """Any hashable identity; ('a',j) fixed anchor. None = empty."""
    live=[];m={}
    out=[]
    for x in regs:
        if x is None:out.append(-1)
        elif x[0]=='a':out.append(x[1])
        else:
            if x not in m:m[x]=a+len(live);live.append(x)
            out.append(m[x])
    return (q,tuple(out),tuple(typ(x) for x in live)),tuple(live)

def canon(regs):
    """Canonicalize anonymous identities by first occurrence inside color."""
    m={};nextid=Counter();out=[]
    for x in regs:
        if x is None or x[0]=='a':out.append(x);continue
        if x not in m:
            c=x[1];m[x]=('h',c,nextid[c]);nextid[c]+=1
        out.append(m[x])
    return tuple(out)

def product_rows(row):
    row=tuple(row)
    if not row or any(not isinstance(a.w,F) or a.w<0 for a in row) or sum((a.w for a in row),F(0))!=1:
        raise ValueError('row must be an exact normalized nonnegative law')
    return row

def valid_action(a,nrefs):
    m=nrefs+len(a.new_types)
    if any(not isinstance(x,int) or x < -1 or x>=m for x in a.regs):raise ValueError('register ref')
    if any(not isinstance(x,bytes) and (not isinstance(x,int) or x<0 or x>=m) for x in a.emit):raise ValueError('emission ref')
    return a

class Colored:
    """Observer quotient. All preprocessing, colors and full bit arithmetic
    charged; capacity counts may be supplied by a separately proven count oracle.
    This reference explicitly enumerates alphabet bytes to establish colors.
    """
    def __init__(self,atoms,types,anchors,dfa,rows):
        self.atoms=tuple(atoms);self.types=tuple(types);self.anchors=tuple(anchors);self.dfa=dfa;self.rows=rows
        if not all(isinstance(x,bytes) for x in self.atoms) or len(set(self.atoms))!=len(self.atoms) or len(self.atoms)!=len(self.types):raise ValueError('atom dictionary')
        if len(set(anchors))!=len(anchors) or any(i<0 or i>=len(atoms) for i in anchors):raise ValueError('anchor')
        self.a=len(anchors);self.fixed=tuple(('a',j) for j in range(self.a));self.anchor_id={x:j for j,x in enumerate(anchors)}
        self.aeff=tuple(dfa.effect(self.atoms[x]) for x in anchors)
        self.colors=[];self.color_type=[];self.count=[];self.color_of={};self.groups=defaultdict(list);m={}
        for i,(w,t) in enumerate(zip(self.atoms,self.types)):
            if i in self.anchor_id:continue
            k=(t,dfa.effect(w))
            if k not in m:
                c=m[k]=len(self.colors);self.colors.append(k[1]);self.color_type.append(t);self.count.append(0);self.groups[t].append(c)
            c=m[k];self.count[c]+=1;self.color_of[i]=c
        self.prep={'atoms':len(atoms),'atom_bytes':sum(map(len,atoms)),'colors':len(self.colors),'observer_states':dfa.n}
        self.rows_cache={};self.edges_cache={};self.allocations=0;self.literal_effects={}
    def typ(self,x):return self.types[self.anchors[x[1]]] if x[0]=='a' else self.color_type[x[1]]
    def effect(self,x):return self.aeff[x[1]] if x[0]=='a' else self.colors[x[1]]
    def init(self,q,concrete_regs):
        # A singleton initializer must fix every occupied atom under the model
        # anchor stabilizer. Nonanchor deterministic identities not admissible.
        if any(i is not None and i not in self.anchor_id for i in concrete_regs):raise ValueError('non-equivariant initial singleton')
        return q,tuple(None if i is None else ('a',self.anchor_id[i]) for i in concrete_regs),self.dfa.start
    def allocations_for(self,live,new_types):
        h=Counter(x[1] for x in live)
        remaining={t:sum(self.count[c]-h[c] for c in C) for t,C in self.groups.items()}
        needed=Counter(new_types)
        if any(n>remaining.get(t,0) for t,n in needed.items()):raise ValueError('nonfeasible positive new-class allocation')
        def walk(i,seq,w):
            if i==len(new_types):yield tuple(seq),w;return
            t=new_types[i];d=remaining[t]
            if d<=0:raise AssertionError('empty allocation')
            for c in self.groups[t]:
                cap=self.count[c]-h[c]
                if not cap:continue
                z=('h',c,h[c]);h[c]+=1;remaining[t]-=1;seq.append(z)
                yield from walk(i+1,seq,w*F(cap,d))
                seq.pop();remaining[t]+=1;h[c]-=1
        yield from walk(0,[],F(1))
    def edges(self,state):
        if state in self.edges_cache:return self.edges_cache[state]
        q,regs,d0=state;k,live=model_key(q,regs,self.a,self.typ)
        if k not in self.rows_cache:self.rows_cache[k]=product_rows(self.rows(*k))
        out=defaultdict(F)
        for j,a in enumerate(self.rows_cache[k]):
            if not a.w:continue
            valid_action(a,self.a+len(live))
            for new,w in self.allocations_for(live,a.new_types):
                self.allocations+=1;refs=self.fixed+live+new;d=d0
                for x in a.emit:
                    if isinstance(x,bytes):
                        if x not in self.literal_effects:self.literal_effects[x]=self.dfa.effect(x)
                        d=self.literal_effects[x][d]
                    else:d=self.effect(refs[x])[d]
                if a.stop:z=('stop',d)
                else:
                    rr=canon(tuple(None if x==-1 else refs[x] for x in a.regs))
                    z=('live',(a.control,rr,d))
                out[z,k,j]+=a.w*w
        if sum(out.values(),F(0))!=1:raise AssertionError('non-normalized quotient')
        ans=tuple((z,k,j,w) for (z,k,j),w in out.items())
        self.edges_cache[state]=ans;return ans
    def run(self,q,regs,T,cap=None,expected=False):
        if T<0:raise ValueError('negative horizon')
        if cap is not None and cap<1:raise ValueError('cap')
        layer={self.init(q,regs):F(1)};layers=[layer] if expected else None;accept=reject=omitted=F(0);peak=1;steps=0
        for t in range(T):
            nex=defaultdict(F);steps+=len(layer)
            for s,p in layer.items():
                for z,k,j,w in self.edges(s):
                    v=p*w
                    if z[0]=='stop':
                        if z[1] in self.dfa.accepting:accept+=v
                        else:reject+=v
                    else:nex[z[1]]+=v
            if cap is not None and len(nex)>cap:
                if expected:raise ValueError('exact counts require no truncation')
                drop=sorted(nex,key=nex.get)[:len(nex)-cap]
                for s in drop:omitted+=nex.pop(s)
            peak=max(peak,len(nex));layer=dict(nex)
            if expected:layers.append(layer)
            if not layer:break
        live=sum(layer.values(),F(0))
        if accept+reject+omitted+live!=1:raise AssertionError('mass')
        report={'accept':accept,'reject':reject,'omitted':omitted,'live':live,'lo':accept,'hi':accept+omitted+live,'peak_retained_frontier':peak,'state_visits':steps,'state_cache':len(self.edges_cache),'allocations':self.allocations,'prep':self.prep}
        if expected:
            # Counts conditional on successful stop in the prescribed horizon,
            # even if a positive live tail remains. No future acceptance count.
            if not accept:raise ValueError('zero accepted mass')
            beta={};counts=defaultdict(F)
            for layer in reversed(layers[:-1]):
                cur={}
                for s,alpha in layer.items():
                    zsum=F(0)
                    for z,k,j,w in self.edges(s):
                        b=(F(z[1] in self.dfa.accepting) if z[0]=='stop' else beta.get(z[1],F(0)))
                        p=w*b;zsum+=p;counts[k,j]+=alpha*p/accept
                    cur[s]=zsum
                beta=cur
            if beta.get(self.init(q,regs),F(0))!=accept:raise AssertionError('outside')
            report['counts']=dict(counts)
        return report

class Direct:
    """Exact concrete baseline. Same model rows, arbitrary valid alphabet."""
    def __init__(self,atoms,types,anchors,dfa,rows):
        self.atoms=tuple(atoms);self.types=tuple(types);self.anchors=tuple(anchors);self.dfa=dfa;self.rows=rows;self.a=len(anchors)
        self.anchor_id={x:j for j,x in enumerate(anchors)};self.fixed=tuple(('a',j) for j in range(self.a))
        self.eff=tuple(dfa.effect(w) for w in atoms);self.allocations=0
    def wrap(self,i):return None if i is None else ('a',self.anchor_id[i]) if i in self.anchor_id else ('c',i)
    def val(self,x):return self.anchors[x[1]] if x[0]=='a' else x[1]
    def typ(self,x):return self.types[self.val(x)]
    def effect(self,x):return self.eff[self.val(x)]
    def allocation(self,live,new_types):
        used=set(self.anchors)|{self.val(x) for x in live}
        avail=defaultdict(list)
        for i,t in enumerate(self.types):
            if i not in used:avail[t].append(i)
        if any(n>len(avail[t]) for t,n in Counter(new_types).items()):raise ValueError('nonfeasible positive new-class allocation')
        def walk(i,seq,w):
            if i==len(new_types):yield tuple(seq),w;return
            t=new_types[i];L=avail[t];d=len(L)
            for k in range(d):
                x=L.pop(k);seq.append(('c',x))
                yield from walk(i+1,seq,w/F(d))
                seq.pop();L.insert(k,x)
        yield from walk(0,[],F(1))
    def run(self,q,regs,T):
        D={(q,tuple(self.wrap(i) for i in regs),self.dfa.start):F(1)};accept=reject=F(0);peak=1;visits=0
        for i in range(T):
            nex=defaultdict(F);visits+=len(D)
            for (q,R,d0),p in D.items():
                k,live=model_key(q,R,self.a,self.typ)
                for a in product_rows(self.rows(*k)):
                    if not a.w:continue
                    valid_action(a,self.a+len(live))
                    for new,w in self.allocation(live,a.new_types):
                        self.allocations+=1;refs=self.fixed+live+new;d=d0
                        for x in a.emit:d=self.dfa.effect(x)[d] if isinstance(x,bytes) else self.effect(refs[x])[d]
                        v=p*a.w*w
                        if a.stop:
                            if d in self.dfa.accepting:accept+=v
                            else:reject+=v
                        else:nex[a.control,tuple(None if x==-1 else refs[x] for x in a.regs),d]+=v
            D=nex;peak=max(peak,len(D))
            if not D:break
        live=sum(D.values(),F(0))
        return {'accept':accept,'reject':reject,'live':live,'peak':peak,'state_visits':visits,'allocations':self.allocations}

def canonical_pair(x,y,anchors,tags=None):
    """Canonical joint equality orbit for token sequences (not unknown scopes).
    Source-only canonical keys and output action keys; anchors fixed in order.
    tags maps a data atom to an intrinsic type, default one type.
    """
    tags=(lambda _:0) if tags is None else tags
    fixed={a:('a',i) for i,a in enumerate(anchors)};m=dict(fixed);count=Counter()
    def enc(seq):
        out=[]
        for x in seq:
            if x not in m:
                t=tags(x);m[x]=('x',t,count[t]);count[t]+=1
            out.append(m[x])
        return tuple(out)
    return enc(x),enc(y)

def template_mass(N,k,r,consistent=True):
    """Prefix event uniform fresh relabeling on one finite equality orbit.
    N universe size, k fixed occupied anchors, r distinct observed fresh classes."""
    if not consistent:return F(0)
    z=falling(N-k,r)
    return F(1,z) if z else F(0)
