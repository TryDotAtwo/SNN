"""Lossless source-grammar search for tied deterministic persistent state.

Only training tape compression. No grammar parse is exposed as a prediction
input. All accepted models use actual causal event keys and deterministic
complete memory. Directed integer log2 ticks are supplied by local options.
Hard process AS remains caller's authority; Budget bounds named live payload
and operation records, not interpreter allocations, allocator slack or I/O.
"""
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from time import perf_counter
import math

class Refused(RuntimeError): pass
class Infeasible(RuntimeError): pass

class Budget:
    def __init__(self, work, payload, records, seconds):
        if min(work,payload,records)<0 or not math.isfinite(seconds) or seconds<0: raise ValueError("resource contract")
        if any(type(x)is not int for x in (work,payload,records)):raise ValueError("integer named caps")
        self.workcap,self.bytecap,self.reccap=work,payload,records
        self.end=perf_counter()+seconds
        self.work=self.live=self.records=self.peak=self.peak_records=0
    def check(self):
        if perf_counter()>=self.end: raise Refused("deadline")
    def charge(self,n=1,records=None,kind=None):
        self.check()
        if n<0 or self.work+n>self.workcap: raise Refused("named work")
        if records is not None and records>self.reccap: raise Refused("external named records")
        self.work+=n
    def hold(self,b=0,r=0):
        self.check()
        if min(b,r)<0 or self.live+b>self.bytecap or self.records+r>self.reccap: raise Refused("live named payload")
        self.live+=b; self.records+=r
        self.peak=max(self.peak,self.live);self.peak_records=max(self.peak_records,self.records)
    def drop(self,b=0,r=0):
        self.live-=b;self.records-=r
        assert min(self.live,self.records)>=0
    def available(self,b=0,r=0):
        return self.live+b<=self.bytecap and self.records+r<=self.reccap

class Lease:
    def __init__(self,W):self.W=W;self.b=self.r=0
    def add(self,b=0,r=0):
        self.W.hold(b,r);self.b+=b;self.r+=r
    def remove(self,b=0,r=0):
        assert 0<=b<=self.b and 0<=r<=self.r
        self.W.drop(b,r);self.b-=b;self.r-=r
    def close(self):
        self.W.drop(self.b,self.r);self.b=self.r=0

class Grammar:
    """Immutable packed SLP. atom[x]>=0 is leaf; otherwise left,right<x.
    Empty docs represented by root -1. Every actual atom kept exactly.
    Builder uses binary carries + exact pair interning, not suffix selection.
    Alternative lossless input grammars may be supplied after caller validation.
    """
    def __init__(self,W):
        self.W=W;self.L=Lease(W)
        self.atom=array('q');self.left=array('q');self.right=array('q')
        self.length=array('Q');self.first=array('q');self.roots=array('q')
        if any(a.itemsize!=8 for a in (self.atom,self.left,self.right,self.length,self.first,self.roots)):raise Refused("64-bit packed ABI")
        self.N=0
    @classmethod
    def build(cls,docs,W):
        G=cls(W); tmp=Lease(W); idx={}
        def node(k,a,b):
            key=(k,a,b)
            if key in idx:return idx[key]
            G.L.add(40,1);tmp.add(0,1)
            x=len(G.atom);n=1 if k>=0 else G.length[a]+G.length[b]
            if x>=2**63 or not 0<n<2**64:raise Refused("SLP field width")
            G.atom.append(k);G.left.append(a);G.right.append(b)
            G.length.append(n);G.first.append(k if k>=0 else G.first[a])
            idx[key]=x;return x
        try:
            for D in docs:
                stack=[]
                for k in D:
                    W.charge()
                    if type(k)is not int or not 0<=k<2**63:raise ValueError("atom ID")
                    x=node(k,-1,-1);h=0
                    while stack and stack[-1][0]==h:
                        W.charge(); _,y=stack.pop();tmp.remove(0,1)
                        x=node(-1,y,x);h+=1
                    tmp.add(0,1);stack.append((h,x))
                x=-1
                for h,y in stack:
                    W.charge();x=y if x<0 else node(-1,x,y)
                tmp.remove(0,len(stack))
                G.L.add(8,1);G.roots.append(x)
                if x>=0:G.N+=G.length[x]
                if G.N>=2**64:raise Refused("total source length width")
            return G
        except (Refused,MemoryError):
            G.close();raise
        except BaseException:
            G.close();raise
        finally:tmp.close()
    def seq(self,x):
        """Streaming expansion; stack bounded by grammar height. Exact fallback."""
        stack=[];tmp=Lease(self.W)
        try:
            if x>=0:tmp.add(0,1);stack.append(x)
            while stack:
                self.W.charge();a=stack.pop();tmp.remove(0,1)
                if self.atom[a]>=0:yield self.atom[a]
                else:
                    tmp.add(0,2);stack.append(self.right[a]);stack.append(self.left[a])
        finally:tmp.close()
    def docs(self):
        for r in self.roots:yield self.seq(r)
    def occurrences(self):
        """Caller owns returned named array until lease closed."""
        L=Lease(self.W)
        try:
            n=len(self.atom);L.add(8*n,n);O=array('Q',[0])*n
            for r in self.roots:
                if r>=0:O[r]+=1
            for x in range(n-1,-1,-1):
                self.W.charge()
                if self.atom[x]<0:
                    O[self.left[x]]+=O[x];O[self.right[x]]+=O[x]
            return O,L
        except BaseException:L.close();raise
    def follow_profiles(self):
        """Exact immediately following atom histogram for each repeated block.
        -1 denotes external document end, not an emitted STOP. Profiles overlap.
        Stream lifetime; caller must not retain dicts without own resource charge.
        """
        W=self.W;L=Lease(W);FOL={}
        def put(x,a,n):
            if not n:return
            if x not in FOL:L.add(0,1);FOL[x]={}
            d=FOL[x]
            if a not in d:L.add(0,1);d[a]=0
            d[a]+=n
        try:
            for r in self.roots:
                if r>=0:put(r,-1,1)
            for x in range(len(self.atom)-1,-1,-1):
                W.charge();d=FOL.pop(x,None)
                if d is None:continue
                m=sum(d.values())
                if self.atom[x]<0:
                    y,z=self.left[x],self.right[x]
                    put(y,self.first[z],m)
                    for a,n in d.items():W.charge();put(z,a,n)
                if m>1 and any(a>=0 for a in d):yield x,m,d
                L.remove(0,1+len(d))
        finally:L.close()
    def close(self):self.L.close();self.atom=self.left=self.right=self.length=self.first=self.roots=()

@dataclass(frozen=True)
class Option:
    dst:int
    lo:int
    hi:int
    need:tuple # sorted tuple of (group ID, original option ID): complete local reads

def ok(o,D):
    return all(v in D[g] for g,v in o.need)
def check_option(o,K,D):
    if not 0<=o.dst<K or not isinstance(o.lo,int) or not isinstance(o.hi,int) or o.lo>o.hi:
        raise ValueError("directed local option")
    if tuple(sorted(dict(o.need).items()))!=o.need:raise ValueError("local parameter identity")
    if any(not 0<=g<len(D) for g,v in o.need):raise ValueError("parameter group")

class Matrix:
    """Sparse packed rows, exact max upper ticks and witness index/mid."""
    def __init__(self,K,W):
        self.K=K;self.L=Lease(W)
        try:
            self.L.add(8*(K+1),K+1)
            self.off=array('Q',[0]);self.dst=array('I');self.score=array('q');self.wit=array('Q')
            if self.dst.itemsize!=4 or any(a.itemsize!=8 for a in (self.off,self.score,self.wit)):raise Refused("matrix ABI")
        except BaseException:self.close();raise
    def add(self,t,s,w):
        if not -(2**63)<=s<2**63 or not 0<=w<2**64:raise Refused("packed tick/witness width")
        self.L.add(20,1);self.dst.append(t);self.score.append(s);self.wit.append(w)
    def endrow(self):self.off.append(len(self.dst))
    def row(self,s):
        for i in range(self.off[s],self.off[s+1]):yield self.dst[i],self.score[i],self.wit[i]
    def at(self,s,t):
        # Small/sparse rows; exact search. No hidden default.
        for a,b,c in self.row(s):
            if a==t:return b,c
        raise ValueError("missing backtrace entry")
    def close(self):self.L.close();self.off=self.dst=self.score=self.wit=()

class Relax:
    """Local options(atom,start,D) finite pure iterable, stable order.
    The option provider must include the actual local effect of every coherent
    assignment, and each option's needs must certify its actual effect and
    enclosure (all read groups). Unknown effects must be represented, not dropped.
    """
    def __init__(self,G,K,local,D,V,W):
        if not 0<K<2**32:raise Refused("state ID width")
        self.G,self.K,self.local,self.D,self.V,self.W=G,K,local,D,V,W
        self.M=[];self.L=Lease(W)
    def run(self,start=0):
        G,K,W=self.G,self.K,self.W
        try:
            self.L.add(0,len(G.atom))
            scratch=Lease(W)
            try:
                for x in range(len(G.atom)):
                    W.charge();M=Matrix(K,W)
                    try:self.M.append(M)
                    except BaseException:M.close();raise
                    for s in range(K):
                        W.charge();best={}
                        allowed=self.V.get((x,s))
                        def update(t,v,w):
                            if allowed is not None and t not in allowed:return
                            old=best.get(t)
                            if old is None:scratch.add(0,1)
                            if old is None or v>old[0]:best[t]=(v,w)
                        if G.atom[x]>=0:
                            for i,o in enumerate(self.local(G.atom[x],s,self.D)):
                                W.charge();check_option(o,K,self.D)
                                if ok(o,self.D):update(o.dst,o.hi,i)
                        else:
                            A,B=self.M[G.left[x]],self.M[G.right[x]]
                            for m,v,_ in A.row(s):
                                for t,z,_ in B.row(m):
                                    W.charge();update(t,v+z,m)
                        for t,(v,w) in sorted(best.items()):
                            M.add(t,v,w)
                        M.endrow();scratch.remove(0,len(best))
            finally:scratch.close()
            U=0;ends=[]
            for x in G.roots:
                W.charge()
                if x<0:ends.append(start);continue
                z=max(self.M[x].row(start),key=lambda a:(a[1],-a[0]),default=None)
                if z is None:return None
                U+=z[1];ends.append(z[0])
            self.L.add(0,len(ends));self.ends=tuple(ends)
            return U
        except BaseException:self.close();raise
    def demands(self,start=0,profiles=False):
        """One max relaxed path per root, compressed multiplicities. Returns
        caller-owned demand/profile objects with lease; no occurrence expansion.
        Tie choice is proposal only, not proof of conflict for all max paths.
        """
        W,G,K=self.W,self.G,self.K
        L=Lease(W);occ={};need={};macro={};prof={}
        def add(D,k,n):
            if k not in D:L.add(0,1);D[k]=0
            D[k]+=n
        def put(x,s,t,n):
            if x not in occ:L.add(0,1);occ[x]={}
            add(occ[x],(s,t),n)
        try:
            for x,t in zip(G.roots,self.ends):
                if x>=0:put(x,start,t,1)
            for x in range(len(G.atom)-1,-1,-1):
                W.charge();A=occ.pop(x,None)
                if A is None:continue
                for (s,t),n in A.items():
                    W.charge();v,k=self.M[x].at(s,t)
                    # Repeated block + identical incoming state -> identical
                    # end state in every coherent deterministic model.
                    add(macro,(x,s,t),n)
                    if G.atom[x]>=0:
                        found=None
                        for i,o in enumerate(self.local(G.atom[x],s,self.D)):
                            W.charge()
                            if i==k:found=o;break
                        if found is None or found.dst!=t or found.hi!=v or not ok(found,self.D):raise ValueError("impure local option ABI")
                        for g,a in found.need:add(need,(g,a),n)
                        if profiles:add(prof,(s,G.atom[x]),n)
                    else:
                        put(G.left[x],s,k,n);put(G.right[x],k,t,n)
                L.remove(0,1+len(A))
            return need,macro,prof,L
        except BaseException:L.close();raise
    def close(self):
        for M in self.M:M.close()
        self.M=[];self.L.close()

def stream_relax(docs,K,local,D,W,start=0):
    """Exact same occurrence-wise relaxation, dropping virtual macro constraints.
    Lower-memory upper fallback, no path witness. docs() must be reusable.
    """
    L=Lease(W);L.add(0,2*K);U=0
    try:
        for A in docs():
            q={start:0}
            for a in A:
                z={}
                for s,v in q.items():
                    for o in local(a,s,D):
                        W.charge();check_option(o,K,D)
                        if ok(o,D):
                            b=v+o.hi
                            if o.dst not in z or b>z[o.dst]:z[o.dst]=b
                if not z:return None
                q=z
            U+=max(q.values())
        return U
    finally:L.close()

def exact_replay(docs,K,local,assignment,W,start=0):
    """Independent chronological replay with singleton tied options.
    Multiple entries allowed only when their deterministic effect/enclosure agree.
    The actual decoded physical model must also be verified by the caller.
    """
    D=tuple(frozenset((v,)) for v in assignment);lo=hi=0
    for A in docs():
        s=start
        for a in A:
            choice=None
            for o in local(a,s,D):
                W.charge();check_option(o,K,D)
                if ok(o,D):
                    z=(o.dst,o.lo,o.hi)
                    if choice is not None and choice!=z:raise ValueError("nonfunctional local semantics")
                    choice=z
            if choice is None:raise Infeasible("missing actual local effect")
            s,l,h=choice;lo+=l;hi+=h
    return lo,hi

@dataclass(frozen=True)
class Receipt:
    cp:bytes
    lo:int
    hi:int
    assignment:tuple
    @property
    def size(self):return len(self.cp)

class Search:
    """Finite offered domain; no hidden completion or heuristic exclusion.
    verify(assignment,W) builds/decodes actual CP and independently scores
    the whole chronological tape on the same reference; returns Receipt.
    fee_lower(D) is safe lower in ticks, including all shared code costs.
    Cheap majority repairs are proposals only. Unvisited/refused bound retained.
    Shape fixes K and actual typed event-key ports, not candidate transitions.
    """
    def __init__(self,docs,G,K,local,domains,verify,fee_lower,oldcp,bits,cap,W,raw_upper,start=0,route="auto"):
        self.docs,self.G,self.K,self.local=docs,G,K,local
        self.D=tuple(frozenset(d) for d in domains)
        if any(not d for d in self.D) or not 0<=start<K or bits<0 or cap<len(oldcp) or route not in ("auto","grammar","stream"):raise ValueError("finite contract")
        self.verify,self.fee_lower,self.W=verify,fee_lower,W
        self.oldcp,self.bits,self.cap,self.start=bytes(oldcp),bits,cap,start
        self.raw_upper,self.route=raw_upper,route
        self.count=getattr(getattr(local,"__self__",None),"option_count",None)
        self.codec=getattr(verify,"__self__",None)
        self.best=Receipt(self.oldcp,0,0,())
        self.visited=self.pruned=self.proposals=self.fallback=0
    def fee(self,R):return (8*(R.size-len(self.oldcp)))<<self.bits
    def lower(self):return self.best.lo-self.fee(self.best)
    def trial(self,a):
        self.W.charge();self.proposals+=1
        a=tuple(a)
        try:
            screen=getattr(self.codec,"screen",None)
            R=None
            if self.G is not None and screen is not None:
                try:
                    S=screen(a,self.G,self.W)
                    if S.size>self.cap:raise Infeasible("actual physical cap")
                    if S.hi-self.fee(S)<=self.lower():return S # exclusion only; not accepted
                    R=self.codec.verify_cp(S.cp,a,self.W)
                except Refused:R=None
            if R is None:R=self.verify(a,self.W)
        except Exception as e:
            # Existing exact scorer/codec resource exceptions must be
            # translated rather than interpreted as impossible candidates.
            if type(e).__name__ in ("Unresolved","Refused") and not isinstance(e,Refused):raise Refused(str(e)) from e
            raise
        if R is None:raise Refused("unsettled actual code/domain")
        if type(R.cp)is not bytes or R.lo>R.hi or R.assignment!=tuple(a):raise ValueError("verified receipt")
        if R.size>self.cap:raise Infeasible("actual physical cap")
        if R.lo-self.fee(R)>self.lower():self.best=R
        return R
    def use_grammar(self,D):
        G,K,W=self.G,self.K,self.W
        if G is None or self.route=="stream":return False
        if self.route=="grammar":return True
        if not W.available(8*(K+1)*len(G.atom),(K+2)*len(G.atom)):return False
        if len(G.atom)>=G.N:return False
        if self.count is None:
            # Only structural work proxy for arbitrary option provider.
            return len(G.atom)*K<=G.N
        O,L=G.occurrences()
        try:
            direct=0;grammar=0
            for x in range(len(G.atom)):
                W.charge()
                if G.atom[x]>=0:
                    n=0
                    for s in range(K):W.charge();n+=self.count(G.atom[x],s,D)
                    grammar+=n+K+1;direct+=n*O[x]
                else:grammar+=K**3+K+1
            return grammar<=direct
        finally:L.close()
    def run(self):
        W=self.W;L=Lease(W);stack=[];pending=None;unresolved=None;active=None;current_n=0
        def maxu(a,b):return b if a is None else a if b is None else max(a,b)
        def push(D,V,U):
            # named domain entries (immutable values may share actual storage)
            n=len(D)+sum(map(len,D))+len(V)+sum(map(len,V.values()))+1
            L.add(0,n);stack.append((D,V,U,n))
        def split(D,V,U,kind,k,v):
            if kind=="g":
                rest=D[k]-{v};A=list(D);A[k]=frozenset((v,))
                B=list(D);B[k]=rest
                if rest:push(tuple(B),dict(V),U)
                push(tuple(A),dict(V),U)
            else:
                old=V.get(k,frozenset(range(self.K)));rest=old-{v}
                if rest:
                    B=dict(V);B[k]=rest;push(D,B,U)
                A=dict(V);A[k]=frozenset((v,));push(D,A,U)
        try:
            pending=self.raw_upper+((8*len(self.oldcp))<<self.bits)
            initial=min(pending,self.raw_upper-self.fee_lower(self.D))
            pending=initial;push(self.D,{},initial);pending=None
            while stack:
                if current_n:L.remove(0,current_n);current_n=0
                D,V,parent,n=stack.pop();current_n=n;active=parent
                W.charge();self.visited+=1
                if parent<=self.lower():self.pruned+=1;active=None;continue
                if all(len(d)==1 for d in D):
                    try:
                        R=self.trial([next(iter(d)) for d in D])
                        # It may be outside virtual constraints; then this
                        # is merely a safe relaxed upper for the singleton.
                        unresolved=maxu(unresolved,min(parent,R.hi-self.fee(R)))
                    except Infeasible:pass
                    active=None;continue
                E=None;dem=None;workL=Lease(W)
                try:
                    # A witness is valuable only if repeated blocks exist;
                    # otherwise low live streaming route avoids O(N*K^2).
                    try:use=self.use_grammar(D)
                    except (Refused,MemoryError):use=False;self.fallback+=1
                    if use:
                        E=Relax(self.G,self.K,self.local,D,V,W)
                        try:U=E.run(self.start)
                        except (Refused,MemoryError):
                            E.close();E=None;self.fallback+=1
                            U=stream_relax(self.docs,self.K,self.local,D,W,self.start)
                    else:U=stream_relax(self.docs,self.K,self.local,D,W,self.start)
                    if U is None:self.pruned+=1;active=None;continue
                    bound=min(parent,U-self.fee_lower(D));active=bound
                    if bound<=self.lower():self.pruned+=1;active=None;continue
                    gcount={};mcount={}
                    def addcount(M,k,v,n):
                        if k not in M:workL.add(0,1);M[k]={}
                        if v not in M[k]:workL.add(0,1);M[k][v]=0
                        M[k][v]+=n
                    if E is not None:
                        a,b,_,dem=E.demands(self.start)
                        for (g,v),n0 in a.items():W.charge();addcount(gcount,g,v,n0)
                        for (x,s,t),n0 in b.items():W.charge();addcount(mcount,(x,s),t,n0)
                        workL.add(0,len(D));proposal=[]
                        for g,d in enumerate(D):
                            C=gcount.get(g,{})
                            proposal.append(max(d,key=lambda v:(C.get(v,0),-v)))
                        try:self.trial(proposal)
                        except Infeasible:pass
                    if bound<=self.lower():self.pruned+=1;active=None;continue
                    conflict=None
                    for kind,M in (("g",gcount),("m",mcount)):
                        for k,C in M.items():
                            W.charge()
                            if len(C)>1:
                                v=max(C,key=lambda t:(C[t],-t));q=(sum(C.values())-C[v],kind,k,v)
                                if conflict is None or q[0]>conflict[0]:conflict=q
                    if conflict is not None:
                        _,kind,k,v=conflict
                    else:
                        k=next(g for g,d in enumerate(D) if len(d)>1)
                        kind="g";v=max(D[k],key=lambda t:(gcount.get(k,{}).get(t,0),-t))
                    # Retain the whole parent's bound until *both* children
                    # safely queued. Coherent raw witness not a paid optimum
                    # unless its real fee and directed lower settle bound.
                    pending=bound;split(D,V,bound,kind,k,v);pending=None;active=None
                finally:
                    workL.close()
                    if dem is not None:dem.close()
                    if E is not None:E.close()
        except (Refused,MemoryError):
            unresolved=maxu(unresolved,maxu(active,pending))
        except Exception as e:
            if type(e).__name__ not in ("Refused","Unresolved"):raise
            unresolved=maxu(unresolved,maxu(active,pending))
        finally:
            for D,V,U,n in stack:unresolved=maxu(unresolved,U)
            L.close()
        U=max(self.lower(),unresolved if unresolved is not None else self.lower())
        return dict(winner=self.best,paid_lower=self.lower(),paid_upper=U,
                    status="complete" if U<=self.lower() else "unresolved",visited=self.visited,
                    pruned=self.pruned,proposals=self.proposals,stream_fallback=self.fallback,
                    work=W.work,named_peak_payload=W.peak,named_peak_records=W.peak_records)

@dataclass(frozen=True)
class Atom:
    key:int # actual causal input; raw y observed before state transition
    y:int
    lo:F
    hi:F
    def __post_init__(self):
        if type(self.y)is not int or type(self.key)is not int or not isinstance(self.lo,(int,F)) or not isinstance(self.hi,(int,F)) or not 0<=self.y<256 or not 0<self.lo<=self.hi<=1:raise ValueError("actual target interval")
        object.__setattr__(self,"lo",F(self.lo));object.__setattr__(self,"hi",F(self.hi))

def row_interval(row,A,bits,ticks):
    # existing PST positive shadow+singleton specialists; r decreases in old p
    l=ticks(row.prob(A.hi,A.y)/A.hi,max(2,bits))[0]
    h=ticks(row.prob(A.lo,A.y)/A.lo,max(2,bits))[1]
    d=1<<max(0,2-bits)
    return l//d,-(-h//d)

class ByteModel:
    """Actual PST1 compiler for a byte-key persistent state lift over any
    separately supported proper old reader. No fixed suffix or fixed map menu:
    destinations are all K states (or caller's neutral projection fibers).
    Existing PST1 standard Online supports FNG only; use Overlay below with
    an actual registered old law reader for other base CPs.
    """
    def __init__(self,oldcp,K,atoms,docs,rows,bits,allowed=None,keys=None,cap=None):
        from predictive_state_operations import Model, Row, ticks
        self.Model,self.Row,self.ticks=Model,Row,ticks
        self.oldcp,self.K,self.atoms,self.docs,self.bits=bytes(oldcp),K,atoms,docs,bits
        self.rows=tuple(dict.fromkeys((Row(),)+tuple(rows)))
        self.keys=tuple(sorted({a.key for a in atoms} if keys is None else set(keys)))
        self.cap=cap
        if any(a.key!=a.y or a.key not in self.keys for a in atoms) or any(type(y)is not int or not 0<=y<256 for y in self.keys) or not K or bits<0:raise ValueError("byte-only compiled interface")
        self.group={(y,s):K+i*K+s for i,y in enumerate(self.keys) for s in range(K)}
        self.domains=tuple(tuple(range(len(self.rows))) for s in range(K))+tuple(
            tuple(range(K)) if allowed is None else tuple(allowed(y,s)) for y in self.keys for s in range(K))
        if any(not d or any(not 0<=t<K for t in d) for d in self.domains[K:]):raise ValueError("typed lift destinations")
    def atom(self,a):
        A=a if isinstance(a,Atom) else self.atoms[a]
        if A.key!=A.y or A.key not in self.keys:raise ValueError("actual byte-key contract")
        return A
    def local(self,a,s,D):
        A=self.atom(a);g=self.group[A.key,s]
        for j in sorted(D[s]):
            l,h=row_interval(self.rows[j],A,self.bits,self.ticks)
            for t in sorted(D[g]):yield Option(t,l,h,((s,j),(g,t)))
    def option_count(self,a,s,D):
        A=self.atom(a);return len(D[s])*len(D[self.group[A.key,s]])
    def fee_lower(self,D):
        # Wrapper always retains entire old physical CP. Neutral OFF costs zero.
        # No invented additive compression fee for a map dictionary.
        return 0
    def compile(self,assignment,W):
        K=self.K;rows=tuple(self.rows[assignment[s]] for s in range(K))
        if all(r==self.Row() for r in rows):return self.oldcp
        I=tuple(range(K));table={}
        for y in self.keys:
            W.charge(K);table[y]=tuple(assignment[self.group[y,s]] for s in range(K))
        # Remove unreachable states over ALL byte inputs, not FIT-only.
        reachable={0};todo=[0];maps=set(table.values())|{I}
        while todo:
            s=todo.pop()
            for f in maps:
                W.charge();t=f[s]
                if t not in reachable:reachable.add(t);todo.append(t)
        S=tuple(sorted(reachable));idx={s:j for j,s in enumerate(S)}
        rows=tuple(rows[s] for s in S);I=tuple(range(len(S)))
        table={y:tuple(idx[f[s]] for s in S) for y,f in table.items()}
        if all(r==self.Row() for r in rows):return self.oldcp
        full=tuple(table.get(y,I) for y in range(256))
        counts=Counter(full);modal=min(counts,key=lambda f:(-counts[f],f))
        best=None
        for default in dict.fromkeys((I,modal)): # actual offered direct/modal code, not global layout optimum
            ops=[default];dispatch=[]
            for y,f in enumerate(full):
                W.charge()
                if f==default:continue
                if f not in ops:ops.append(f)
                dispatch.append((bytes([y]),ops.index(f)))
            cp=self.Model(self.oldcp,rows,tuple(ops),0,tuple(dispatch),1).wire(W)
            if best is None or (len(cp),cp)<(len(best),best):best=cp
        return best
    def screen(self,assignment,G,W):
        """Same decoded actual code, deterministic SLP transfer, safe upper
        using directed binned atoms. No acceptance without chronology.
        """
        cp=self.compile(assignment,W)
        if self.cap is not None and len(cp)>self.cap:raise Infeasible("actual CP cap")
        if cp==self.oldcp:return Receipt(cp,0,0,assignment)
        M=self.Model.read(cp);K=M.K;n=len(G.atom);L=Lease(W)
        try:
            L.add(20*K*n,3*K*n);T=array('I');A=array('q');B=array('q')
            if T.itemsize!=4 or A.itemsize!=8:raise Refused("deterministic transfer ABI")
            for x in range(n):
                for s in range(K):
                    W.charge()
                    if G.atom[x]>=0:
                        z=self.atoms[G.atom[x]];t=M.action(bytes([z.y]))[s]
                        l,h=row_interval(M.rows[s],z,self.bits,self.ticks)
                    else:
                        y,q=G.left[x],G.right[x];j=y*K+s;k=q*K+T[j]
                        t=T[k];l=A[j]+A[k];h=B[j]+B[k]
                    if not -(2**63)<=l<=h<2**63:raise Refused("deterministic tick width")
                    T.append(t);A.append(l);B.append(h)
            lo=hi=0
            for x in G.roots:
                W.charge()
                if x>=0:lo+=A[x*K];hi+=B[x*K]
            return Receipt(cp,lo,hi,assignment)
        finally:L.close()
    def verify(self,assignment,W):
        cp=self.compile(assignment,W)
        return self.verify_cp(cp,assignment,W)
    def verify_cp(self,cp,assignment,W):
        if self.cap is not None and len(cp)>self.cap:raise Infeasible("actual CP cap")
        if cp==self.oldcp:return Receipt(cp,0,0,assignment)
        M=self.Model.read(cp)
        if M.base!=self.oldcp or M.mode!=1 or any(len(g)!=1 for g in M.dispatch):raise ValueError("actual byte interface")
        lo=hi=0
        for D in self.docs():
            s=0
            for a in D:
                W.charge();A=self.atom(a)
                l,h=row_interval(M.rows[s],A,self.bits,self.ticks);lo+=l;hi+=h
                s=M.action(bytes([A.y]))[s]
        return Receipt(cp,lo,hi,assignment)

class Overlay:
    """Prospective exact byte law for compiled byte-only PST1 over actual base.
    open_old(cp) must supply reset(), law() proper exact 256-tuple, observe(y)
    advancing *only* on actual byte. Caller chooses supported base and charges
    complete old observer/entropy cost. OFF is its existing reader instead.
    """
    def __init__(self,cp,open_old):
        from predictive_state_operations import Model
        self.M=Model.read(cp)
        if self.M.mode!=1 or any(len(g)!=1 for g in self.M.dispatch):raise ValueError("byte-only overlay")
        self.B=open_old(self.M.base);self.reset()
    def reset(self):self.B.reset();self.s=0
    def law(self):return self.M.rows[self.s].law(self.B.law())
    def observe(self,y):
        p=self.law()[y];self.B.observe(y);self.s=self.M.action(bytes([y]))[self.s];return p

def profile_gain(atoms,counts,row,bits,ticks,W):
    lo=hi=0
    for a,n in counts.items():
        if a<0:continue
        W.charge();l,h=row_interval(row,atoms[a],bits,ticks);lo+=n*l;hi+=n*h
    return lo,hi

def profile_rows(atoms,counts,bits,row_cap,W):
    """Finite *proposal* generation from actual continuation profile, not an
    exhaustive row search. Fit mixture along empirical categorical head and
    highest derivative singleton using exact rational derivative bisection.
    Bisection stopping from actual tick resolution, candidate row wire cap,
    and resource budget; leave explicit partial if refused.
    """
    from predictive_state_operations import Row,ticks
    C={a:n for a,n in counts.items() if a>=0 and n>0}
    if not C or row_cap<1:return (Row(),)
    H0=Counter();g=Counter()
    # Directed dyadic sum per rational term prevents explosive common
    # denominator growth from summing unrelated observed probabilities.
    db=bits+len(C).bit_length()+1;D=1<<db
    for a,n in C.items():
        W.charge();A=atoms[a];H0[A.y]+=n
        v=n/A.hi;g[A.y]+=(v.numerator*D)//v.denominator
    heads=[dict(H0),{max(g,key=lambda y:(g[y],-y)):1}]
    best=[Row()]
    for H in heads:
        S=sum(H.values());L=F(0);U=F(1);winner=Row();value=0
        def derivative(t):
            l=h=0
            for a,n in C.items():
                W.charge();A=atoms[a];z=F(H.get(A.y,0),S)/A.hi-1
                v=n*z/(1+t*z);p=v.numerator*D;d=v.denominator
                l+=p//d;h+=-(-p//d)
            return l,h
        dl,dh=derivative(L)
        if dh<=0:continue
        # Declared actual row-cap bits define the finite dyadic proposal
        # depth, not an all-arithmetic eligibility exclusion.
        for _ in range(8*row_cap):
            W.charge();t=(L+U)/2;n,d=t.numerator,t.denominator
            r=Row((d-n)*S,tuple((y,n*k)for y,k in H.items() if n*k))
            p,q=derivative(t)
            if len(r.wire())<=row_cap:
                l,h=profile_gain(atoms,C,r,bits,ticks,W)
                if l>value:winner,value=r,l
            if p>0:L=t
            elif q<0:U=t
            else:break # derivative ambiguity smaller than score tick
            if 2*F(max(abs(p),abs(q)),D)*(U-L)<=F(1,1<<bits):break
        best.append(winner)
    return tuple(dict.fromkeys(best))

def seed_rows(G,atoms,bits,row_cap,W):
    """Rows from all actually repeated grammar blocks' continuation profiles
    until declared resource limit. Returned menu may be partial.
    Receiver owns the physical menu payload, not allocated by this routine.
    """
    from predictive_state_operations import Row
    R={Row()};L=Lease(W);P=G.follow_profiles();complete=True
    try:
        O,OL=G.occurrences()
        try:
            full={}
            for x,a in enumerate(G.atom):
                if a>=0:
                    W.charge()
                    if a not in full:L.add(0,1);full[a]=0
                    full[a]+=O[x]
            for r in profile_rows(atoms,full,bits,row_cap,W):
                if r not in R:L.add(len(r.wire()),1);R.add(r)
            L.remove(0,len(full))
        finally:OL.close()
        for x,m,C in P:
            # Profiles overlap; never sum their gains for admission.
            for r in profile_rows(atoms,C,bits,row_cap,W):
                W.charge()
                if r not in R:L.add(len(r.wire()),1);R.add(r)
    except (Refused,MemoryError):complete=False
    finally:P.close();L.close()
    return tuple(sorted(R,key=lambda r:r.wire())),complete

def merge_closure(K,edges,pairs,W):
    """Source-compatible deterministic merge closure. edges are actual
    observed (source,key,destination) demands, NOT arbitrary future labels.
    Any equal projected source+key must have equal projected destination.
    Caller may pass full-domain edges for all-history congruence instead.
    Returns compact projection and observed projected demands.
    """
    p=list(range(K));rows=[{} for _ in range(K)];Q=list(pairs);L=Lease(W)
    L.add(0,2*K+len(Q))
    def root(x):
        if not 0<=x<K:raise ValueError("state ID")
        while x!=p[x]:p[x]=p[p[x]];x=p[x]
        return x
    try:
        for s,k,t in edges:
            W.charge();root(s);root(t)
            if k in rows[s] and rows[s][k]!=t:raise ValueError("not actual deterministic demands")
            if k not in rows[s]:L.add(0,1);rows[s][k]=t
        while Q:
            W.charge();a,b=Q.pop();L.remove(0,1);a=root(a);b=root(b)
            if a==b:continue
            if len(rows[a])<len(rows[b]):a,b=b,a
            p[b]=a
            for k,t in rows[b].items():
                W.charge()
                if k in rows[a]:
                    u=rows[a][k]
                    if root(u)!=root(t):L.add(0,1);Q.append((u,t))
                    L.remove(0,1)
                else:rows[a][k]=t
            rows[b]={}
        R=tuple(root(s) for s in range(K));ids={r:i for i,r in enumerate(sorted(set(R)))}
        # Keep reset class at output 0 even if DSU root ID differs.
        z=ids[R[0]]
        def idx(r):
            j=ids[r];return 0 if j==z else z if j==0 else j
        proj=tuple(idx(r) for r in R)
        out={(idx(r),k):proj[t] for r in ids for k,t in rows[r].items()}
        return proj,out
    finally:L.close()

def lift_allowed(fiber,old_step):
    """Exact neutral refinement of an actual old deterministic transition;
    copy old readouts and initial projection separately to preserve full law.
    """
    fiber=tuple(fiber)
    def allowed(key,s):
        t=old_step(key,fiber[s]);return tuple(j for j,x in enumerate(fiber) if x==t)
    return allowed

def probability_bucket(A,m):
    """Optional exact directed multiplicative p bins, m>=1 mantissa bits.
    Extra log2 width ≤8*2^-m beyond the input interval, regardless of
    specialist rate. Input probability already materialized rational;
    caller accounts for its actual limbs. No float.
    """
    if type(m)is not int or m<1:raise ValueError("positive mantissa budget")
    def edge(p,up):
        e=p.numerator.bit_length()-p.denominator.bit_length()
        v=F(1<<e) if e>=0 else F(1,1<<(-e))
        if v>p:v/=2
        step=v/(1<<m);q=p/step
        k=-(-q.numerator//q.denominator) if up else q.numerator//q.denominator
        return step*k
    return Atom(A.key,A.y,edge(A.lo,False),min(F(1),edge(A.hi,True)))

def required_mantissa(N,extra_bits):
    """Uniform score-width budget from specified total allowed extra bits.
    For a coarser upper-only screening, use actual enclosure instead.
    """
    if N<0 or not isinstance(extra_bits,(int,F)) or extra_bits<=0:raise ValueError("actual score margin")
    m=1
    while F(8*N,1<<m)>extra_bits:m+=1
    return m

class PackedAtoms:
    """Reusable compact source views from caller-bound actual (Atom) docs.
    Binning is only an outward score enclosure; preserve original docs
    separately for independent narrower decoded replay. No raw loading here.
    """
    def __init__(self,docs,W,m=None):
        self.atoms=[];self.D=[];self.L=Lease(W);tmp=Lease(W);ids={}
        try:
            for A in docs():
                self.L.add(0,1);d=array('I')
                if d.itemsize!=4:raise Refused("packed atom ABI")
                self.D.append(d)
                for z in A:
                    W.charge();z=z if m is None else probability_bucket(z,m)
                    if z not in ids:
                        i=len(self.atoms)
                        if i>=2**32:raise Refused("atom width")
                        self.L.add(0,1);tmp.add(0,1);ids[z]=i;self.atoms.append(z)
                    self.L.add(4,0);d.append(ids[z])
        except BaseException:self.close();raise
        finally:tmp.close()
        try:self.atoms=tuple(self.atoms);self.D=tuple(self.D)
        except BaseException:self.close();raise
    def docs(self):
        return iter(self.D)
    def close(self):self.L.close();self.D=();self.atoms=()

def static_control(B,G,W,cap):
    """Same offered row menu, actual memory-disabled (identity maps) CP.
    Evaluate aggregate exact directed source profile, actual serializer;
    independently replay selected candidate. Can be outside lift domains:
    it is a separate comparator, never a branch proof.
    """
    L=Lease(W);O,OL=G.occurrences();C={}
    try:
        for x,a in enumerate(G.atom):
            if a>=0:
                W.charge()
                if a not in C:L.add(0,1);C[a]=0
                C[a]+=O[x]
        best=Receipt(B.oldcp,0,0,());value=upper=0;complete=True
        for j,r in enumerate(B.rows):
            W.charge();assignment=[0]*len(B.domains);assignment[0]=j
            for (y,s),g in B.group.items():assignment[g]=s
            a=tuple(assignment);cp=B.compile(a,W)
            if len(cp)>cap:continue
            l,h=profile_gain(B.atoms,C,r,B.bits,B.ticks,W);fee=(8*(len(cp)-len(B.oldcp)))<<B.bits
            upper=max(upper,h-fee)
            if l-fee>value:best=Receipt(cp,l,h,a);value=l-fee
        if best.assignment:best=B.verify(best.assignment,W)
        return best,upper,complete
    finally:OL.close();L.close()

def r32_atom(y,pair,max_limb):
    """Directed R32 endpoints (m,e) are actual m*2^e. Refuse before huge
    shifts at declared limb budget. No midpoint or unstated wider evidence.
    """
    def value(z):
        m,e=z
        if type(m)is not int or type(e)is not int or m<0:raise ValueError("R32")
        if m==0:return F(0)
        if m.bit_length()+max(e,0)>max_limb or max(1,-e+1)>max_limb:raise Refused("actual R32 limb cap")
        return F(m<<e) if e>=0 else F(m,1<<(-e))
    l,h=map(value,pair);return Atom(y,y,l,h)

def bound_r32_docs(oldcp,raw,offsets,ledger,max_limb):
    """Existing dgr_target_ledger.Ledger actual identity/complete contract.
    For ICP1 use a separate caller-verified corrected target ledger with
    this same bind/pair ABI; an uncorrected DGR ledger is NOT interchangeable.
    """
    O=tuple(offsets)
    ledger.bind(oldcp,raw,O);ledger.require_complete(prefix=True)
    if not O or O[0] or O[-1]!=len(raw) or any(a>b for a,b in zip(O,O[1:])):raise ValueError("actual doc offsets")
    def docs():
        for a,b in zip(O,O[1:]):
            yield (r32_atom(raw[i],ledger.pair(i),max_limb) for i in range(a,b))
    return docs

def acquire_bound_source(oldcp,raw,offsets,ledger,states,*,bits,cp_cap,row_cap,
                         max_limb,mantissa,prep_work,proposal_work,W,route="auto"):
    """Actual root-runnable bounded source job after *one admitted bound old
    target pass*. No new probability query. Work reservations are caller's
    measured/resource-admitted caps, same global deadline. State capacities
    declared by actual resource choice, not handpicked map families.
    Returns verified prior/candidate, finite-offer upper, status; menu birth
    and unoffered state/readout layouts remain explicitly unresolved.
    """
    states=tuple(states)
    if ledger.bits!=bits or cp_cap<len(oldcp) or min(prep_work,proposal_work)<0 or not states or any(type(k)is not int or k<1 for k in states):raise ValueError("bound source contract")
    docs=bound_r32_docs(oldcp,raw,offsets,ledger,max_limb);raw_upper=ledger.raw_upper
    # Actual byte keys; scan only causal raw, no hidden classes.
    W.charge(len(raw));keys=tuple(sorted(set(raw)));P=G=None;menu_complete=False;prep_complete=False
    oldcap=W.workcap
    try:
        W.workcap=min(oldcap,W.work+prep_work)
        try:
            P=PackedAtoms(docs,W,mantissa);G=Grammar.build(P.docs(),W);prep_complete=True
        except (Refused,MemoryError):
            if G is not None:G.close();G=None
            if P is not None:P.close();P=None
    finally:W.workcap=oldcap
    from predictive_state_operations import Row
    menu=(Row(),)
    try:
        if G is not None:
            try:
                W.workcap=min(oldcap,W.work+proposal_work)
                menu,menu_complete=seed_rows(G,P.atoms,bits,row_cap,W)
            finally:W.workcap=oldcap
        else:
            # Direct low-memory proposal fallback from actual document
            # profiles (no document ID reaches runtime). Coarse per-byte
            # target bounds preserve safe score intervals, proposals only.
            R={Row()};L=Lease(W)
            try:
                W.workcap=min(oldcap,W.work+proposal_work)
                for A in docs():
                    C={}
                    for z in A:
                        W.charge()
                        if z.y not in C:C[z.y]=[z.lo,z.hi,1]
                        else:
                            v=C[z.y];v[0]=min(v[0],z.lo);v[1]=max(v[1],z.hi);v[2]+=1
                    z=tuple(Atom(y,y,v[0],v[1]) for y,v in sorted(C.items()))
                    h={i:C[a.y][2] for i,a in enumerate(z)}
                    for r in profile_rows(z,h,bits,row_cap,W):
                        if r not in R:L.add(len(r.wire()),1);R.add(r)
            except (Refused,MemoryError):pass
            finally:W.workcap=oldcap;L.close()
            menu=tuple(sorted(R,key=lambda r:r.wire()))
        winner=Receipt(bytes(oldcp),0,0,());receipts=[];upper=0;complete=True
        if len(menu)>1:
            for K in states:
                try:
                    W.check()
                    B=ByteModel(oldcp,K,P.atoms if P is not None else (),docs,menu,bits,keys=keys,cap=cp_cap)
                    S=Search(docs,G,K,B.local,B.domains,B.verify,B.fee_lower,oldcp,bits,cp_cap,W,raw_upper,route=route)
                    S.best=winner;z=S.run();winner=z["winner"];upper=max(upper,z["paid_upper"])
                    complete=complete and z["status"]=="complete"
                    receipts.append({k:v for k,v in z.items() if k!="winner"}|{"K":K})
                except (Refused,MemoryError):
                    complete=False;upper=max(upper,raw_upper);break
        else:
            complete=False;upper=raw_upper # unoffered nonneutral rows/states
        return dict(winner=winner,paid_lower=winner.lo-((8*(winner.size-len(oldcp)))<<bits),
                    finite_offered_upper=upper if complete else max(upper,0),
                    global_unoffered_upper=raw_upper,complete_offered=complete,
                    proposal_profiles_complete=menu_complete,grammar_complete=prep_complete,
                    grammar_nodes=0 if G is None else len(G.atom),atom_types=0 if P is None else len(P.atoms),
                    proposed_rows=len(menu),shapes=receipts,work=W.work,named_peak_payload=W.peak,
                    named_peak_records=W.peak_records)
    finally:
        if G is not None:G.close()
        if P is not None:P.close()
