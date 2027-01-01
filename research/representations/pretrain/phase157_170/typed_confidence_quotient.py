"""Joint source type/operation quotient search on an actual causal
call/effect partial algebra. No source data. Many-sorted, variable
arity, no hidden target labels. Exact raw odds upper from complete
actual directed source moment groups; provider/topology fixed.
Source witness effects optional deterministic congruence only.
"""
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations
from fractions import Fraction as F
from predictive_state_operations import Refused
from broad_public_odds import OddsMoments

def evidence_ok(x):
    return isinstance(x,OddsMoments)or getattr(x,'certified_raw_evidence',False)is True and type(x.N)is int and x.N>=0 and type(x.scale)is int and x.scale>=1 and callable(getattr(x,'upper',None))
def evidence_records(x):return 6 if isinstance(x,OddsMoments)else int(x.records)

@dataclass(frozen=True)
class Atom:
    sort:object
    observable:object # actual deterministic causal feature OR internal search token
    anonymous:bool=False # not a public classifier input, produced by actual effect
@dataclass(frozen=True)
class Call:
    signature:object # actual typed interface/readout channel
    op:int           # actual causal operation-context atom
    args:tuple
    moments:OddsMoments
    @property
    def key(self):return self.signature,(self.op,*self.args)
@dataclass(frozen=True)
class Effect:
    signature:object # include actual observed postbyte inputs if used
    op:int
    args:tuple
    outputs:tuple    # actual deterministic witness, not latent labels
    @property
    def key(self):return self.signature,(self.op,*self.args)

class Trace:
    def __init__(self,atoms,calls,effects=(),events=None):
        A=tuple(atoms);R=tuple(calls);E=tuple(effects);N=len(A)
        if any(not isinstance(x,Atom)or type(x.anonymous)is not bool for x in A)or len(set(A))!=N:
            raise ValueError('actual unique causal atoms; identical feature atoms must share identity')
        def ids(x):return all(type(v)is int and 0<=v<N for v in x)
        if any(not isinstance(x,Call)or not ids((x.op,*x.args))or not evidence_ok(x.moments)for x in R)or any(not isinstance(x,Effect)or not ids((x.op,*x.args,*x.outputs))for x in E):
            raise ValueError('actual typed source invocation extent')
        if len({(type(x.moments),x.moments.scale)for x in R})>1:raise ValueError('actual common source evidence/grid')
        # Signature must distinguish actual argument sorts and output
        # interface; operation atoms are separate sorts if required.
        def shape(x):return tuple(A[i].sort for i in (x.op,*x.args))
        H={}
        for x in R+E:
            k=(type(x),x.signature);v=shape(x)+(()if isinstance(x,Call)else(tuple(A[i].sort for i in x.outputs),))
            if k in H and H[k]!=v:raise ValueError('actual consistent typed operation signature')
            H[k]=v
        # Anonymous internal result atoms are search variables only:
        # never supply their occurrence ID to the public classifier.
        # Actual fixed causal invocation order must produce them
        # before any use; repeated existing output atom is an alias.
        O=None if events is None else tuple(events)
        anon={i for i,a in enumerate(A)if a.anonymous}
        if anon and O is None:raise ValueError('actual anonymous result causality order required')
        if O is not None:
            seen=set();done=set()
            for kind,i in O:
                if kind not in(0,1)or type(i)is not int or not 0<=i<len(R if kind==0 else E)or (kind,i)in done:raise ValueError('actual unique causal invocation order')
                done.add((kind,i));x=(R if kind==0 else E)[i]
                if any(v in anon and v not in seen for v in (x.op,*x.args)):raise ValueError('actual anonymous argument before production')
                if kind:seen.update(v for v in x.outputs if v in anon)
            if len(done)!=len(R)+len(E)or seen!=anon:raise ValueError('actual complete produced-role trace')
        self.atoms=A;self.calls=R;self.effects=E;self.N=N;self.events=O
        self.rs={s:i for i,s in enumerate(dict.fromkeys(x.signature for x in R))}
        self.es={s:i for i,s in enumerate(dict.fromkeys(x.signature for x in E))}
        self.records=3*N+sum(2+evidence_records(x.moments)+len(x.args)for x in R)+sum(3+len(x.args)+len(x.outputs)for x in E)+(0 if O is None else 2*len(O))

_MISSING=object()
def _size(k,x):
    if x is _MISSING:return 0
    # Named logical fields/references, not Python allocator bytes.
    q=1+len(k[1])if isinstance(k,tuple)and len(k)==2 and isinstance(k[1],tuple)else 1
    n=1+len(x)if isinstance(x,(tuple,frozenset))else evidence_records(x)if evidence_ok(x)else 1
    return q+n

class Quotient:
    """Rollback current aggregate quotient tables, not replay of all
    original call occurrences per merge. Only actual keys incident
    on losing root are moved. Congruence closure over deterministic
    effects; no equality assumption for stochastic marginals."""
    def __init__(self,T,W,bits,rate_cap,records):
        if not isinstance(T,Trace)or bits<2 or type(rate_cap)is not int or rate_cap<1 or records<0:raise ValueError('actual type search resource/rate contract')
        self.T=T;self.W=W;self.bits=bits;self.rate_cap=rate_cap;self.cap=records
        self.P={i:i for i in range(T.N)};self.S={i:1 for i in range(T.N)}
        self.R={};self.E={};self.RI={};self.EI={};self.Neq={}
        self.U={0:0};self.cache={};self.cache_records=0;self.journal=[];self.jrecords=0;self.rollback_steps=0;self.recording=False
        self.live=4*T.N+2;self._check()
        Q=[]
        for x in T.calls:
            if x.moments.N:
                k=x.key;self._rset(k,x.moments if k not in self.R else self.R[k]+x.moments)
        for x in T.effects:self._einsert(x.key,tuple(x.outputs),Q)
        self.recording=True
        if not self.merge_many(Q):raise ValueError('no deterministic many-sorted source quotient')
        self.journal.clear();self.jrecords=0
    def _check(self,extra=0,work=0,kind='actual quotient named extent'):
        n=self.T.records+self.live+self.jrecords+self.cache_records+extra
        if n>self.cap:raise Refused('actual joint type quotient records')
        self.W.charge(work,n,kind)
    def _put(self,D,k,v=_MISSING):
        old=D.get(k,_MISSING)
        if old==v:return
        a,b=_size(k,old),_size(k,v);j=a+3 if self.recording else 0
        self._check(max(0,b-a)+j,1,'actual rollback quotient cell')
        if self.recording:self.journal.append((D,k,old,j));self.jrecords+=j
        self.live+=b-a
        if v is _MISSING:D.pop(k,None)
        else:D[k]=v
    def mark(self):return len(self.journal)
    def rollback(self,m):
        if not 0<=m<=len(self.journal):raise ValueError('actual quotient checkpoint')
        while len(self.journal)>m:
            D,k,old,j=self.journal.pop();cur=D.get(k,_MISSING)
            self.live+=_size(k,old)-_size(k,cur);self.jrecords-=j
            if old is _MISSING:D.pop(k,None)
            else:D[k]=old
            self.rollback_steps+=1
    def find(self,i):
        while self.P[i]!=i:i=self.P[i]
        return i
    def same(self,a,b):return self.find(a)==self.find(b)
    def distinct(self,a,b):
        a,b=self.find(a),self.find(b)
        return self.T.atoms[a].sort!=self.T.atoms[b].sort or b in self.Neq.get(a,())
    def separate(self,a,b):
        a,b=self.find(a),self.find(b)
        if a==b:return False
        if self.distinct(a,b):return True
        self._put(self.Neq,a,self.Neq.get(a,frozenset())|{b})
        self._put(self.Neq,b,self.Neq.get(b,frozenset())|{a})
        return True
    def upper(self,M):
        q=self.cache.get(M)
        if q is not None:return q
        self._check(work=max(1,evidence_records(M)),kind='actual directed independent source row upper')
        q=M.upper(self.rate_cap,self.bits)
        r=evidence_records(M)+1
        if self.T.records+self.live+self.jrecords+self.cache_records+r<=self.cap:
            self.cache[M]=q;self.cache_records+=r
        return q
    def _inc(self,D,k,v,add):
        A=D.get(v,frozenset())
        if add:
            if k in A:raise ArithmeticError('actual unique incident key')
            self._put(D,v,A|{k})
        else:
            if k not in A:raise ArithmeticError('actual existing incident key')
            B=A-{k};self._put(D,v,B if B else _MISSING)
    def _rset(self,k,v=_MISSING):
        old=self.R.get(k,_MISSING);a=0 if old is _MISSING else self.upper(old);b=0 if v is _MISSING else self.upper(v)
        if (old is _MISSING)!=(v is _MISSING):
            for x in set(k[1]):self._inc(self.RI,k,x,v is not _MISSING)
        self._put(self.R,k,v);self._put(self.U,0,self.U[0]+b-a)
    def _eset(self,k,v=_MISSING):
        old=self.E.get(k,_MISSING)
        if old is not _MISSING:
            for x in set(k[1]+old):self._inc(self.EI,k,x,False)
        self._put(self.E,k,v)
        if v is not _MISSING:
            for x in set(k[1]+v):self._inc(self.EI,k,x,True)
    def _einsert(self,k,v,Q):
        old=self.E.get(k)
        if old is None:self._eset(k,v);return
        if len(old)!=len(v):raise ArithmeticError('actual deterministic output interface')
        Q.extend(zip(old,v))
    def merge_many(self,pairs):
        """On failure/refusal state is partially edited; caller MUST
        rollback to its mark. Constructor closes mandatory quotient."""
        Q=list(pairs)
        while Q:
            a,b=map(self.find,Q.pop())
            if a==b:continue
            if self.distinct(a,b):return False
            if (self.S[a],len(self.RI.get(a,()))+len(self.EI.get(a,())),a)<(self.S[b],len(self.RI.get(b,()))+len(self.EI.get(b,())),b):a,b=b,a
            # Remove every affected aggregate before changing roots.
            RR=tuple((k,self.R[k])for k in self.RI.get(b,()))
            EE=tuple((k,self.E[k])for k in self.EI.get(b,()))
            self._check(sum(1+evidence_records(v)+len(k[1])for k,v in RR)+sum(3+len(k[1])+len(v)for k,v in EE)+2*len(Q),work=1,kind='actual losing-root sparse remap')
            for k,v in RR:self._rset(k)
            for k,v in EE:self._eset(k)
            self._put(self.P,b,a);self._put(self.S,a,self.S[a]+self.S[b]);self._put(self.S,b)
            X=self.Neq.get(a,frozenset());Y=self.Neq.get(b,frozenset())
            for x in Y:self._put(self.Neq,x,(self.Neq[x]-{b})|{a})
            Z=X|Y;self._put(self.Neq,a,Z if Z else _MISSING);self._put(self.Neq,b)
            def rep(z):return a if z==b else z
            def key(k):return k[0],tuple(map(rep,k[1]))
            for k,v in RR:
                t=key(k);self._rset(t,v if t not in self.R else self.R[t]+v)
            for k,v in EE:self._einsert(key(k),tuple(map(rep,v)),Q)
            self._check(2*len(Q),work=1,kind='actual deterministic congruence closure')
        return True
    def merge(self,a,b):return self.merge_many(((a,b),))
    def roots(self):
        D=defaultdict(list)
        for a in self.S:D[self.T.atoms[a].sort].append(a)
        return {k:tuple(sorted(v))for k,v in D.items()}
    def canonical(self):
        p=tuple(self.find(i)for i in range(self.T.N));D={}
        for i,x in enumerate(p):
            if x not in D:D[x]=i
        return tuple(D[x]for x in p),D
    def view(self):
        p,D=self.canonical()
        def key(k):return k[0],tuple(D[x]for x in k[1])
        R=tuple(sorted(((key(k),v)for k,v in self.R.items()),key=lambda x:(self.T.rs[x[0][0]],x[0][1])))
        E=tuple(sorted(((key(k),tuple(D[x]for x in v))for k,v in self.E.items()),key=lambda x:(self.T.es[x[0][0]],x[0][1])))
        self._check(len(p)+sum(len(k[1])+1+evidence_records(v)for k,v in R)+sum(len(k[1])+len(v)+2 for k,v in E),work=1,kind='actual canonical materializer view')
        return View(p,R,E)
    def propagate(self,clauses):
        """A clause forbids ALL listed equalities simultaneously.
        Unit unresolved pair gives actual cannot-link."""
        for C in clauses:
            if any(self.distinct(a,b)for a,b in C):continue
            A={tuple(sorted((self.find(a),self.find(b))))for a,b in C if not self.same(a,b)}
            if not A:return False
            if len(A)==1 and not self.separate(*next(iter(A))):return False
            self._check(work=1+len(C),kind='actual source conflict propagation')
        return True

@dataclass(frozen=True)
class View:
    partition:tuple # canonical minimum source atom per class
    readouts:tuple # actual quotient row key and summed moments
    effects:tuple  # deterministic quotient input/output witness

def equality_set(S,k,h):
    """Unique canonical star basis of required simultaneous
    equivalence classes for two observed row keys to collide."""
    A={}
    def f(x):
        y=A.setdefault(x,x)
        while A[y]!=y:y=A[y]
        return y
    for a,b in zip(k[1],h[1]):
        if a==b:continue
        if S.distinct(a,b):return None
        x,y=f(a),f(b)
        if x!=y:A[max(x,y)]=min(x,y)
    D=defaultdict(list)
    for x in A:D[f(x)].append(x)
    Q=[]
    for v in D.values():
        v=sorted(v)
        if any(S.distinct(a,b)for a,b in combinations(v,2)):return None
        Q.extend((v[0],z)for z in v[1:])
    return tuple(sorted(Q))

def conflict_probe(S,fee,incumbent):
    """Aggregate actual row collision pairs having the SAME required
    type/operation equalities. Pool connected row components ONCE
    (overlap-safe). If relaxed full source upper minus mandatory fee
    cannot win, every winning descendant must violate some equality.
    Probe can defer by actual named work/record forecast; exact branch
    search remains. No narrower statistical threshold."""
    D=defaultdict(list)
    for k,v in S.R.items():D[k[0]].append(k)
    work=sum(len(A)*(len(A)-1)//2*(1+len(A[0][1]))**2 for A in D.values()if A)
    left=max(0,S.W.cap-S.W.n)
    room=S.cap-S.T.records-S.live-S.jrecords-S.cache_records
    if work>left or work>room:return (),dict(status='deferred',forecast=work)
    G=defaultdict(list);used=0
    for A in D.values():
        for k,h in combinations(A,2):
            C=equality_set(S,k,h)
            S._check(used,work=(1+len(k[1]))**2,kind='actual source co-use equality requirements')
            if C:
                G[C].append((k,h));used+=len(C)*2+2;S._check(used)
    out=[]
    for C,A in G.items():
        P={}
        def f(k):
            x=P.setdefault(k,k)
            while P[x]!=x:x=P[x]
            return x
        for k,h in A:
            a,b=f(k),f(h)
            if a!=b:P[b]=a
        Z={};old=0
        for k in P:
            r=f(k);v=S.R[k];old+=S.upper(v);Z[r]=v if r not in Z else Z[r]+v
        q=S.U[0]-old+sum(S.upper(v)for v in Z.values())
        if q-fee<=incumbent:out.append(C)
        S._check(used+sum(map(len,out))+len(P)+len(Z),work=1+len(P),kind='actual all-use simultaneous row collision upper')
    return tuple(out),dict(status='complete',requirements=len(G),clauses=len(out),forecast=work)

@dataclass(frozen=True)
class Fit:
    """Actual decoded candidate on SAME source provider/trace.
    raw=(lower,upper) complete raw log gain ticks, full physical wire.
    upper is optional sound paid upper for ALL candidates at this
    exact partition (not descendants). None leaves unresolved.
    infeasible only when proved no portable completion in declared
    actual grammar, not a failed heuristic compiler."""
    wire:object=None
    raw:object=None
    upper:object=None
    infeasible:bool=False

class Search:
    def __init__(self,T,W,bits,rate_cap,records,old_bytes,*,retained_old=True,mandatory_pairs=()):
        if type(old_bytes)is not int or old_bytes<0:raise ValueError('actual old physical checkpoint length')
        self.S=Quotient(T,W,bits,rate_cap,records);self.W=W;self.bits=bits;self.old=old_bytes;self.scale=1<<bits;self.retained=retained_old
        self.cap=records
        if mandatory_pairs:
            if not self.S.merge_many(mandatory_pairs):raise ValueError('actual mandatory public type quotient infeasible')
            self.S.journal.clear();self.S.jrecords=0
    def greedy(self,max_classes,materialize,incumbent=0):
        """Anytime constructive quotient before exhaustive search.
        Coarsest exact proper candidate first, then actual upper-guided
        congruent merges until declared type capacity. Pair menu uses
        full current roots if resource forecast fits, otherwise actual
        K+1 pigeonhole subset; not an optimality/exclusion claim."""
        S=self.S;best=incumbent;winner=None;reason=None;visited=0;base=S.mark()
        def fit():
            nonlocal best,winner
            V=S.view();x=materialize(V)
            if not isinstance(x,Fit):raise ValueError('actual materializer')
            if x.wire is not None:
                if not isinstance(x.raw,tuple)or len(x.raw)!=2 or x.raw[0]>x.raw[1]:raise ValueError('actual raw score')
                f=8*(len(x.wire)-self.old)*self.scale;y=x.raw[0]-f
                if y>S.U[0]-f:raise ArithmeticError('actual quotient source upper')
                if y>best:best=y;winner=(x.wire,x.raw,f,V.partition)
        try:
            # Always offer source-equivalent constant typed algebra
            # if mandatory equality geometry permits.
            t=S.mark()
            try:
                Q=[(A[0],a)for A in S.roots().values()for a in A[1:]]
                if S.merge_many(Q):fit()
            finally:S.rollback(t)
            while True:
                D=S.roots();over=next(((s,A,max_classes[s])for s,A in D.items()if s in max_classes and len(A)>max_classes[s]),None)
                if over is None:fit();break
                s,A,k=over
                if k<1:raise ValueError('actual positive class cap')
                def inc(a):return len(S.RI.get(a,()))+len(S.EI.get(a,()))
                A=tuple(sorted(A,key=lambda x:(inc(x),x)))
                work=len(A)*(len(A)-1)//2*max(1,sum(inc(a)for a in A)//len(A))
                if work>max(0,self.W.cap-self.W.n):A=A[:k+1]
                choice=None
                for a,b in combinations(A,2):
                    if S.distinct(a,b):continue
                    t=S.mark();visited+=1
                    try:
                        if S.merge(a,b):
                            z=(S.U[0],-len(S.S),-inc(S.find(a)),a,b)
                            if choice is None or z>choice:choice=z
                    finally:S.rollback(t)
                if choice is None:raise Refused('actual greedy merge menu infeasible')
                if not S.merge(choice[-2],choice[-1]):raise ArithmeticError('actual greedy merge unchanged')
        except (Refused,MemoryError,RecursionError)as e:reason=type(e).__name__+': '+str(e)
        finally:S.rollback(base)
        return dict(best=best,winner=winner,visited=visited,reason=reason,
                    scope='actual feasible greedy witness only; exact quotient search separate')
    def solve(self,max_classes,materialize,*,incumbent=0,fee_floor=None,probe=True):
        """Complete finite quotient/caps branch search or explicit
        partial. Fee lower must hold for ALL coarser descendants of
        supplied View. Actual materializer code/score only. Exact
        closure covers arbitrary declared arity/result tuples; hidden
        support or provider topology edits need outer replay."""
        S=self.S
        if any(type(k)is not int or k<1 for k in max_classes.values())or type(incumbent)is not int:
            raise ValueError('actual finite type cap/paid incumbent')
        if fee_floor is None:fee_floor=lambda view:0 if self.retained else -8*self.old*self.scale
        best=incumbent;winner=None;visited=0;pruned=0;materialized=0;unresolved=None;pending=[];seen={};probes=[]
        base=S.mark();reason=None;root_upper=None
        def add_unresolved(q):
            nonlocal unresolved
            unresolved=q if unresolved is None else max(unresolved,q)
        def bound(parent):
            V=S.view();f=fee_floor(V)
            if type(f)is not int:raise ValueError('actual all-descendant fee lower ticks')
            if self.retained and f<0:raise ValueError('actual retained-old CP fee lower')
            q=S.U[0]-f
            return V,f,q if parent is None else min(q,parent)
        def rec(parent,clauses,isroot=False):
            nonlocal best,winner,visited,pruned,materialized
            m=S.mark()
            try:
                if not S.propagate(clauses):pruned+=1;return
                V,f,u=bound(parent);visited+=1
                if u<=best:pruned+=1;return
                pending.append(u)
                try:
                    R=S.roots();over=next(((s,A,max_classes[s])for s,A in R.items()if s in max_classes and len(A)>max_classes[s]),None)
                    if over is None:
                        p=V.partition
                        if p not in seen:
                            x=materialize(V);materialized+=1
                            if not isinstance(x,Fit):raise ValueError('actual materializer receipt')
                            if x.infeasible:
                                if x.wire is not None:raise ValueError('actual infeasible partition')
                                seen[p]=None
                            else:
                                if x.upper is not None and type(x.upper)is not int:raise ValueError('actual safe partition upper')
                                v=u if x.upper is None else min(u,x.upper);seen[p]=v;add_unresolved(v)
                                if x.wire is not None:
                                    if type(x.wire)is not bytes or not isinstance(x.raw,tuple)or len(x.raw)!=2 or any(type(t)is not int for t in x.raw)or x.raw[0]>x.raw[1]:raise ValueError('actual verified complete source candidate')
                                    k=8*(len(x.wire)-self.old)*self.scale;y=x.raw[0]-k
                                    if y>v:raise ArithmeticError('actual candidate exceeds quotient/price bound')
                                    if y>best:best=y;winner=(x.wire,x.raw,k,p)
                        S._check(sum(len(p)+1 for p in seen),work=1,kind='actual source partition receipts')
                    if u<=best:return
                    if probe and isroot:
                        try:C,a=conflict_probe(S,f,best)
                        except Refused as ex:
                            if str(ex)!='actual joint type quotient records':raise
                            C=();a=dict(status='deferred',reason=str(ex))
                        probes.append(a);clauses=clauses+C
                        if not S.propagate(clauses):pruned+=1;return
                    if over is not None:
                        s,A,k=over
                        # Any K-class completion merges some pair
                        # among ANY K+1 current classes. Choose by
                        # actual incident key count (search order only).
                        A=tuple(sorted(A,key=lambda i:(-len(S.RI.get(i,()))-len(S.EI.get(i,())),i))[:k+1])
                        for a,b in combinations(A,2):
                            if S.same(a,b):raise ArithmeticError('actual sibling partition restored')
                            if S.distinct(a,b):continue
                            t=S.mark()
                            try:
                                if S.merge(a,b):rec(u,clauses)
                                else:pruned+=1
                            finally:S.rollback(t)
                            if not S.separate(a,b)or not S.propagate(clauses):break
                        return
                    pair=None
                    for A in R.values():
                        pair=next(((a,b)for a,b in combinations(A,2)if not S.distinct(a,b)),None)
                        if pair is not None:break
                    if pair is None:return
                    a,b=pair;t=S.mark()
                    try:
                        if S.merge(a,b):rec(u,clauses)
                        else:pruned+=1
                    finally:S.rollback(t)
                    if S.separate(a,b):rec(u,clauses)
                except (Refused,MemoryError,RecursionError):
                    # Active parent upper covers all unfinished siblings.
                    add_unresolved(u);raise
                finally:pending.pop()
            finally:S.rollback(m)
        try:
            _,_,root_upper=bound(None)
            rec(root_upper,(),True);complete=True
        except (Refused,MemoryError,RecursionError)as e:
            complete=False;reason=type(e).__name__+': '+str(e)
            if root_upper is not None:add_unresolved(root_upper)
        finally:S.rollback(base)
        residual=None if root_upper is None else max(best,best if unresolved is None else unresolved)
        return dict(best=best,winner=winner,upper=residual,search_complete=complete,proved_optimal=complete and residual is not None and residual<=best,
                    visited=visited,pruned=pruned,materialized=materialized,reason=reason,probe=tuple(probes),rollback_steps=S.rollback_steps,
                    scope='actual fixed source trace, typed quotient + declared deterministic effects and finite portable completion/caps')

