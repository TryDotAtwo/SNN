"""Exact streaming residual state for the actual STM finite span law.

Borrow the SAME immutable role_capture_online.Frontier snapshot,
MassIndex and atom/copy tries as the already running old RSG/JML
observer. Do not build another donor map, role law, or byte model.

A ready atom cursor is coefficient * positive strict valid continuation
mass, terminal branch already advanced via acyclic epsilon closure.
Arbitrary arity/ambiguous placements: equal physical (offer,component,
tree,node) residuals merge because STM exposes only rendered bytes.
Strict first-cut validity uses actual raw delimiter DFA and shared
positive tail potentials. No Cartesian raw word product or repeated
full-prefix DP. Exact direct owner fallback is in Reader adapter.
No source IO or runtime claim.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from heapq import heappush,heappop
from jmr_online import Refused,qbytes,nbytes,sym
from delimiter_template_transfer import Budget,DFA,_bind_phase

STOP=256;LIT=0;ATOM=1

class LeaseBudget(Budget):
    def __init__(self,L):
        self.L=L;self.base=0
        super().__init__(lambda n:L.check(n,max(0,self.named-self.base),"actual streaming STM work"),
                         check=lambda z:L.check(0,max(0,z-self.base),"actual streaming STM payload"),
                         guard=L.q)
    def bind(self):
        # Caller has just charged EXACT current named payload into
        # existing old reader resident. Future growth only additional.
        self.base=self.named
    def extra(self):return max(0,self.named-self.base)

class Hold:
    def __init__(self,B):self.B=B;self.named=0;self.closed=False
    def take(self,n):self.B.take(n);self.named+=n
    def drop(self,n):
        if not 0<=n<=self.named:raise AssertionError("actual streaming ownership")
        self.B.drop(n);self.named-=n
    def close(self):
        if not self.closed:self.closed=True;self.B.drop(self.named);self.named=0

def keybytes(k):return 24+sum(8+nbytes(v)for v in k)

class Values(Hold):
    """Exact positive retained value map; immutable potential attached
    to each ready state. One merged record per actual residual identity."""
    def __init__(self,B):super().__init__(B);self.D={}
    def put(self,k,a,p=F(1)):
        if not a or not p:return False
        B=self.B;old=self.D.get(k)
        if old is None:self.take(keybytes(k)+qbytes(a)+qbytes(p));self.D[k]=(a,p);return True
        b,q=old
        if q!=p:raise ArithmeticError("same residual must have same continuation mass")
        z=B.add(a,b);d=qbytes(z)-qbytes(b)
        if d>0:self.take(d)
        self.D[k]=(z,p)
        if d<0:self.drop(-d)
        return False
    def pop(self,k):
        a,p=self.D.pop(k);self.drop(keybytes(k)+qbytes(a)+qbytes(p));return a,p
    def close(self):
        if not self.closed:self.D.clear();super().close()

class RowPacket(Hold):
    def __init__(self,B):super().__init__(B);self.D={}
    def add(self,y,q):
        if not q:return
        old=self.D.get(y);z=q if old is None else self.B.add(old,q)
        d=24+qbytes(z)if old is None else qbytes(z)-qbytes(old)
        if d>0:self.take(d)
        self.D[y]=z
        if d<0:self.drop(-d)
    def close(self):
        if not self.closed:self.D.clear();super().close()

@dataclass(frozen=True)
class Offer:
    template:int
    final:int
    body:tuple # (kind LIT, actual bytes) or (kind ATOM, actual role ID)
    end:tuple  # exact delimiter bytes or explicit STOP symbol
    weight:F
    tails:tuple # interned tail vectors indexed by body gate incl final

class Cursor(Hold):
    def __init__(self,E,s,R,done,z):
        super().__init__(E.B);self.E=E;self.s=s;self.R=R;self.done=done;self.mass=z
        self.take(32+qbytes(done)+qbytes(z));E.live+=1
    def close(self):
        if not self.closed:
            self.R.close();self.E.live-=1;super().close()

class Field(Hold):
    def __init__(self,owner,p,D,B):
        super().__init__(B)
        self.owner=owner;self.F=owner.F;self.A=self.F.A;self.M=self.F.M;self.p=p
        self.D=_bind_phase(owner.M,p,D);self.bad=frozenset(w[0]for i,w in D if len(w)==1)
        self.DFA=None;self.live=0;self.offers=[];self.total={};self.totals={};self.roles={r:i for i,r in enumerate(self.F.roles)}
        self.tails=[];self.tids={};self.memo={};self.stats=Counter();self.normal=F(0)
        self.check()
        try:
            t,d=owner.M.rows[p]
            if self.A.T!=tuple(F(v,sum(t))for v in t)or self.A.K!=tuple(F(v,sum(d))for v in d):
                raise ValueError("actual normalized shared old template/delimiter tickets")
            self.take(64+qbytes(self.normal)+sum(32+sum(nbytes(v)for v in r)for r in self.roles))
            for r in self.roles.values():
                a=self._atom(r,0,0,True);b=self._atom(r,1,0,True);z=B.add(a,b)
                self.take(32+qbytes(a)+qbytes(b)+qbytes(z));self.totals[r]=(a,b);self.total[r]=z
            eligible=[]
            for k,T in enumerate(self.A.G.templates):
                R=tuple(self.roles[p,k,j]for j in range(len(T.namespaces)))
                if all(self.total[r]for r in R)and self.A.T[k]:eligible.append((k,T,R))
            self.fast=self._all_valid(eligible)
            if not self.fast:self.DFA=DFA(D,B)
            self.states=(0,)if self.fast else self.DFA.states
            self.extent=1 if self.fast else len(self.DFA.next)
            for k,T,R in eligible:
                C=tuple(v for j,a in enumerate(T.anchors)for v in(((LIT,a),(ATOM,R[j]))if j<len(R)else((LIT,a),)))
                for d,z in enumerate(self.A.K):
                    if not z:continue
                    end=tuple(dict(D)[d])if d else(STOP,);w=B.mul(self.A.T[k],z)
                    Q=self._tail(C,d);a=B.mul(w,self.tails[Q[0]][0])
                    if not a:continue
                    self.take(64+len(end)*2+qbytes(w)+sum(16+(len(v)if t==LIT else nbytes(v))for t,v in C)+8*len(Q))
                    self.offers.append(Offer(k,d,C,end,w,Q));z=B.add(self.normal,a);growth=qbytes(z)-qbytes(self.normal)
                    if growth>0:self.take(growth)
                    self.normal=z
                    if growth<0:self.drop(-growth)
        except BaseException:self.close();raise
    def check(self):
        if (self.closed or self.owner.F is not self.F or self.owner.phase!=self.p or
            self.A.j!=self.p or self.A.G is not self.owner.M.G or self.A.trie is not self.owner.M.trie):
            raise ValueError("actual immutable shared role field lease")
        # A.T and A.K are the exact same owner normalized integer
        # tickets; global span normalization cancels common factors.
    def close(self):
        if self.closed:return
        if self.live:raise ValueError("close actual live prefix cursor first")
        if self.DFA is not None:self.DFA.close();self.DFA=None
        self.memo.clear();self.tails.clear();self.tids.clear();self.total.clear();self.totals.clear();self.offers.clear();self.roles.clear()
        self.owner=self.F=self.A=self.M=None;super().close()
    def _atom(self,r,t,x,total):
        B=self.B;B.work(1);old=self.M.other
        try:
            # Shared MassIndex direct subtree traversal charges its
            # additional scratch against BOTH old and STM live state.
            self.M.other=B.extra
            return self.F.mass(r,t,x,total)
        finally:self.M.other=old
    def _all_valid(self,eligible):
        # A single-byte raw delimiter cannot straddle two components.
        # All actual positive body words/literals avoid all delimiters,
        # and distinct finals are first-hit winners. STOP always valid.
        D=self.D;B=self.B
        if any(len(w)!=1 for _,w in D)or len(self.bad)!=len(D):return False
        if not D:return True
        H=Hold(B);seen=set()
        try:
            for k,T,R in eligible:
                for a in T.anchors:
                    B.work(1+len(a))
                    if any(y in self.bad for y in a):return False
                for r in R:
                    X=self.F.law(r)
                    for coef,C in ((X.gcoef,X.global_atoms),(X.acoef,X.atoms),(X.dcoef,X.donors)):
                        if not coef or id(C)in seen:continue
                        H.take(24);seen.add(id(C))
                        for w,n in C.items():
                            B.work(1+len(w))
                            if n and any(y in self.bad for y in w):return False
            return True
        finally:H.close()
    def _vid(self,V):
        V=tuple(V);j=self.tids.get(V)
        if j is not None:return j
        self.take(32+sum(8+qbytes(q)for q in V));j=len(self.tails);self.tids[V]=j;self.tails.append(V);return j
    def _step(self,s,y):
        if s is None or y==STOP:return None
        if self.fast:return None if y in self.bad else 0
        s,h=self.DFA.step(s,y);return None if h else s
    def _body(self,s,w):
        if s is None:return None
        return 0 if self.fast else self.DFA.body(s,w)
    def _final(self,s,d):
        return s is not None and(self.fast or self.DFA.final(s,d))
    def _vector(self,compute):
        # Actual transient vector and rational limbs coexist with
        # retained interned tail; no unbounded hidden tail scratch.
        H=Hold(self.B)
        try:
            H.take(self.extent*(8+qbytes(F(0))));V=[F(0)]*self.extent
            for s in self.states:
                self.B.work(1);z=compute(s);growth=qbytes(z)-qbytes(V[s])
                if growth>0:H.take(growth)
                V[s]=z
                if growth<0:H.drop(-growth)
            return self._vid(V)
        finally:H.close()
    def _tail(self,C,d):
        B=self.B;out=[self._vector(lambda s:F(int(self._final(s,d))))]
        for t,v in reversed(C):
            j=out[-1];T=self.tails[j]
            def cell(s):
                if t==LIT:
                    z=self._body(s,v);return F(0)if z is None else T[z]
                if self.fast:return T[s]
                n=B.add(self._pot(v,0,0,s,j),self._pot(v,1,0,s,j))
                return B.div(n,self.total[v])
            out.append(self._vector(cell))
        return tuple(reversed(out))
    def _maybe(self,r,t,x):
        # Safe zero pruning only with complete actual old sparse
        # projection. A direct/unprojected nonempty map is UNKNOWN.
        X=self.F.law(r);M=self.M
        maps=((X.gcoef,X.global_atoms),(X.acoef,X.atoms))if t==0 else((X.dcoef,X.donors),)
        for a,C in maps:
            if not a or not C:continue
            P=M.D.get((t,id(C)))
            if P is None or P.get(x,0):return True
        return False
    def _pot(self,r,t,x,s,j):
        """Mass of every valid remaining atom suffix incl exact node
        terminal, followed by actual remaining template tail T[j].
        Raw observed prefix already consumed; only suffix feeds DFA.
        Iterative memoized positive trie×DFA contraction, no recursion
        depth assumption. Optional forward route can be refused purely."""
        if s is None or not self.totals[r][t]or not self._maybe(r,t,x):return F(0)
        if self.fast:return self.B.mul(self._atom(r,t,x,True),self.tails[j][s])
        B=self.B;T=self.tails[j];Tree=self.M.tree(t);root=(r,t,x,s,j)
        q=self.memo.get(root)
        if q is not None:return q
        H=Hold(B);Q=[]
        def push(v,a):
            z=B.mul(self._atom(r,t,v,False),T[a]);H.take(64+qbytes(z))
            Q.append([v,a,iter(Tree.A[v].items()),z])
        def add(z):
            if not Q or not z:return
            u=Q[-1];a=u[3];v=B.add(a,z);d=qbytes(v)-qbytes(a)
            if d>0:H.take(d)
            u[3]=v
            if d<0:H.drop(-d)
        try:
            push(x,s)
            while Q:
                v,a,it,z=Q[-1];B.work(1)
                try:y,u=next(it)
                except StopIteration:
                    k=(r,t,v,a,j);self.take(keybytes(k)+qbytes(z));self.memo[k]=z
                    Q.pop();H.drop(64+qbytes(z));add(z);continue
                h=self._step(a,y)
                if h is None or not self._maybe(r,t,u):continue
                k=(r,t,u,h,j);c=self.memo.get(k)
                if c is None:push(u,h)
                else:add(c)
            return self.memo[root]
        finally:H.close()
    def _atom_seed(self,C,q,j,t,x,a):
        if not a or C.s is None:return
        Q=self.offers[q];r=Q.body[j][1];v=Q.tails[j+1];T=self.tails[v];B=self.B
        p=self._pot(r,t,x,C.s,v)
        if not p:return
        n=self._atom(r,t,x,False);term=B.mul(n,T[C.s])
        if term>p:raise ArithmeticError("actual terminal subset of valid subtree")
        if term:C.gate(q,j+1,B.mul(a,n))
        strict=B.q(p-term)
        if strict:C.R.put((ATOM,q,j,t,x),a,strict)
    def _gate(self,C,q,j,a):
        Q=self.offers[q];s=C.s;B=self.B
        if j>len(Q.body):
            if s is not None:raise ArithmeticError("actual valid final must complete first cut")
            C.complete(a);return
        if s is None:return
        p=self.tails[Q.tails[j]][s]
        if not p:return
        if j==len(Q.body):
            # Exact final string already validated at its entry DFA state.
            C.R.put((LIT,q,j,0),a,F(1));return
        t,x=Q.body[j]
        if t==LIT:
            if not x:C.gate(q,j+1,a)
            else:C.R.put((LIT,q,j,0),a,p)
        else:
            z=B.div(a,self.total[x])
            for t in (0,1):self._atom_seed(C,q,j,t,0,z)
    def literal(self,q,j):
        Q=self.offers[q]
        return Q.end if j==len(Q.body)else Q.body[j][1]
    def start(self):
        self.check();C=Build(self,0)
        try:
            for q,Q in enumerate(self.offers):C.gate(q,0,Q.weight)
            V=C.finish()
            if V.mass!=self.normal:V.close();raise ArithmeticError("actual complete finite span normalizer")
            return V
        finally:C.close()
    def advance(self,V,y):
        self.check();sym(y)
        if V.closed or V.E is not self or V.done:raise ValueError("actual live noncompleted finite prefix")
        s=self._step(V.s,y);C=Build(self,s);B=self.B
        try:
            for k,(a,p)in V.R.D.items():
                B.work(1);t,q,j=k[:3]
                if t==LIT:
                    o=k[3];w=self.literal(q,j)
                    if w[o]!=y:continue
                    if j<len(self.offers[q].body)and s is None:raise ArithmeticError("valid body cannot hit delimiter")
                    if o+1==len(w):C.gate(q,j+1,a)
                    else:C.R.put((LIT,q,j,o+1),a,p)
                elif s is not None:
                    t,x=k[3:];z=self.M.tree(t).A[x].get(y)
                    if z is not None:self._atom_seed(C,q,j,t,z,a)
            U=C.finish()
            try:self.stats["advance"]+=1;self.stats["peak_ready"]=max(self.stats["peak_ready"],len(U.R.D))
            except MemoryError:pass # telemetry is not semantic state
            return U
        finally:C.close()
    def next(self,V,y=None):
        """One target or actual sparse ALL-next unnormalized cylinders.
        Deterministic ready literal contributes its entire continuation;
        atom contributes positive child subtree incl terminal then suffix.
        No epsilon expansion of each hypothetical next-symbol frontier."""
        self.check()
        if y is not None:sym(y)
        if V.closed or V.E is not self or V.done:raise ValueError("actual live noncompleted finite prefix")
        B=self.B;R=RowPacket(B)
        try:
            for k,(a,p)in V.R.D.items():
                B.work(1);t,q,j=k[:3]
                if t==LIT:
                    z=self.literal(q,j)[k[3]]
                    if y is None or z==y:R.add(z,B.mul(a,p))
                else:
                    t,x=k[3:];T=self.M.tree(t).A[x];r=self.offers[q].body[j][1];v=self.offers[q].tails[j+1]
                    C=T.items()if y is None else(()if y not in T else((y,T[y]),))
                    for z,u in C:
                        B.work(1);s=self._step(V.s,z)
                        if s is not None:R.add(z,B.mul(a,self._pot(r,t,u,s,v)))
            if y is None:
                z=F(0)
                for a in R.D.values():z=B.add(z,a)
                if z!=V.mass:raise ArithmeticError("actual complete sparse next cylinders")
            self.stats["full_next"if y is None else"target_next"]+=1;return R
        except BaseException:R.close();raise
    def receipt(self):
        return dict(route="all-valid-shared"if self.fast else"dfa-shared",offers=len(self.offers),roles=len(self.roles),
                    dfa_states=self.extent,potential_rows=len(self.memo),tail_vectors=len(self.tails),
                    named=self.B.named,peak_named=self.B.peak,**dict(self.stats))

class Build(Hold):
    def __init__(self,E,s):
        super().__init__(E.B);self.E=E;self.s=s;self.R=Values(E.B);self.G=Values(E.B);self.heap=[];self.done=F(0);self.take(qbytes(self.done))
    def complete(self,a):
        z=self.B.add(self.done,a);growth=qbytes(z)-qbytes(self.done)
        if growth>0:self.take(growth)
        self.done=z
        if growth<0:self.drop(-growth)
    def gate(self,q,j,a):
        if self.G.put((q,j),a):
            self.take(16+nbytes(q)+nbytes(j));heappush(self.heap,(q,j))
    def finish(self):
        E=self.E;B=self.B
        while self.heap:
            q,j=heappop(self.heap);self.drop(16+nbytes(q)+nbytes(j));B.work(1);a,p=self.G.pop((q,j));E._gate(self,q,j,a)
        if self.done and self.R.D:raise ArithmeticError("actual prefix-free first-cut finite span support")
        z=self.done
        for a,p in self.R.D.values():z=B.add(z,B.mul(a,p))
        U=Cursor(E,self.s,self.R,self.done,z);self.R=None;return U
    def close(self):
        if self.closed:return
        if self.R is not None:self.R.close()
        self.G.close();self.heap.clear();super().close()

