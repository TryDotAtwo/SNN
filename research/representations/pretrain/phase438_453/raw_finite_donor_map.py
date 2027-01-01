"""Exact free MAP raw word decoder for finite donor mixture + proper old.

Q(w)=beta B(w)+alpha D(w), beta=1-alpha>0. D is an actual normalized
finite stopped raw word law (arbitrary learned span start/STOP or
mixture of linked/detached donor branches). No target input.

Donor-first bounds use beta*old_complete_word_envelope(len(prefix))
+alpha*D(prefix); universal envelope 1 needs NO old replay. Exact
old complete word only evaluated when its terminal bound can improve
incumbent, including canonical lex ties. Once incumbent exceeds the
global old-only bound, all outside donor support excluded. Otherwise
generic exact old+donor prefix search or explicit unresolved refusal.
Resource refusals never certify MAP. All arithmetic exact rational,
actual old/shadow provider pure and owner-priced separately.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from heapq import heappush,heappop
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from raw_finite_operations import STOP,nat

def _f(x):
    if type(x)not in(int,F):raise ValueError("actual exact rational probability, not float")
    return F(x)
def _mass(x):
    q=_f(x)
    if not 0<=q<=1:raise ValueError("actual nonnegative probability mass")
    return q
def _cells(q):
    return 0 if q is None else 1+(q.numerator.bit_length()+q.denominator.bit_length()+63)//64

def geometric_envelope(h):
    """Certified complete-word bound if ACTUAL old STOP hazard is
    exactly fixed h at every byte prefix of this stopped field.
    B(w)<=h*(1-h)^len(w); no old target replay. Owner must prove h.
    """
    h=_f(h)
    if not 0<h<1:raise ValueError("actual constant positive old STOP hazard")
    return lambda n:h*(1-h)**n

class Old:
    """Owner certifies fixed actual old law and a word envelope valid
    for EVERY complete word of length at least n, not merely exact
    length n. Pure callbacks never advance the actual live reader."""
    def __init__(self,word=None,row=None,envelope=None,maximum=None,*,owner_certified=False):
        if owner_certified is not True or word is None and row is None and maximum is None or word is not None and not callable(word)or row is not None and not callable(row)or envelope is not None and not callable(envelope):raise ValueError("actual proper immutable old raw owner")
        self.word=word;self.row=row;self.envelope=(lambda n:F(1))if envelope is None else envelope;self.maximum=None
        if maximum is not None:
            if type(maximum)is not tuple or len(maximum)!=2 or type(maximum[0])is not bytes or not 0<_mass(maximum[1])<=_mass(self.envelope(len(maximum[0]))):raise ValueError("actual global lex-smallest old MAP certificate")
            self.maximum=maximum[0],_mass(maximum[1])
    @classmethod
    def geometric(cls,h,word=None,row=None,*,owner_certified=False):
        """ACTUAL fixed STOP h => unique global old MAP empty, mass h.
        No old replay needed for empty. Owner proves this hazard for
        every history in the frozen stopped field."""
        h=_f(h);return cls(word,row,geometric_envelope(h),(b"",h),owner_certified=owner_certified)
    def bound(self,n):
        q=_mass(self.envelope(n))
        if self.maximum is not None:q=min(q,self.maximum[1])
        if not q:raise ValueError("actual strictly positive old complete word envelope")
        return q
    def probabilities(self,p):
        if self.row is None:raise Refused("actual full old prefix fallback unavailable")
        Q=tuple(_mass(q)for q in self.row(p))
        if len(Q)!=STOP+1 or any(not q for q in Q)or sum(Q)!=1:raise ValueError("actual full positive old byte/STOP law")
        return Q

class Donor:
    def __init__(self,expand,max_length,*,owner_certified=False):
        """expand(prior matched prefix bytes, absolute parent mass)
        -> (absolute terminal mass, iterable (byte,absolute child mass)).
        Actual positive children complete, no target-conditioned support.
        max_length actual finite stopped renderer bound.
        """
        if owner_certified is not True or not callable(expand)or not nat(max_length):raise ValueError("actual finite normalized donor law")
        self.expand=expand;self.max_length=max_length
    def children(self,p,d):
        return _partition(len(p),d,*self.expand(p,d),self.max_length)
    @classmethod
    def from_mass(cls,mass,max_length,*,letters=None,owner_certified=False):
        """General exact reference for actual pure D mass on extended
        raw prefix tuple incl optional final STOP. Optional letters(p)
        owner-certified complete potential byte support; default all
        256 raw bytes. No donor word enumeration or target input."""
        if owner_certified is not True or not callable(mass)or letters is not None and not callable(letters)or _mass(mass(()))!=1:raise ValueError("actual proper normalized pure donor component")
        def expand(p,d):
            P=tuple(p)
            # Include no continuation past actual finite donor extent.
            A=()if len(p)==max_length else tuple(range(STOP)if letters is None else letters(p))
            if len(set(A))!=len(A)or any(not nat(y)or y>=STOP for y in A):raise ValueError("actual potential donor byte support")
            return mass((*P,STOP)),tuple((y,mass((*P,y)))for y in A)
        return cls(expand,max_length,owner_certified=True)

def _partition(n,d,t,R,maxlen):
    t=_mass(t);D={};seen=set()
    for y,q in R:
        if not nat(y)or y>=STOP or y in seen:raise ValueError("actual unique donor child symbol")
        seen.add(y);q=_mass(q)
        if q:D[y]=q
    if n>maxlen or n==maxlen and D or t+sum(D.values())!=d:raise ValueError("actual complete finite donor prefix partition")
    return t,tuple(sorted(D.items()))

class StateDonor:
    """Optional immutable prefix-state lease ABI. Actual state has
    exact absolute .mass, pure .row(), .advance(y) returning a NEW
    lease, and .close(). Child state is made only after the MAP bound
    admits its prefix, and released on pop/prune/refusal. Direct
    donor reference remains same-law fallback.
    """
    def __init__(self,root,max_length,*,owner_certified=False):
        if owner_certified is not True or not callable(root)or not nat(max_length):raise ValueError("actual finite immutable donor cursor")
        self.root=root;self.max_length=max_length
    def _bind(self,X,d):
        try:
            if not all(callable(getattr(X,k,None))for k in("row","advance","close"))or _mass(X.mass)!=d:raise ValueError("actual exact donor state mass/lease")
            return X
        except BaseException:
            if callable(getattr(X,"close",None)):X.close()
            raise
    def make_root(self):return self._bind(self.root(),F(1))
    def make_child(self,X,y,d):
        Y=X.advance(y)
        if Y is X:raise ValueError("actual child must be a new immutable donor lease")
        return self._bind(Y,d)
    def children(self,p,d,X):
        if X is None or _mass(X.mass)!=d:raise ValueError("actual frozen donor prefix state")
        return _partition(len(p),d,*X.row(),self.max_length)

class _DirectState:
    """Generic direct donor adapter for mixed stateful union. No
    prefix-state saving is claimed for this fallback."""
    def __init__(self,D,p,d,L):
        self.D=D;self.p=p;self.mass=d;self.L=L;self.H=Arena(L);self.cache=None;self.valid=True;self.H.add(4+len(p)+_cells(d))
    def close(self):self.valid=False;self.cache=None;self.p=b"";self.H.close()
    def row(self):
        if not self.valid:raise ValueError("actual live direct donor state")
        if self.cache is None:
            t,R=self.D.children(self.p,self.mass);self.H.add(2+_cells(t)+sum(2+_cells(q)for y,q in R));self.cache=t,R
        return self.cache
    def advance(self,y):
        t,R=self.row();d=dict(R).get(y,F(0));return _DirectState(self.D,self.p+bytes((y,)),d,self.L)

def stateful(D,L):
    if isinstance(D,StateDonor):return D
    if not isinstance(D,Donor):raise ValueError("actual direct finite donor")
    return StateDonor(lambda:_DirectState(D,b"",F(1),L),D.max_length,owner_certified=True)

class _UnionState:
    def __init__(self,D,W,X,depth,L):
        self.D=D;self.W=W;self.X=X;self.depth=depth;self.L=L;self.H=Arena(L);self.cache=None;self.C=None;self.valid=True;self.mass=sum(w*s.mass for w,s in zip(W,X)if s is not None)
        self.H.add(4+len(X)+_cells(self.mass))
    def close(self):
        if not self.valid:return
        self.valid=False
        for s in self.X:
            if s is not None:s.close()
        self.X=();self.cache=None
        if self.C is not None:self.C.close();self.C=None
        self.H.close()
    def row(self):
        if not self.valid:raise ValueError("actual live union donor state")
        if self.cache is not None:return self.cache[:2]
        A=Arena(self.L);t=F(0);T={};B=[]
        try:
            for d,w,s in zip(self.D,self.W,self.X):
                if s is None:B.append(());continue
                q,R=_partition(self.depth,s.mass,*s.row(),d.max_length);t+=w*q
                A.add(1+sum(2+_cells(v)for y,v in R));B.append(R)
                for y,v in R:T[y]=T.get(y,F(0))+w*v
            R=tuple(sorted((y,v)for y,v in T.items()if v));A.add(3+_cells(t)+sum(2+_cells(v)for y,v in R))
            self.cache=t,R,tuple(B);self.C=A;return t,R
        except BaseException:A.close();raise
    def advance(self,y):
        self.row();B=self.cache[2];Q=[]
        try:
            for d,s,R in zip(self.D,self.X,B):
                m=next((v for c,v in R if c==y),F(0));Q.append(d.make_child(s,y,m)if m else None)
            return _UnionState(self.D,self.W,tuple(Q),self.depth+1,self.L)
        except BaseException:
            for s in Q:
                if s is not None:s.close()
            raise

def state_union(D,weights,L,*,owner_certified=False):
    """Exact pure finite donor union over actual immutable component
    states. Direct components have a complete reference adapter.
    Actual inactive branches must already be resolved by outer law.
    """
    if owner_certified is not True or type(D)is not tuple or not D or type(weights)is not tuple or len(weights)!=len(D)or any(_f(w)<=0 for w in weights):raise ValueError("actual active donor mixture")
    D=tuple(stateful(d,L)for d in D);W=tuple(map(_f,weights));z=sum(W);W=tuple(w/z for w in W)
    def root():
        X=[]
        try:
            for d in D:X.append(d.make_root())
            return _UnionState(D,W,tuple(X),0,L)
        except BaseException:
            for x in X:x.close()
            raise
    return StateDonor(root,max(d.max_length for d in D),owner_certified=True)

@dataclass(frozen=True)
class Result:
    word:object # exact winning bytes when certified; actual best candidate otherwise
    mass:F
    upper:F
    certified:bool
    route:str
    reason:object
    stats:dict

class _Path:
    def __init__(self,parent,y):
        self.parent=parent;self.y=y;self.n=0 if parent is None else parent.n+1;self.refs=1

class Search:
    def __init__(self,D,O,alpha,L,*,fallback="full",owner_certified=False):
        alpha=_f(alpha)
        if owner_certified is not True or not isinstance(O,Old)or not 0<=alpha<1 or alpha and not isinstance(D,(Donor,StateDonor))or fallback not in("full","refuse"):raise ValueError("actual pretarget proper stopped mixture")
        self.D=D;self.O=O;self.a=alpha;self.b=1-alpha;self.L=L;self.fallback=fallback;self.H=Arena(L);self.I=Arena(L);self.heap=[];self.serial=0;self.best=F(0);self.word=None;self.word_cells=0;self.stats=Counter();self.unfinished=F(1);self.route="donor"if alpha else"full";self.valid=True
    def _check(self,q):
        if self.L.bits is not None and(q.numerator.bit_length()>self.L.bits or q.denominator.bit_length()>self.L.bits):raise Refused("actual exact MAP rational limb cap")
        return q
    def _path(self,parent,y=None):
        self.H.add(4)
        if parent is not None:parent.refs+=1
        return _Path(parent,y)
    def _drop(self,p):
        while p is not None:
            p.refs-=1
            if p.refs:return
            z=p.parent;p.parent=None;self.H.drop(4);p=z
    def _raw(self,p):
        w=bytearray(p.n);q=p;i=p.n
        while i:
            self.L.charge();i-=1;w[i]=q.y;q=q.parent
        return bytes(w)
    def _bound(self,n,b,d):
        q=self.O.bound(n);q=min(q,b)if b is not None else q
        return self._check(self.b*q+self.a*d)
    def _possible(self,U,p=None):
        return U>self.best or U==self.best and(self.word is None or p is None or p<self.word)
    def _better(self,p,q):
        q=self._check(q)
        if not 0<q<=1:raise ValueError("actual positive complete mixed raw word")
        if q>self.best or q==self.best and(self.word is None or p<self.word):
            n=2+len(p)+_cells(q);self.I.add(n)
            if self.word_cells:self.I.drop(self.word_cells)
            self.word_cells=n;self.word=p;self.best=q;self.stats["incumbent_updates"]+=1
    def _push(self,parent,y,b,d,prefix=None,source=None):
        n=0 if parent is None else parent.n+1;U=self._bound(n,b,d)
        if not self._possible(U,prefix):
            self.stats["pruned_prefix"]+=1;return
        p=None;state=None;c=6+_cells(U)+_cells(b)+_cells(d);charged=False
        try:
            if d and isinstance(self.D,StateDonor):
                state=self.D.make_root()if parent is None else self.D.make_child(source,y,d)
                self.stats["donor_state_leases"]+=1
            p=self._path(parent,y);self.H.add(c);charged=True;heappush(self.heap,(-U,self.serial,p,b,d,state,c));self.serial+=1
        except BaseException:
            if charged:self.H.drop(c)
            if p is not None:self._drop(p)
            if state is not None:state.close()
            raise
        self.stats["queued"]+=1;self.stats["peak_queue"]=max(self.stats["peak_queue"],len(self.heap))
    def _pop(self):
        U,j,p,b,d,state,c=heappop(self.heap);self.H.drop(c);return -U,p,b,d,state
    def _clear(self):
        for U,j,p,b,d,state,c in self.heap:
            self.H.drop(c);self._drop(p)
            if state is not None:state.close()
        self.heap.clear()
    def _old_word(self,w):
        if self.O.maximum is not None and w==self.O.maximum[0]:
            self.stats["old_certified_word"]+=1;return self.O.maximum[1]
        self.stats["old_word_calls"]+=1;self.stats["old_word_bytes"]+=len(w)
        if self.O.word is not None:q=_mass(self.O.word(w))
        else:
            q=F(1);p=b""
            for y in w:
                r=self._old_row(p);q=self._check(q*r[y]);p+=bytes((y,))
            q=self._check(q*self._old_row(p)[STOP])
        if not 0<q<=self.O.bound(len(w)):raise ValueError("actual old complete word/envelope parity")
        return q
    def _old_row(self,p):
        self.stats["old_prefix_calls"]+=1;self.stats["old_prefix_bytes"]+=len(p);return self.O.probabilities(p)
    def _donor_row(self,p,d,A,state):
        if not d:return F(0),()
        self.stats["donor_prefix_calls"]+=1;self.stats["donor_prefix_bytes"]+=len(p);t,R=self.D.children(p,d,state)if isinstance(self.D,StateDonor)else self.D.children(p,d)
        A.add(2+_cells(t)+sum(2+_cells(q)for y,q in R));return t,R
    def _search(self,full):
        self.unfinished=F(1);self._push(None,None,F(1)if full else None,F(1)if self.a else F(0),b"");self.unfinished=F(0)
        while self.heap:
            if -self.heap[0][0]<self.best:break
            L=self.L;L.charge();U,path,b,d,state=self._pop();self.unfinished=U;A=Arena(L)
            try:
                A.add(path.n);p=self._raw(path)
                if not self._possible(U,p):self.unfinished=F(0);continue
                self.stats["full_nodes"if full else"donor_nodes"]+=1
                t,R=self._donor_row(p,d,A,state);Q=dict(R)
                if full:
                    O=self._old_row(p);A.add(sum(_cells(q)for q in O));bt=self._check(b*O[STOP])
                    if bt>self.O.bound(len(p)):raise ValueError("actual old prefix/complete envelope parity")
                    self.stats["full_terminals"]+=1;self._better(p,self.b*bt+self.a*t)
                    for y in range(STOP):
                        L.charge();z=self._check(b*O[y]);v=Q.get(y,F(0));w=p+bytes((y,))
                        self._push(path,y,z,v,w,state)
                else:
                    if t:
                        self.stats["donor_terminals"]+=1;V=self._check(self.b*self.O.bound(len(p))+self.a*t)
                        if self._possible(V,p):self._better(p,self.b*self._old_word(p)+self.a*t)
                        else:self.stats["old_word_pruned"]+=1
                    for y,v in R:
                        L.charge();self._push(path,y,None,v,p+bytes((y,)),state)
                self.unfinished=F(0)
            finally:
                A.close();self._drop(path)
                if state is not None:state.close()
    def _remaining(self):
        h=-self.heap[0][0]if self.heap else F(0)
        return max(self.best,self.unfinished,h,self.b*self.O.bound(0)if self.route=="donor"else F(0))
    def run(self):
        if not self.valid:raise ValueError("actual single pretarget MAP search")
        self.valid=False;reason=None;cert=False;upper=F(1)
        try:
            if self.a:
                self._search(False);self._clear()
                outside=self.b*self.O.bound(0)
                if self.O.maximum is not None:
                    # Donor-supported search COMPLETE. If incumbent
                    # <= beta*m_B, old lex-min MAP has D(w_B)=0,
                    # otherwise its positive donor mass would win.
                    w,m=self.O.maximum
                    if self.best<=self.b*m:self._better(w,self.b*m)
                    cert=True;upper=self.best
                elif self.word is not None and(self.best>outside or self.best==outside and self.word==b""):
                    cert=True;upper=self.best
                elif self.fallback=="full"and self.O.row is not None:
                    self.route="full";self._search(True);cert=self.word is not None;upper=self.best
                else:reason="actual old-only words remain; complete old prefix fallback not admitted";upper=max(self.best,outside)
            elif self.O.maximum is not None:
                self._better(*self.O.maximum);cert=True;upper=self.best
            elif self.O.row is not None and self.fallback=="full":
                self._search(True);cert=self.word is not None;upper=self.best
            else:
                self._better(b"",self._old_word(b""));upper=max(self.best,self.O.bound(0));cert=self.best==upper
                if not cert:reason="actual full old prefix fallback not admitted"
        except Refused as e:
            reason=str(e)or"declared exact MAP resource refusal";upper=self._remaining()
        finally:
            self._clear();self.H.close();self.I.close()
        return Result(self.word,self.best,upper,cert,self.route,reason,dict(self.stats,named=self.L.receipt()))

def decode(D,O,alpha,L,*,fallback="full",owner_certified=False):
    """Generic exact MAP, lexicographically smallest maximizing raw
    word. With strict positive proper stopped old law, full prefix
    route has only finitely many nodes above any positive incumbent:
    otherwise finite branching yields an infinite path with positive
    cylinder mass, contradiction. Resource cap may still refuse.
    Returned candidate on refusal is NOT certified output.
    """
    return Search(D,O,alpha,L,fallback=fallback,owner_certified=owner_certified).run()

