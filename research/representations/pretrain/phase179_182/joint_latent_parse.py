"""All-path latent-state lift of a proper raw grammar with the SAME old-byte reserve.

Source-only library; no corpus loader, model fitting, score driver, or fixture.
All event kernels are finite proper rows. They may encode arbitrary typed
finite-state effects; they do not change grammar choices or byte emissions.
Exact Fraction mode or positive directed Decimal arithmetic; no subtracting
nearly equal carry weights. A finite capture automaton is a general sufficient
summary of completed raw capture; pure complete-capture callback is exact
direct fallback. This is not a universal finite-state compression theorem.
"""
from dataclasses import dataclass
from decimal import Decimal as D, Context, ROUND_FLOOR, ROUND_CEILING
from fractions import Fraction as F
from time import monotonic
from math import isfinite,lcm
from types import MappingProxyType

class Refused(RuntimeError): pass

class Limits:
    """Named work, retained vector cells, and integer operand cap.
    Caller still owns physical AS, input/codec/kernel storage, and watchdog.
    Counts are not Python heap byte or wall-time guarantees.
    """
    def __init__(self, work, cells, seconds, bits=None):
        if type(work) is not int or work<0 or type(cells) is not int or cells<0 or not isfinite(seconds) or seconds<=0:
            raise ValueError('finite resource offer')
        if bits is not None and (type(bits) is not int or bits<=0): raise ValueError('limbs')
        self.work=work; self.cells=cells; self.bits=bits
        self.deadline=monotonic()+seconds; self.used=0; self.live=0; self.peak=0
    def charge(self,n=1):
        if type(n) is not int or n<0 or self.used+n>self.work or monotonic()>self.deadline:
            raise Refused('work/deadline')
        self.used+=n
    def take(self,n):
        self.charge(0)
        if n<0 or self.live+n>self.cells: raise Refused('retained vector cells')
        self.live+=n; self.peak=max(self.peak,self.live)
    def release(self,n):
        self.live-=n
        if self.live<0: raise AssertionError('live')
    def receipt(self): return dict(named_work=self.used,peak_vector_cells=self.peak,live_vector_cells=self.live)

def _exact(x):
    if type(x) is int or isinstance(x,F) or isinstance(x,D) and x.is_finite(): return F(x)
    raise ValueError('exact scalar only')

class Arithmetic:
    """Each scalar (lo,hi) encloses a nonnegative exact value."""
    def __init__(self,L,precision=None):
        self.L=L; self.precision=precision
        if precision is not None:
            if type(precision) is not int or precision<2: raise ValueError('precision')
            self.C=(Context(prec=precision,rounding=ROUND_FLOOR,Emin=-999999999,Emax=999999999),
                    Context(prec=precision,rounding=ROUND_CEILING,Emin=-999999999,Emax=999999999))
        else: self.C=None
        self.zero=self.number(0); self.one=self.number(1)
    def _guard(self,*q):
        b=self.L.bits
        if b is not None:
            for v in q:
                if max(v.numerator.bit_length(),v.denominator.bit_length())>b: raise Refused('rational limb cap')
    def _convert(self,x,i):
        q=_exact(x);self._guard(q)
        if q<0: raise ValueError('negative mass')
        if self.C is None:return q
        c=self.C[i]
        z=c.divide(D(q.numerator),D(q.denominator))
        if not z.is_finite(): raise Refused('decimal exponent')
        return z
    def bound(self,lo,hi):
        if _exact(lo)<0 or _exact(lo)>_exact(hi): raise ValueError('positive interval')
        self.L.charge()
        return (self._convert(lo,0),self._convert(hi,1))
    def number(self,x): return self.bound(x,x)
    def _op(self,op,x,y,i):
        if self.C is None:
            self._guard(x,y)
            b=self.L.bits
            if b is not None:
                # Conservative pre-allocation estimate for unreduced rational
                # products/cross products. A cancellation may allow a wider
                # path than this route admits; never a mathematical exclusion.
                if op=='add':
                    w=max(x.numerator.bit_length()+y.denominator.bit_length(),
                          y.numerator.bit_length()+x.denominator.bit_length())+1
                    v=x.denominator.bit_length()+y.denominator.bit_length()
                elif op=='multiply':
                    w=x.numerator.bit_length()+y.numerator.bit_length()
                    v=x.denominator.bit_length()+y.denominator.bit_length()
                else:
                    w=x.numerator.bit_length()+y.denominator.bit_length()
                    v=x.denominator.bit_length()+y.numerator.bit_length()
                if max(w,v)>b: raise Refused('rational temporary limb cap')
            z=x+y if op=='add' else x*y if op=='multiply' else x/y
            self._guard(z);return z
        z=getattr(self.C[i],op)(x,y)
        if not z.is_finite(): raise Refused('decimal exponent')
        return z
    def add(self,x,y):
        self.L.charge();return tuple(self._op('add',x[i],y[i],i) for i in (0,1))
    def mul(self,x,y):
        self.L.charge();return tuple(self._op('multiply',x[i],y[i],i) for i in (0,1))
    def div(self,x,y):
        if y[0]<=0: raise Refused('positive denominator unresolved')
        self.L.charge();return (self._op('divide',x[0],y[1],0),self._op('divide',x[1],y[0],1))
    def sum(self,X):
        a=self.zero
        for x in X:a=self.add(a,x)
        return a
    def zeros(self,k): return (self.zero,)*k
    def scale(self,V,x): return tuple(self.mul(v,x) for v in V)
    def plus(self,V,U): return tuple(self.add(v,u) for v,u in zip(V,U))

def _ticket_row(row,k=None):
    a=tuple(row)
    if not a or k is not None and len(a)!=k or any(type(x) is not int or x<0 for x in a) or not sum(a):
        raise ValueError('proper ticket row')
    t=sum(a);return tuple(F(x,t) for x in a)

class Kernel:
    """Immutable finite actual event law, sparse proper transition rows.
    bank[event] is K deterministic integer destinations, OR K dense
    nonnegative integer ticket rows. Missing events use identity IF requested.
    Event keys are immutable actual schema/action symbols, not raw labels
    revealed before their capture is complete. Caller owns portable encoding.
    """
    def __init__(self,K,bank,default_identity=False):
        if type(K) is not int or K<1:raise ValueError('state dimension')
        self.K=K;self.identity=bool(default_identity);self.bank={}
        for e,rr in bank.items():
            rr=tuple(rr)
            if len(rr)!=K:raise ValueError('kernel rows')
            if all(type(v) is int and 0<=v<K for v in rr):
                self.bank[e]=tuple(((v,F(1)),) for v in rr)
            else:
                self.bank[e]=tuple(tuple((j,p)for j,p in enumerate(_ticket_row(r,K))if p)for r in rr)
        self.bank=MappingProxyType(self.bank)
    def apply(self,A,V,e):
        r=self.bank.get(e)
        if r is None:
            if self.identity:return V
            raise ValueError('missing declared event kernel')
        out=list(A.zeros(self.K))
        for i,x in enumerate(V):
            if not x[1]:continue
            for j,p in r[i]:
                out[j]=A.add(out[j],A.mul(x,A.number(p)))
        return tuple(out)

class DFA:
    """Complete finite capture classifier. Rows=(default,next_overrides).
    No meaning attached to states, labels or alphabet beyond actual bytes.
    Output at STOP depends on reached state, not later raw observations.
    """
    def __init__(self,labels,rows,start=0):
        self.labels=tuple(labels);self.start=start;self.rows=tuple((d,MappingProxyType(dict(r)))for d,r in rows);k=len(self.labels)
        if not k or len(self.rows)!=k or type(start) is not int or not 0<=start<k:raise ValueError('DFA shape')
        for d,r in self.rows:
            if type(d) is not int or not 0<=d<k or any(type(b) is not int or not 0<=b<256 or type(q) is not int or not 0<=q<k for b,q in r.items()):
                raise ValueError('DFA transition')
    def step(self,s,b):
        d,r=self.rows[s];return r.get(b,d)
    def classify(self,w,L):
        s=self.start
        for b in w:
            L.charge();s=self.step(s,b)
        return self.labels[s]
    @classmethod
    def literals(cls,default,overrides):
        # Actual finite literal classifier; not a latent assumption. Prefix
        # trie + dead state, every nonexact/unknown string maps to default.
        labels=[default]; ch=[{}]
        for w,v in overrides.items():
            if type(w) is not bytes:raise ValueError('literal')
            i=0
            for b in w:
                if b not in ch[i]:ch[i][b]=len(ch);ch.append({});labels.append(default)
                i=ch[i][b]
            labels[i]=v
        dead=len(ch);ch.append({});labels.append(default)
        return cls(labels,tuple((dead,r)for r in ch))

class Direct:
    """Pure causal complete-capture classifier. No efficient summary assumed."""
    def __init__(self,f):self.f=f
    def classify(self,w,L):
        L.charge(len(w)+1);return self.f(w)

class DenseCarrier:
    """Fixed finite state algebra; the parse engine also accepts a caller's
    arbitrary sparse semantic-state carrier with the SAME six methods.
    All masses are nonnegative and every step is proper linear pushforward.
    """
    def __init__(self,A,K):self.A=A;self.K=K.K;self.kernel=K
    def zero(self):return self.A.zeros(self.K)
    def alive(self,V):return any(x[1]for x in V)
    def merge(self,V,U):return self.A.plus(V,U)
    def scale(self,V,x):return self.A.scale(V,x)
    def step(self,V,event):return self.kernel.apply(self.A,V,event)
    def cells(self,V):return self.K

class Queue:
    """Sparse position index; carrier determines actual named state cells.
    Values immutable, no mutation of an already published vector."""
    def __init__(self,L,C):self.L=L;self.C=C;self.D={};self.cell_count=0
    def add(self,i,v):
        if not self.C.alive(v):return
        old=self.D.get(i)
        if old is not None:v=self.C.merge(old,v)
        n=self.C.cells(v);self.L.take(n)
        try:self.D[i]=v
        except BaseException:self.L.release(n);raise
        self.cell_count+=n
        if old is not None:
            m=self.C.cells(old);self.L.release(m);self.cell_count-=m
    def pop(self,i):
        if i not in self.D:return self.C.zero()
        v=self.D.pop(i);n=self.C.cells(v);self.L.release(n);self.cell_count-=n;return v
    def swap(self,J):
        self.D,J.D=J.D,self.D
        self.cell_count,J.cell_count=J.cell_count,self.cell_count
    def close(self):
        self.D.clear();self.L.release(self.cell_count);self.cell_count=0

@dataclass(frozen=True)
class Field:
    """Actual frozen field choice rows and immutable capture atom law.
    Generator M supplied by owner (e.g. Adaptive snapshot before observed field).
    Nonempty delimiters ensure positive raw progress between blocks.
    """
    templates: tuple
    delimiters: tuple
    t: tuple
    d: tuple
    atoms: tuple
    reserve: int
    stop: F=F(1,2)
    @classmethod
    def from_generator(cls,M,j):
        t,d=M.rows[j];G=M.G
        return cls(tuple(tuple(q.anchors)for q in G.templates),
                   tuple(G.tok.words[k]for k in (G.source_delims if j==0 else G.query_delims)),
                   tuple(t),tuple(d),tuple(M.atoms),M.reserve)
    def __post_init__(self):
        for k,v in (('templates',tuple(tuple(r)for r in self.templates)),
                    ('delimiters',tuple(self.delimiters)),('t',tuple(self.t)),('d',tuple(self.d)),
                    ('atoms',tuple(tuple(x)for x in self.atoms))):
            object.__setattr__(self,k,v)
        if not self.templates or any(not a or any(type(w) is not bytes for w in a)for a in self.templates):raise ValueError('templates')
        if any(type(w) is not bytes or not w for w in self.delimiters):raise ValueError('positive delimiter length')
        _ticket_row(self.t,len(self.templates));_ticket_row(self.d,len(self.delimiters)+1)
        if self.d[0]<=0 or type(self.reserve) is not int or self.reserve<=0 or not 0<_exact(self.stop)<=1:raise ValueError('proper stopped reserve')
        if any(type(w) is not bytes or type(n) is not int or n<=0 for w,n in self.atoms)or len(set(w for w,n in self.atoms))!=len(self.atoms):raise ValueError('atom law')

class Trie:
    """Actual sparse atom dictionary. Stored once per frozen field scoring call."""
    def __init__(self,atoms,L):
        self.root={}
        for w,t in atoms:
            p=self.root;L.charge(len(w)+1)
            for b in w:p=p.setdefault(b,{})
            p[-1]=(w,t)
    def matches(self,w,i,L):
        p=self.root
        if -1 in p:yield i,p[-1]
        for j in range(i,len(w)):
            L.charge();p=p.get(w[j])
            if p is None:break
            if -1 in p:yield j+1,p[-1]

@dataclass(frozen=True)
class CaptureLaw:
    """Default proper stopped capture: same old byte law + finite atom row."""
    hazard:F
    reserve:F
    atoms:object
    def atom(self,w):return self.atoms.get(w,F(0))

class CaptureProvider:
    """Frozen proper per-slot capture provider protocol (default shared law).
    law(j,t,s): positive hazard/reserve, atom(word) exact mass; the masses
    of finite atom branches sum to 1-reserve. atom_matches enumerates
    every matching nonzero candidate word (duplicates removed). continue
    returns actual raw geometric continuation times (role byte / old byte).
    No state-kernel feedback into this input law. Caller owns proper law
    certificate, immutable actual per-field snapshot and provenance.
    """
    def __init__(self,M,L):
        self.L=L;self.trie=Trie(M.atoms,L);z=M.reserve+sum(t for w,t in M.atoms)
        self.X=CaptureLaw(M.stop,F(M.reserve,z),MappingProxyType({w:F(t,z)for w,t in M.atoms}))
        self.depth=max((len(w)for w,t in M.atoms),default=0)
    def law(self,j,t,s):return self.X
    def atom_matches(self,w,i,L):return tuple((q,v[0])for q,v in self.trie.matches(w,i,L))
    def continuation(self,A,X,y,inv):return A.number(1-X.hazard)

class RoleProvider:
    """Actual role_capture_ppm.FieldLaw snapshot adapter. Same grammar
    geometry/tickets, proper role hazard/empirical byte/global+local+copy.
    All coincident atom suborigins are summed because the event ABI sees
    only actual chosen atom bytes (not which additive atom bank produced
    them). A program needing distinct suborigins must expose them as
    separate events/provider; not an equivalence claim for that program.
    """
    def __init__(self,S):
        self.S=S;G=S.G;j=S.j
        def tickets(P):
            P=tuple(map(_exact,P))
            if any(p<0 for p in P)or sum(P)!=1:raise ValueError('actual normalized field row')
            d=lcm(*(p.denominator for p in P));return tuple((p*d).numerator for p in P)
        DW=tuple(G.tok.words[k]for k in(G.source_delims if j==0 else G.query_delims))
        self.field=Field(tuple(tuple(t.anchors)for t in G.templates),DW,tickets(S.T),tickets(S.K),(),1)
        self.depth=max(S.trie.depth,S.copy_trie.depth)
    def law(self,j,t,s):
        if j!=self.S.j:raise ValueError('actual frozen role field')
        return self.S.A[j,t,s]
    def atom_matches(self,w,i,L):
        L.charge(2*(1+min(self.depth,len(w)-i)))
        return self.S.match_at(w,i)
    def continuation(self,A,X,y,inv):
        v=A.number(F(X.byte_escape,X.byte_total))
        n=X.byte_counts.get(y,0)
        if n:v=A.add(v,A.mul(A.number(F(n,X.byte_total)),inv()))
        return A.mul(A.number(1-X.hazard),v)

def _starts(w,a,i,L):
    L.charge(len(a)+1);return w.startswith(a,i)

def lift_field(A,M,w,j,old_prefix,initial,K,classifier,gate=F(1),length_mass=None,baseline_classifier=None,carrier=None,positions=False,baseline_events=None,span_required=None,capture_provider=None):
    """Complete joint mass vector relative to OLD BYTE law (not length law).

    old_prefix[p]=(lo,hi) actual INVERSE old byte prefix probability (the
    existing phase170 prefix_inv convention), directed, identical for every
    parse path. Endpoints must use A's scalar arithmetic type. No source access here. initial vector
    may carry unnormalized mass from previous field. gate grammar branch
    vs old-byte/geometric baseline. The baseline's declared state event
    ('baseline',j,label) is evaluated only at completed field.
    classifier(j,template,capture_slot) -> DFA or pure Direct; immutable.
    Grammar events: ('grammar',j), ('template',j,t),
    ('anchor',j,t,anchor), ('raw',j,t,slot), ('atom',j,t,slot,atom_bytes),
    ('capture',j,t,slot,label), ('delimiter',j,d), ('stop',j).
    'raw'/'atom' are latent choices before emission; 'capture' after STOP.
    For arbitrary immutable semantic-state weights supply carrier with six
    methods above; K may be None. Carrier owns temporary operation caps and
    initial validation; queue charges its actual cells(V). Events append
    a (start,end) span when positions=True, None for not-yet-known end;
    exact direct capture route then retains all starts. Optionally supply
    span_required(j,t,s) from a CERTIFIED actual event-kernel dependency:
    false means capture completion ignores starting position, so finite
    DFA carry may emit (None,end) for that slot even with other positions.
    This is causal local field position, not answer length or gold data.
    baseline_events(w,j,L), if supplied instead of baseline_classifier,
    is the actual proper completed-field semantic event sequence for the
    old branch (e.g. canonical_baseline below). No change to PPM input law.
    Optional capture_provider obeys frozen proper per-slot capture protocol;
    with RoleProvider pass its .field as M. This is the SAME all-path
    parser, no duplicate old observer.
    """
    if type(w) is not bytes or len(old_prefix)!=len(w)+1 or type(j)is not int:raise ValueError('actual field geometry')
    if carrier is None:
        if len(initial)!=K.K:raise ValueError('finite state shape')
        C0=DenseCarrier(A,K);scratch=12*K.K
    else:C0=carrier;scratch=0
    n=len(w);g=_exact(gate)
    def event(tag,*args,span=None):
        e=(tag,j,*args)
        return e+(span,)if positions else e
    if not 0<=g<=1:raise ValueError('field mixture gate')
    L=A.L; base_live=L.live
    # Scratch vectors for sequential scalar/kernel/queue operations. Named
    # arithmetic geometry; physical bytes and model/inputs separate.
    L.take(scratch)
    Q=[];atom_live=0
    def queue():
        q=Queue(L,C0);Q.append(q);return q
    def ev(x,e):return C0.step(x,e)if C0.alive(x)else x
    def force(p,q):
        if p==q:return A.one
        return A.div(old_prefix[q],old_prefix[p])
    try:
        if old_prefix[0]!=A.one or any(x[0]<=0 or x[0]>x[1] for x in old_prefix):raise Refused('actual old prefix interval')
        out=C0.zero()
        if g<1:
            if length_mass is None or not 0<length_mass[0]<=length_mass[1]<=1:raise ValueError('positive baseline length law')
            if baseline_events is not None:
                if baseline_classifier is not None:raise ValueError('one actual baseline semantic adapter')
                b=initial
                for e in baseline_events(w,j,L):
                    L.charge();b=ev(b,e)
            else:
                z=baseline_classifier.classify(w,L)if baseline_classifier is not None else None
                b=ev(initial,event('baseline',z,span=(0,n)))
            out=C0.scale(b,A.mul(A.number(1-g),length_mass))
        if not g:return out
        B=queue();B.add(0,C0.scale(ev(initial,event('grammar',span=(0,None))),A.number(g)))
        T=tuple(A.number(x)for x in _ticket_row(M.t));Drow=tuple(A.number(x)for x in _ticket_row(M.d))
        CP=CaptureProvider(M,L)if capture_provider is None else capture_provider
        if hasattr(CP,'field')and CP.field!=M:raise ValueError('actual same capture field geometry/weights')
        laws={}
        for t,anchors in enumerate(M.templates):
            for s in range(len(anchors)-1):
                X=CP.law(j,t,s)
                if not 0<_exact(X.hazard)<=1 or not 0<_exact(X.reserve)<=1:raise ValueError('actual positive stopped capture reserve')
                laws[t,s]=(X,A.number(X.reserve),A.number(X.hazard))
        def continuation(X,i):
            return CP.continuation(A,X,w[i],lambda:force(i,i+1))
        S=[]
        for t,anchors in enumerate(M.templates):
            ops=[];C={}
            for h,a in enumerate(anchors):
                if h:
                    s=h-1; c=classifier(j,t,s)
                    if not isinstance(c,(DFA,Direct)):raise ValueError('capture classifier')
                    # Sparse finite automaton support never exceeds the
                    # number of starts. Merging exact congruent states
                    # avoids recomputing all substring classifications.
                    # If a caller needs complete positional spans, use
                    # direct starts (no unsafe cross-position merge).
                    needs_span=positions and (span_required is None or span_required(j,t,s))
                    route='automaton' if isinstance(c,DFA) and not needs_span else 'direct'
                    ops.append(('capture',s,c,route))
                ops.append(('anchor',h,a,None))
            V=tuple(queue()for _ in range(len(ops)+1))
            for h,o in enumerate(ops):
                if o[0]=='capture'and o[3]=='automaton':C[h]=queue()
            S.append((tuple(ops),V,C))
        final=C0.zero()
        for i in range(n+1):
            L.release(atom_live);atom_live=0
            L.charge();b=B.pop(i);v=C0.zero();J0=None
            for t,(ops,V,C) in enumerate(S):
                if T[t][1]and C0.alive(b): V[0].add(i,C0.scale(ev(b,event('template',t,span=(i,None))),T[t]))
                for h,(kind,s,obj,route) in enumerate(ops):
                    x=V[h].pop(i)
                    if kind=='anchor':
                        a=obj
                        if C0.alive(x)and _starts(w,a,i,L):
                            q=i+len(a);V[h+1].add(q,C0.scale(ev(x,event('anchor',t,s,span=(i,q))),force(i,q)))
                        continue
                    c=obj;X,rr,stop=laws[t,s]
                    def finish(y,label,q,scale,start=i):
                        if scale[1] and C0.alive(y):
                            V[h+1].add(q,C0.scale(ev(y,event('capture',t,s,label,span=(start,q))),scale))
                    alive=C0.alive(x)
                    if route=='automaton':
                        Cq=C[h]
                        if alive:Cq.add(c.start,C0.scale(ev(x,event('raw',t,s,span=(i,None))),rr))
                        # Current carry corresponds to raw captures ending
                        # exactly at i. Stop or continue on actual next byte.
                        # New carry separate to avoid repeated same-byte step.
                        J=Queue(L,C0)
                        try:
                            while Cq.D:
                                z=next(iter(Cq.D));y=Cq.pop(z)
                                finish(y,c.labels[z],i,stop,start=None)
                                if i<n:
                                    L.charge();J.add(c.step(z,w[i]),C0.scale(y,continuation(X,i)))
                            Cq.swap(J)
                        finally:J.close()
                    elif alive:
                        y=C0.scale(ev(x,event('raw',t,s,span=(i,None))),rr);rate=stop
                        for q in range(i,n+1):
                            L.charge()
                            if not rate[1]:break
                            # Actual complete-capture classifier, no inferred
                            # default; copy length is charged separately.
                            L.charge(q-i+1)
                            finish(y,c.classify(w[i:q],L),q,rate)
                            if q<n:rate=A.mul(rate,continuation(X,q))
                    if alive:
                        if J0 is None:
                            # At most one distinct raw capture per end in
                            # actual finite dictionary; shared within cut.
                            # Named retained match records (end + raw
                            # reference + record reference), at most one
                            # per end; provider owns additional temporary
                            # matching scratch / physical allocator.
                            qcap=3*(1+min(getattr(CP,'depth',n-i),n-i))
                            L.take(qcap);atom_live=qcap
                            J0=tuple(CP.atom_matches(w,i,L))
                            if 3*len(J0)>qcap:raise ValueError('actual unique atom matches')
                        for q,word in J0:
                            p=X.atom(word)
                            if p:
                                y=ev(x,event('atom',t,s,word,span=(i,q)))
                                finish(y,c.classify(word,L),q,A.mul(A.number(p),force(i,q)))
                v=C0.merge(v,V[-1].pop(i))
            if i==n:
                final=C0.scale(ev(v,event('stop',span=(n,n))),Drow[0])
            elif C0.alive(v):
                for r,a in enumerate(M.delimiters):
                    if Drow[r+1][1]and _starts(w,a,i,L):
                        q=i+len(a);B.add(q,C0.scale(ev(v,event('delimiter',r,span=(i,q))),A.mul(Drow[r+1],force(i,q))))
        if any(q.D for q in Q):raise AssertionError('unconsumed input frontier')
        return C0.merge(out,final)
    finally:
        for q in Q:q.close()
        L.release(scratch+atom_live)
        if L.live!=base_live:raise AssertionError('vector accounting')

def canonical_baseline(G,classifier,positions=False):
    """Exact same event semantics after complete observed PPM field.
    Canonical parse is a deterministic PUBLIC function after actual STOP;
    not selected as the grammar latent parse and not scored as one.
    Raw origin on canonical branch is an explicit synthetic convention;
    baseline generated no actual grammar atom-choice origin. Input bytes
    and proper geometric field length unchanged. No answer/future field.
    """
    def events(w,j,L):
        def ev(tag,*args,span=None):
            e=(tag,j,*args);return e+(span,)if positions else e
        L.charge(len(w)+1)
        yield ev('grammar',span=(0,None))
        p=0
        DW=tuple(G.tok.words[k]for k in (G.source_delims if j==0 else G.query_delims))
        for b,d in G.blocks(w,bool(j)):
            L.charge(1+len(b)*len(G.templates))
            k,V=G.parse(b);T=G.templates[k];q=p
            if len(V)+1!=len(T.anchors):raise ValueError('actual canonical parse arity')
            yield ev('template',k,span=(p,None))
            for h,a in enumerate(T.anchors):
                if h:
                    s=h-1;v=V[s];r=q+len(v)
                    if not _starts(w,v,q,L):raise ValueError('actual canonical capture reconstruction')
                    yield ev('raw',k,s,span=(q,None))
                    yield ev('capture',k,s,classifier(j,k,s).classify(v,L),span=(q,r))
                    q=r
                r=q+len(a)
                if not _starts(w,a,q,L):raise ValueError('actual canonical anchor reconstruction')
                yield ev('anchor',k,h,span=(q,r));q=r
            if q!=p+len(b):raise ValueError('actual canonical block reconstruction')
            p=q
            if d:
                x=DW[d-1];r=p+len(x)
                if not _starts(w,x,p,L):raise ValueError('actual canonical delimiter reconstruction')
                yield ev('delimiter',d-1,span=(p,r));p=r
        if p!=len(w):raise ValueError('actual complete canonical field reconstruction')
        yield ev('stop',span=(p,p))
    return events

def episode(A,K,initial_tickets,fields,head_masses=None):
    """Each fields entry kwargs for lift_field except A,K,initial.
    Same public adaptation/framing snapshots are caller-provided. Only the
    input state is inferred; no answer accessed for state construction.
    head_masses optional actual proper answer-row target mass per state,
    already evaluated on training answer. For generation use normalized
    posterior + actual head distribution; full-string STOP is external.
    Returns joint relative input mass and conditional answer interval.
    """
    v=tuple(A.number(x)for x in _ticket_row(initial_tickets,K.K))
    for spec in fields:v=lift_field(A,K=K,initial=v,**spec)
    z=A.sum(v)
    if z[0]<=0:raise Refused('positive input marginal unresolved')
    post=tuple((a,min(b,A.one[1]))for a,b in (A.div(x,z)for x in v))
    r=dict(input_relative=z,posterior=post,weights=v)
    if head_masses is not None:
        H=tuple(head_masses)
        if len(H)!=K.K or any(x[0]<0 or x[0]>x[1] or x[1]>1 for x in H):raise ValueError('proper head mass interval')
        p=A.sum(A.mul(x,h)for x,h in zip(v,H))
        lo,hi=A.div(p,z)
        r.update(joint_answer_relative=p,conditional_answer=(lo,min(hi,A.one[1])))
    return r

