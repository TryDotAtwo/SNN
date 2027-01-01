"""Actual causal donor residual pools for CSF role/form products.

Positive exact hash-cons of immutable marked path suffixes. Form silent
arcs emit original raw bytes, selected arcs request one typed identity;
identity silent arcs emit nothing, selected arcs supply actual raw bytes.
Optional retain_original on form pool keeps selected original raw payload
for an explicitly decoded original-hole branch; default old semantics.
Form leaf carries actual terminator, original raw word stays on the root
for the matched direct control. No equality based on directed boxes.

Optional fixed-law epsilon elimination folds all right silent runs into
next-hole rows plus stop probability, without enumerating paths. Same
positive weighted language; a sufficient congruence, not minimal rank.
Editable route retains actual physical SRP slot on EVERY arc. Finite
positive ticket multipliers reweight old path transitions and normalize
once per actual donor root; no changed dispatch/output/atom support.
Pool owner certifies immutable actual donor/bank/role binding, including
actual same physical role slots in editable donors (token external), independent
path draws; root multiplicities are actual prior occurrence weights.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def _sig(s):return (0,)if s is None else(1,s[0],s[1])
def _slot(s):return (-1,-2)if s is None else s
def _order(k):d,s,w,m=k;return d,_sig(s),w,_slot(m)
def _limbs(x):return (x.numerator.bit_length()+63)//64+(x.denominator.bit_length()+63)//64
def _f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact rational path weight")

@dataclass(frozen=True)
class Edge:
    dest:int
    sig:object
    word:bytes
    mass:tuple
    slot:object=None
    probability:object=None

@dataclass(frozen=True)
class Node:
    arcs:tuple
    stop:tuple
    term:object
    tail:tuple
    stop_probability:object=None

@dataclass(frozen=True)
class Root:
    state:int
    word:tuple # actual (body bytes,final bool,delimiter ID)
    token:object
    weight:tuple
    ticket:F

class Pool:
    def __init__(self,A,side,*,editable=False,epsilon="auto",role_token=None,retain_original=False,owner_certified=False):
        if owner_certified is not True or side not in("form","identity")or type(editable)is not bool or type(retain_original)is not bool or retain_original and side!="form"or epsilon not in("auto","keep","eliminate")or editable and role_token is None:raise ValueError("actual prior donor role/bank owner")
        if epsilon=="eliminate" and (side!="identity"or editable):raise ValueError("fixed unmarked identity epsilon elimination only")
        self.A=A;self.L=A.L;self.side=side;self.editable=editable;self.retain_original=retain_original;self.epsilon=epsilon;self.role_token=role_token;self.H=Arena(self.L);self.valid=True;self.nodes=[];self.keys=[];self.index={};self.roots=[];self.tokens=set();self.revision=0;self.stats={"donors":0,"input_states":0,"input_arcs":0,"merged":0,"epsilon":0,"epsilon_refused":0}
    def _check(self):
        if not self.valid:raise ValueError("closed actual donor pool")
    def close(self):
        self.valid=False;self.nodes.clear();self.keys.clear();self.index.clear();self.roots.clear();self.tokens.clear();self.H.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def _bound(self,x):
        cap=getattr(self.L,"bits",None)
        if cap is not None and max(x.numerator.bit_length(),x.denominator.bit_length())>cap:raise Refused("actual exact donor residual limb cap")
        return x
    def _op(self,a,b,mul=False):
        # Conservative pre-allocation limb forecast; refusal retains
        # general directed keep route, not a semantic exclusion.
        cap=getattr(self.L,"bits",None)
        if cap is not None:
            if mul:q=max(a.numerator.bit_length()+b.numerator.bit_length(),a.denominator.bit_length()+b.denominator.bit_length())
            else:q=max(a.numerator.bit_length()+b.denominator.bit_length()+1,b.numerator.bit_length()+a.denominator.bit_length()+1,a.denominator.bit_length()+b.denominator.bit_length())
            if q>cap:raise Refused("actual exact donor residual arithmetic admission")
        self.L.charge();return self._bound(a*b if mul else a+b)
    def _prob(self,e):
        p=getattr(e,"probability",None)
        if p is None and getattr(self.A,"precision",None)is None:
            if e.mass[0]!=e.mass[1]:raise ValueError("actual exact donor arithmetic")
            p=_f(e.mass[0])
        return None if p is None else self._bound(_f(p))
    def _arc_key(self,d,e,j):
        s=e.sig
        if s is not None and (type(s)is not tuple or len(s)!=2 or type(s[0])is not int or type(s[1])is not tuple or not s[1]):raise ValueError("actual typed ordered role signature")
        m=getattr(e,"slot",None)if self.editable else None
        if self.editable and (type(m)is not tuple or len(m)!=2 or type(m[0])is not int or type(m[1])is not int or m[0]<0 or m[1]<-1):raise ValueError("actual physical role slot mark on every path edge")
        keep=(self.side=="form")==(s is None) or self.retain_original
        w=d.segment(e)if keep else b""
        if type(w)is not bytes or keep and not w:raise ValueError("actual nonempty raw descriptor interval")
        return j,s,w,m
    def _intern(self,R,stop,term,exact,*,unique=None):
        A=self.A;L=self.L;T=[]
        if exact:
            sp=self._bound(_f(stop));st=A.number(sp)
            if sp<0 or any(p<=0 for p in R.values()):raise ValueError("actual positive path row")
            # Exact conditional prior row is proper. Elimination of
            # identity silences also has row sum one.
            z=sp
            for p in R.values():z=self._op(z,p)
            if z!=1:raise ArithmeticError("actual normalized donor residual row")
            K=(term,sp,tuple((k,R[k])for k in sorted(R,key=_order)))
            j=self.index.get(K)
            if j is not None:return j
            for k,p in K[2]:
                d,s,w,m=k;T.append(Edge(d,s,w,A.number(p),m,p))
        else:
            sp=None;st=stop;K=("unmerged",unique)
            if K in self.index:raise ValueError("unique actual directed donor row")
            for k in sorted(R,key=_order):
                d,s,w,m=k;T.append(Edge(d,s,w,R[k],m,None))
            z=A.add(st,A.sum(e.mass for e in T))
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual directed donor row normalization")
        t=st
        if self.side=="identity":
            for e in T:
                if e.sig is None:t=A.add(t,A.mul(e.mass,self.nodes[e.dest].tail))
        # Exact stored row weights, mark and bytes, key and arc
        # references. Named cells/limbs only; hard host cap separate.
        cells=9+(0 if sp is None else _limbs(sp))+sum(8+len(e.word)+(0 if e.sig is None else 2+len(e.sig[1]))+(0 if e.probability is None else _limbs(e.probability))for e in T)
        self.H.add(cells);j=len(self.nodes)
        # On exceptional allocator failure caller rolls back or
        # closes; no partially appended row is ever returned.
        self.nodes.append(Node(tuple(T),st,term,t,sp));self.keys.append(K);self.index[K]=j
        return j
    def _rollback(self,n,held):
        # Existing immutable IDs unchanged; optional newly reached
        # states have no escaped root after refusal.
        while len(self.keys)>n:self.index.pop(self.keys.pop(),None)
        while len(self.nodes)>n:self.nodes.pop()
        self.H.drop(self.H.n-held)
    def _build(self,d,eliminate,exact,serial):
        L=self.L;H=Arena(L)
        try:
            n=len(d.rows);H.add(n);J=[None]*n
            for i in reversed(range(n)):
                U=d.rows[i];term=(d.final,d.delimiter)if self.side=="form"and not U else None
                stop=F(not U)if exact else self.A.number(int(not U));R={};T=Arena(L)
                try:
                    def put(k,p):
                        if k in R:R[k]=self._op(R[k],p)if exact else self.A.add(R[k],p)
                        else:T.add(6+len(k[2]));R[k]=p
                    for e in U:
                        L.charge()
                        if type(e.dest)is not int or not i<e.dest<n:raise ValueError("actual acyclic donor path DAG")
                        k=self._arc_key(d,e,J[e.dest]);p=self._prob(e)if exact else e.mass
                        if exact and (p is None or p<=0):raise ValueError("actual exact positive donor path")
                        if eliminate and e.sig is None:
                            q=self.nodes[J[e.dest]]
                            if q.stop_probability is None or any(a.sig is None or a.probability is None for a in q.arcs):raise ArithmeticError("actual epsilon eliminated suffix")
                            stop=self._op(stop,self._op(p,q.stop_probability,True))
                            for a in q.arcs:put((a.dest,a.sig,a.word,None),self._op(p,a.probability,True))
                        else:put(k,p)
                    J[i]=self._intern(R,stop,term,exact,unique=(serial,i))
                finally:T.close()
            return J[d.start]
        finally:H.close()
    def add(self,d,weight=1):
        self._check();t=_f(weight)
        if t<=0 or not getattr(d,"valid",False)or d.A is not self.A or self.editable and not getattr(d,"marks",False)or d.token in self.tokens:raise ValueError("actual new independent prior donor opportunity")
        n=len(self.nodes);held=self.H.n;serial=self.revision+1;L=self.L;exact=True
        try:
            for U in d.rows:
                for e in U:
                    L.charge()
                    try:
                        if self._prob(e)is None:exact=False
                    except Refused:exact=False
            # Auto optional exact epsilon elimination; no unsupported
            # claim of optimality. Prefer only if actual retained named
            # extent fits the direct row upper. Explicit elimination
            # available when measured product reuse warrants it.
            want=self.side=="identity"and not self.editable and exact and self.epsilon!="keep"
            if self.epsilon=="eliminate"and not want:raise Refused("actual exact identity epsilon route unavailable")
            used=False
            if want:
                try:
                    q=self._build(d,True,True,serial)
                    L.charge(len(d.rows)+d.arcs)
                    direct=sum(9+_limbs(F(not U))+sum(8+len(self._arc_key(d,e,0)[2])+(0 if e.sig is None else 2+len(e.sig[1]))+_limbs(self._prob(e))for e in U)for U in d.rows)
                    if self.epsilon=="auto"and self.H.n-held>direct:raise Refused("epsilon route named extent exceeds direct offer")
                    used=True
                except(Refused,MemoryError):
                    self._rollback(n,held);self.stats["epsilon_refused"]+=1
                    if self.epsilon=="eliminate":raise
            if not used:
                try:q=self._build(d,False,exact,serial)
                except Refused:
                    self._rollback(n,held)
                    if not exact:raise
                    # Exact comparison/coalescing may exceed limb cap.
                    # Retain complete distinct directed rows instead.
                    q=self._build(d,False,False,serial)
            w=(d.body,d.final,d.delimiter);r=Root(q,w,d.token,self.A.number(t),t)
            self.H.add(7+len(d.body)+_limbs(t));self.roots.append(r);self.tokens.add(d.token)
            self.stats["donors"]+=1;self.stats["input_states"]+=len(d.rows);self.stats["input_arcs"]+=d.arcs;self.stats["merged"]+=len(d.rows)-(len(self.nodes)-n);self.stats["epsilon"]+=int(used);self.revision=serial
            return r
        except BaseException:
            # Root append/tokens mutation can fail after partial
            # publication. Fail-stop in that case, otherwise rollback.
            if len(self.roots)>self.stats["donors"] or d.token in self.tokens:self.close()
            else:
                try:self._rollback(n,held)
                except BaseException:self.close()
            raise
    def root_masses(self):return _root_masses(self)
    def form_roots(self):
        if self.side!="form":raise ValueError("actual form original-word control roots")
        return _root_masses(self,form=True)
    def view(self,multipliers=()):
        return View(self,multipliers)
    def prior_counts(self,exposure):
        return _prior_counts(self,exposure)
    def receipt(self):
        self._check();return dict(self.stats,states=len(self.nodes),arcs=sum(len(n.arcs)for n in self.nodes),silent=sum(e.sig is None for n in self.nodes for e in n.arcs),roots=len(self.roots),named=self.H.n,scope="exact actual positive residual structural quotient; not minimum signed Hankel rank")

def _root_masses(P,form=False):
    """Returned actual aggregate roots caller-admitted."""
    P._check();A=P.A;R={}
    for r in P.roots:
        k=(r.state,r.word)if form else r.state
        R[k]=A.add(R.get(k,A.zero),r.weight);A.L.charge()
    return R

class View:
    """Actual fixed-topology positive finite physical ticket replacement.
    Old conditional arc masses multiplied by actual same-slot ratios.
    Root mass divides by the total weighted complete donor path once.
    Raw internal rows intentionally NOT locally normalized.
    """
    def __init__(self,P,multipliers):
        P._check();M=dict(multipliers)
        if M and not P.editable:raise ValueError("actual editable marked donor pool")
        M={k:_f(v)for k,v in M.items()}
        if any(v<=0 or type(k)is not tuple or len(k)!=2 for k,v in M.items()):raise ValueError("actual positive physical slot ratios")
        self.P=P;self.A=P.A;self.L=P.L;self.side=P.side;self.retain_original=P.retain_original;self.revision=P.revision;self.editable=P.editable;self.H=Arena(P.L);self.valid=False;self.nodes=[];self.roots=[];self.Z=[]
        A=P.A
        try:
            for n in P.nodes:
                T=[];z=n.stop;t=n.stop;self.H.add(5+len(n.arcs)*4)
                for e in n.arcs:
                    P.L.charge();p=A.mul(e.mass,A.number(M.get(e.slot,1)))
                    T.append(Edge(e.dest,e.sig,e.word,p,e.slot,None));z=A.add(z,A.mul(p,self.Z[e.dest]))
                    if self.side=="identity"and e.sig is None:t=A.add(t,A.mul(p,self.nodes[e.dest].tail))
                self.nodes.append(Node(tuple(T),n.stop,n.term,t));self.Z.append(z)
            for r in P.roots:
                z=self.Z[r.state]
                if not z[0]:raise Refused("actual positive relative donor normalizer unresolved")
                self.H.add(4);self.roots.append(Root(r.state,r.word,r.token,A.div(r.weight,z)if M else r.weight,r.ticket))
            self.changed=bool(M);self.valid=True
        except BaseException:self.close();raise
    def _check(self):
        if not self.valid or not self.P.valid or self.P.revision!=self.revision:raise ValueError("actual live same donor pool view")
    def close(self):self.valid=False;self.nodes.clear();self.roots.clear();self.Z.clear();self.H.close()
    def __enter__(self):self._check();return self
    def __exit__(self,*_):self.close()
    def root_masses(self):return _root_masses(self)
    def form_roots(self):
        if self.side!="form":raise ValueError("actual form roots")
        return _root_masses(self,form=True)
    def prior_counts(self,exposure):return _prior_counts(self,exposure)

def _prior_counts(P,exposure):
    """Positive expected physical mark counts with arbitrary ACTUAL
    aggregated NORMALIZED donor-root path-start exposures (never
    divided by relative normalizer beforehand). Shared exact suffix
    IDs may merge different donors only with identical marks; propagate
    root exposure once over the pooled graph. Caller owns result.
    """
    P._check()
    if not P.editable:raise ValueError("actual marked donor pool prior counts")
    A=P.A;L=P.L;H=Arena(L)
    try:
        H.add(len(P.nodes));S=[A.zero]*len(P.nodes);R={}
        roots={r.state for r in P.roots};H.add(len(roots))
        for j,w in exposure.items():
            if j not in roots:raise ValueError("actual donor-root exposure ID")
            w=A.bound(*w)
            if isinstance(P,View)and P.changed:
                w=A.div(w,P.Z[j])
            S[j]=A.add(S[j],w)
        for j in reversed(range(len(P.nodes))):
            if not S[j][1]:continue
            for e in P.nodes[j].arcs:
                L.charge();v=A.mul(S[j],e.mass);S[e.dest]=A.add(S[e.dest],v)
                a=A.mul(v,P.Z[e.dest])if isinstance(P,View)and P.changed else v
                if e.slot not in R:H.add(3);R[e.slot]=A.zero
                R[e.slot]=A.add(R[e.slot],a)
        return R
    finally:H.close()
