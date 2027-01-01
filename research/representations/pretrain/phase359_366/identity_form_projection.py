"""Exact role-conditioned identity/form projection of actual code paths.

Consumes independently compiled SRP1 Profile and its actual positive
physical edge/ticket polynomials. One identity hole is one selected
nonoverlapping physical atom occurrence; several role labels may alias
that SAME hole. Form = ordered typed role-set signature and residual
raw byte gaps. Render interleaves actual atom values and exact gaps.

Exclusive projection emits every selected role occurrence, summing all
silent descriptor paths. Witness selection additionally permits explicit
skip/select and acceptance in arbitrary finite owner-provided selector;
its normalized law is size-biased by actual number/weight of selected
tuples, NOT per-parse uniform selection. Exact targeted numerator and
complete projected support under owner caps, no complete parse enumeration.
All polynomial coefficients positive. No source IO/target role labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from soft_atom_code import Bank,Occurrence
from subspan_role_polynomial import Profile,Poly,ratio,ratio_bounds,ZERO,ONE

def roles(x,*,empty=False):
    if type(x)is not tuple or not empty and not x or x!=tuple(sorted(set(x)))or any(type(r)is not int or r<0 for r in x):raise ValueError("actual canonical role label set")
    return x

@dataclass(frozen=True,order=True)
class Hole:
    occurrence:int # physical atom edge of actual Chart
    roles:tuple # several role labels alias this ONE raw hole
    def __post_init__(self):
        if type(self.occurrence)is not int or self.occurrence<0:raise ValueError("actual physical identity occurrence")
        roles(self.roles)

@dataclass(frozen=True)
class Form:
    signature:tuple # ordered (actual namespace,role label set) per hole
    gaps:tuple # one more raw residual block than holes, possibly empty
    def __post_init__(self):
        if type(self.signature)is not tuple or type(self.gaps)is not tuple or len(self.gaps)!=len(self.signature)+1 or any(type(x)is not bytes for x in self.gaps):raise ValueError("actual lossless residual form")
        for ns,r in self.signature:hash(ns);roles(r)
    @property
    def arity(self):return len(self.signature)
    @property
    def shape(self):return self.signature
    def render(self,bank,identities,*,max_output=None):
        """Actual raw output capture; no atom substitutes its entire
        donor form, and aliased roles do not duplicate one hole."""
        if not isinstance(bank,Bank)or not bank.valid:raise ValueError("actual same typed atom dictionary")
        A=tuple(identities)
        if len(A)!=self.arity:raise ValueError("actual complete identity hole arity")
        n=sum(map(len,self.gaps))
        for i,j in enumerate(A):
            if type(j)is not int or not 0<=j<len(bank.atoms)or bank.atoms[j][0]!=self.signature[i][0]:raise ValueError("actual matching typed identity/form hole")
            n+=len(bank.atoms[j][1])
        if max_output is not None and (type(max_output)is not int or max_output<0 or n>max_output):raise Refused("actual rendered form output cap")
        L=bank.L;H=Arena(L)
        try:
            H.add(n+2*len(A)+1);L.charge(n+len(A)+1);Q=[self.gaps[0]]
            for i,j in enumerate(A):Q.extend((bank.atoms[j][1],self.gaps[i+1]))
            return b"".join(Q)
        finally:H.close()
    def renderer(self,variables=None):
        """Existing arbitrary anchored Render operation, no new code
        format. Caller actual typed binding may explicitly tie holes."""
        from causal_join_emitter import Render
        V=tuple(range(self.arity))if variables is None else tuple(variables)
        if len(V)!=self.arity:raise ValueError("actual renderer hole interface")
        return Render(V,self.gaps)
    def role_ports(self):
        """Exact role to ordered physical hole indices; aliases
        across roles share one actual hole identity."""
        D={}
        for i,(ns,R) in enumerate(self.signature):
            for r in R:D[r]=D.get(r,())+(i,)
        return D

@dataclass(frozen=True)
class Factor:
    slot:object
    holes:tuple
    identities:tuple
    form:Form

@dataclass(frozen=True)
class Choice:
    state:int
    roles:tuple # empty = silent residual, nonempty = selected atom
    ticket:F=F(1)
    def __post_init__(self):
        if type(self.state)is not int or self.state<0 or type(self.ticket)is not int and not isinstance(self.ticket,F)or self.ticket<=0:raise ValueError("actual positive selector action")
        roles(self.roles,empty=True);object.__setattr__(self,"ticket",F(self.ticket))

@dataclass(frozen=True)
class Projection:
    """All nonempty actual emitted role sets selected; exactly one
    selector path per actual role parse, total original partition."""
    states=1;start=0;denominator=1;terminal=(F(1),);token=("all-role-projection",)
    def actions(self,z,e,R,X):return (Choice(0,R if e is not None else()),)

@dataclass(frozen=True)
class Required:
    """Actual ordered hole-role interface from a decoded operation
    schema, arbitrary arity incl zero. Each path has skip choice,
    and if compatible one choice of next required role-set; accept
    exactly all required holes. Deliberate expected-count witness
    law, not per-code-path uniform selection. No additional weights."""
    required:tuple
    def __post_init__(self):object.__setattr__(self,"required",tuple(roles(r)for r in self.required))
    @property
    def states(self):return len(self.required)+1
    start=0;denominator=1
    @property
    def terminal(self):return (F(0),)*len(self.required)+(F(1),)
    @property
    def token(self):return "required-role-witness",self.required
    def actions(self,z,e,R,X):
        if e is not None and z<len(self.required)and set(self.required[z])<=set(R):
            return Choice(z,()),Choice(z+1,self.required[z])
        return (Choice(z,()),)

@dataclass(frozen=True)
class Selector:
    """General finite positive actual owner selection transducer.
    actions(state, physical occurrence or None, available roles,
    actual structural feature tuple) -> finite Choice iterable.
    denominator is a positive common multiple of actual action
    ticket denominators; validated each use. Owner actual code and
    resource price external; no invented prior/portable claim here.
    """
    states:int
    start:int
    terminal:tuple
    denominator:int
    actions:object
    token:object
    owner_certified:bool=False
    def __post_init__(self):
        if self.owner_certified is not True or self.token is None or type(self.states)is not int or self.states<1 or type(self.start)is not int or not 0<=self.start<self.states or type(self.terminal)is not tuple or len(self.terminal)!=self.states or any(type(x)is not int and not isinstance(x,F)or x<0 for x in self.terminal)or type(self.denominator)is not int or self.denominator<1 or not callable(self.actions):raise ValueError("actual complete finite owner selection program")
        object.__setattr__(self,"terminal",tuple(F(x)for x in self.terminal))

class FactorTable:
    def __init__(self,P,rows,H):
        self.P=P;self.rows=tuple(rows);self.Z=P.Z;self.H=H;self.valid=True
    def close(self):
        if self.valid:self.valid=False;self.rows=();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def probabilities(self,t=F(1)):
        if not self.valid:raise ValueError("actual live complete form table")
        self.P.check()
        if not self.Z:return
        for x,m in self.rows:yield x,ratio(m,self.Z,self.P.I,t)
    def weights(self,t=F(1)):
        """Unnormalized per-donor witness measure relative to BASE
        role code posterior. Global donor mixture can normalize after
        aggregation (QRF1), unlike per-donor normalized probabilities."""
        if not self.valid:raise ValueError("actual live complete form table")
        self.P.check()
        for x,m in self.rows:yield x,ratio(m,self.P.base_Z,self.P.I,t)

class Projector:
    """Same actual positive role profile, finite selector, exact
    common polynomial normalization. A fixed rational selector
    ticket denominator is lifted by raw-byte gauge D^length; terminal
    rational weight lifted once. This is a conditional observed-input
    factor, not a raw generative law until proper outer rendering."""
    def __init__(self,P,S,*,owner_certified=False):
        if owner_certified is not True or not isinstance(P,Profile)or not isinstance(S,(Projection,Required,Selector)):raise ValueError("actual complete role-conditioned form projection")
        P.check();self.P=P;self.S=S;self.C=P.C;self.I=P.I;self.A=P.P;self.L=P.C.L;self.H=Arena(self.L);self.valid=False;self.Z=self.base_Z=ZERO;self.contract=(P.C,P.M,P.context,P.mark,P.Z,S.token,S.states,S.start,S.denominator,tuple(S.terminal))
        try:
            if isinstance(S,Required)and any(any(r>=P.M.types for r in R)for R in S.required):raise ValueError("actual existing role labels")
            self.H.add(self.C.n+1+S.states);self.power=[1]*(self.C.n+1)
            for i in range(1,self.C.n+1):self.power[i]=self.I.mul(self.power[i-1],S.denominator)
            d=1
            for q in S.terminal:d=self.I.mul(d//gcd(d,q.denominator),q.denominator)
            self.terminal=tuple(self.I.mul(q.numerator,d//q.denominator)for q in S.terminal)
            self.base_Z=self.A.scale(P.Z,self.I.mul(self.power[-1],d),0,False)
            self.Z=self.base_Z if type(S)is Projection else self._contract(None)
            # Actual QRF1 single required role0 under neutral model:
            # expected number of atom occurrences numerator.
            if P.fast and type(S)is Required and S.required==((0,),):
                z=ZERO
                for q in P.M0.values():z=self.A.add(z,q)
                if z!=self.Z:raise ArithmeticError("actual one-hole witness normalizer parity")
            self.H.add(len(self.Z)+len(self.base_Z));self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.power=();self.terminal=();self.Z=self.base_Z=ZERO;self.H.close();self.P=self.C=self.S=self.I=self.A=None;self.contract=()
    def check(self):
        if not self.valid:raise ValueError("actual live role form projection")
        self.P.check();P=self.P;S=self.S
        if self.contract!=(P.C,P.M,P.context,P.mark,P.Z,S.token,S.states,S.start,S.denominator,tuple(S.terminal)):raise ValueError("actual same immutable role/selector law")
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    @property
    def available(self):self.check();return bool(self.Z)
    def _base(self,i,q):
        P=self.P;C=self.C;M=P.M
        if not P.fast:yield from P._edges(i,q);return
        if q:raise ArithmeticError("actual neutral role state")
        a=M.rows[0].default;slot=(0,-1)
        for j in range(i+1,C.n+1):
            C.L.charge();yield j,0,1,C._literal_shift(j-i),M.features(C,i,j,None,P.context),a,slot,None,None
        for e in C.start[i]:
            C.L.charge();yield e.end,0,1,e.shift,M.features(C,i,e.end,e.atom,P.context),a,slot,e.atom,e.id
    def _edges(self,i,q,z):
        S=self.S;C=self.C;I=self.I;P=self.P
        for j,b,w,shift,X,action,slot,atom,occ in self._base(i,q):
            e=None if occ is None else C.edges[occ];R=action.roles if e is not None else()
            for a in S.actions(z,e,R,X):
                self.L.charge()
                if not isinstance(a,Choice)or not 0<=a.state<S.states or any(r not in R for r in a.roles)or e is None and a.roles or S.denominator%a.ticket.denominator:raise ValueError("actual finite selector action/role/gauge")
                t=self.power[j-i]//a.ticket.denominator;v=I.mul(w,I.mul(t,a.ticket.numerator));h=Hole(e.id,a.roles)if a.roles else None
                yield j,b,a.state,v,shift,slot==P.mark,h
    def _put(self,D,k,p,H,cells):
        if not p:return
        o=D.get(k,ZERO);z=self.A.add(o,p);H.add(len(z)-len(o)+(0 if o else cells));D[k]=z
    def _contract(self,required):
        """Targeted exact selected identity tuple polynomial (not
        inclusive conjunction that also permits extra selected holes).
        General state-only partition when required=None."""
        H=Arena(self.L);A=self.A;n=self.C.n;cells=4
        try:
            H.add(n+1);D=[{}for _ in range(n+1)];self._put(D[0],(0,self.S.start,0),ONE,H,cells)
            for i in range(n):
                for (q,z,k),p in D[i].items():
                    for j,b,s,w,shift,mark,h in self._edges(i,q,z):
                        a=k
                        if required is not None and h is not None:
                            if k==len(required)or h!=required[k]:continue
                            a+=1
                        self._put(D[j],(b,s,a),A.scale(p,w,shift,mark),H,cells)
                H.drop(sum(cells+len(p)for p in D[i].values()));D[i].clear()
            r=ZERO
            for (q,z,k),p in D[-1].items():
                if (required is None or k==len(required))and self.terminal[z]:r=A.add(r,A.scale(p,self.terminal[z],0,False))
            return r
        finally:H.close()
    def _required(self,holes):
        Q=tuple(holes);p=0
        for h in Q:
            if not isinstance(h,Hole)or h.occurrence>=len(self.C.edges)or any(r>=self.P.M.types for r in h.roles):raise ValueError("actual selected role occurrence tuple")
            e=self.C.edges[h.occurrence]
            if e.start<p:return None
            p=e.end
        return Q
    def factor_poly(self,holes):
        self.check();Q=self._required(holes)
        return ZERO if Q is None else self._contract(Q)
    def selection_mass(self,t=F(1)):
        self.check();return ratio(self.Z,self.base_Z,self.I,t)
    def witness_weight(self,holes,t=F(1)):
        self.check();return ratio(self.factor_poly(holes),self.base_Z,self.I,t)
    def probability(self,holes,t=F(1)):
        self.check()
        if not self.Z:raise Refused("actual inactive role/form selection")
        return ratio(self.factor_poly(holes),self.Z,self.I,t)
    def bounds(self,holes,interval=None):
        self.check()
        if not self.Z:raise Refused("actual inactive role/form selection")
        return ratio_bounds(self.factor_poly(holes),self.Z,self.I,interval)
    def factor(self,holes):
        self.check();Q=self._required(holes)
        if Q is None:raise ValueError("actual disjoint identity holes")
        C=self.C;p=0;G=[];S=[];I=[]
        for h in Q:
            e=C.edges[h.occurrence];G.append(C.raw[p:e.start]);S.append((C.ns,h.roles));I.append(e.atom);p=e.end
        G.append(C.raw[p:]);F0=Form(tuple(S),tuple(G))
        if F0.render(C.bank,I)!=C.raw:raise ArithmeticError("actual lossless identity/form factor")
        return Factor(C.slot,Q,tuple(I),F0)
    def collect(self):
        """Complete projected factor support, merging all silent path
        ambiguity. Sparse prefix-output DP can genuinely explode in
        number of distinct identity sequences; exact targeted mass
        fallback/refusal, never normalize a partial factor table."""
        self.check();A=self.A;L=self.L;n=self.C.n;H=Arena(L);R=Arena(L);rows=[]
        def cells(k):return 3+len(k[-1])
        try:
            R.add(n+1);D=[{}for _ in range(n+1)];k=(0,self.S.start,());self._put(D[0],k,ONE,R,cells(k))
            for i in range(n):
                for (q,z,F0),p in D[i].items():
                    for j,b,s,w,shift,mark,h in self._edges(i,q,z):
                        k=(b,s,F0 if h is None else F0+(h,));self._put(D[j],k,A.scale(p,w,shift,mark),R,cells(k))
                R.drop(sum(cells(k)+len(p)for k,p in D[i].items()));D[i].clear()
            Q={}
            for (q,z,F0),p in D[-1].items():
                if self.terminal[z]:self._put(Q,F0,A.scale(p,self.terminal[z],0,False),R,1+len(F0))
            total=ZERO
            for holes,p in Q.items():
                z=A.add(total,p);R.add(len(z)-len(total));total=z;x=self.factor(holes);H.add(4+3*len(holes)+sum(1+len(w)for w in x.form.gaps)+len(p));rows.append((x,p));L.charge()
            if total!=self.Z:raise ArithmeticError("actual complete projected factor mass parity")
            T=FactorTable(self,rows,H);H=None;return T
        finally:
            R.close()
            if H is not None:H.close()
    def receipt(self):
        self.check();return dict(available=bool(self.Z),source_bytes=self.C.n,role_states=len(self.P.M.rows),selector_states=self.S.states,degree=max(0,len(self.Z)-1),named=self.L.receipt(),scope="complete conditional form projection/actual selected witness normalization, not semantic or raw query law")

