"""Portable finite typed binding controller for normalized first-cut roles.

Role signature is content/type dispatch, NOT variable address. Explicit
register slots hold actual opaque typed raw values. A hole may emit its actual original observed segment, draw
from prior role union, reuse one live typed register, or a learned
arbitrary positive WRL prior relation query with actual register
bindings; specialist unavailable folds to union. Fresh private-END
hazard uses actual full old raw symbol law. Original-only neutral role birth preserves raw form (no state-visible writes).
Finite controller and register state local to one generated span, never hidden post-cut state.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from causal_native_package import Reader,u,blob,finish,index
from subspan_role_program import Model as RoleModel

def nat(x):return type(x)is int and x>=0
def vec(X):return u(len(X))+b"".join(map(u,X))
def readvec(R):return tuple(R.uint()for _ in range(R.uint()))
def signature(s):
    if type(s)is not tuple or len(s)!=2 or not nat(s[0])or type(s[1])is not tuple or not s[1]or tuple(sorted(set(s[1])))!=s[1]or any(not nat(r)for r in s[1]):raise ValueError("actual typed content role signature")
    return s
def sigwire(s):return u(s[0])+vec(s[1])
def sigread(R):return signature((R.uint(),readvec(R)))

@dataclass(frozen=True)
class Action:
    next:int=0
    kind:int=0 # 0 no specialist; 1 reuse register; 2 relation op
    ref:int|None=None
    bindings:tuple=() # actual (WRL output port,register) inputs
    output:int=0 # actual WRL projected role-key output port
    writes:tuple=()
    clear:tuple=()
    tickets:tuple=(1,0,0,0) # union,specialist,fresh,original
    hazard:object=None # private END rational iff fresh ticket
    nonempty:bool=False
    def __post_init__(self):
        if not nat(self.next)or type(self.kind)is not int or self.kind not in(0,1,2)or (self.kind==0)!=(self.ref is None)or self.ref is not None and not nat(self.ref)or not nat(self.output):raise ValueError("actual finite role binding action")
        if type(self.bindings)is not tuple or tuple(sorted(self.bindings))!=self.bindings or len({x for x,y in self.bindings})!=len(self.bindings)or any(not nat(x)or not nat(y)for x,y in self.bindings)or self.kind!=2 and(self.bindings or self.output):raise ValueError("actual typed relation input binding")
        if any(type(X)is not tuple or tuple(sorted(set(X)))!=X or any(not nat(x)for x in X)for X in(self.writes,self.clear))or set(self.writes)&set(self.clear):raise ValueError("actual register write/clear ports")
        if type(self.tickets)is not tuple or len(self.tickets)!=4 or any(not nat(x)for x in self.tickets)or not sum(self.tickets)or not self.kind and self.tickets[1]or type(self.nonempty)is not bool:raise ValueError("actual proper role selection tickets")
        if self.tickets[2]:
            if type(self.hazard)is not int and not isinstance(self.hazard,F)or not 0<self.hazard<=1:raise ValueError("actual positive private fresh END hazard")
            object.__setattr__(self,"hazard",F(self.hazard))
        elif self.hazard is not None or self.nonempty:raise ValueError("inactive fresh branch has no physical hazard")
    @property
    def reads(self):
        return (self.ref,)if self.kind==1 and self.tickets[1] else tuple(sorted({r for p,r in self.bindings}))if self.kind==2 and self.tickets[1] else()
    def wire(self):
        z=u(self.next)+bytes((self.kind,))+(b""if not self.kind else u(self.ref))
        if self.kind==2:z+=u(self.output)+u(len(self.bindings))+b"".join(u(p)+u(r)for p,r in self.bindings)
        z+=vec(self.writes)+vec(self.clear)+b"".join(map(u,self.tickets))
        if self.tickets[2]:z+=u(self.hazard.numerator)+u(self.hazard.denominator)+bytes((self.nonempty,))
        return z
    @classmethod
    def read(cls,R):
        n,k=R.uint(),R.raw(1)[0];r=R.uint()if k else None;o=R.uint()if k==2 else 0;b=tuple((R.uint(),R.uint())for _ in range(R.uint()))if k==2 else();w,c=readvec(R),readvec(R);t=tuple(R.uint()for _ in range(4));h=None;e=False
        if t[2]:
            h=F(R.uint(),R.uint());q=R.raw(1)[0]
            if q not in(0,1):raise ValueError("actual fresh nonempty flag")
            e=bool(q)
        return cls(n,k,r,b,o,w,c,t,h,e)

@dataclass(frozen=True)
class Rule:
    sig:tuple
    action:Action
    def __post_init__(self):
        signature(self.sig)
        if not isinstance(self.action,Action):raise ValueError("actual role rule")
    def wire(self):return sigwire(self.sig)+self.action.wire()
    @classmethod
    def read(cls,R):return cls(sigread(R),Action.read(R))

@dataclass(frozen=True)
class Row:
    default:Action
    rules:tuple=()
    def __post_init__(self):
        if not isinstance(self.default,Action)or type(self.rules)is not tuple or any(not isinstance(r,Rule)for r in self.rules)or len({r.sig for r in self.rules})!=len(self.rules):raise ValueError("actual binding controller row")
    def wire(self):return self.default.wire()+u(len(self.rules))+b"".join(r.wire()for r in self.rules)
    @classmethod
    def read(cls,R):return cls(Action.read(R),tuple(Rule.read(R)for _ in range(R.uint())))

@dataclass(frozen=True)
class Policy:
    types:tuple # fixed register namespaces, raw payload opaque bytes or None
    rows:tuple
    start:int=0
    def __post_init__(self):
        if type(self.types)is not tuple or any(not nat(x)for x in self.types)or type(self.rows)is not tuple or not self.rows or any(not isinstance(r,Row)for r in self.rows):raise ValueError("actual finite typed binding controller")
        index(self.start,len(self.rows))
        for r in self.rows:
            for a in(r.default,*(x.action for x in r.rules)):
                index(a.next,len(self.rows))
                for j in a.reads+a.writes+a.clear:index(j,len(self.types))
                if a.kind==1:index(a.ref,len(self.types))
    @classmethod
    def neutral(cls,action=Action()):return cls((),(Row(action),))
    def select(self,q,sig):
        r=self.rows[index(q,len(self.rows))]
        for x in r.rules:
            if x.sig==sig:return x.action
        return r.default
    def slot(self,q,sig):
        r=self.rows[index(q,len(self.rows))]
        for j,x in enumerate(r.rules):
            if x.sig==sig:return q,j
        return q,-1
    def advance(self,regs,a,sig,key):
        if len(regs)!=len(self.types)or type(key)is not bytes:raise ValueError("actual local bound identity")
        R=list(regs)
        for j in a.clear:R[j]=None
        for j in a.writes:R[j]=key if self.types[j]==sig[0]else None
        return a.next,tuple(R)
    def wire(self):return b"RBP3"+vec(self.types)+u(self.start)+u(len(self.rows))+b"".join(r.wire()for r in self.rows)
    @classmethod
    def read(cls,w):
        R=Reader(w)
        if R.raw(4)!=b"RBP3":raise ValueError("actual local role binding policy")
        T,q=readvec(R),R.uint();P=cls(T,tuple(Row.read(R)for _ in range(R.uint())),q);finish(R,P.wire());return P

@dataclass(frozen=True)
class Route:
    signatures:tuple # arbitrary ordered actual role occurrence ports
    ordered:bool=True
    def __post_init__(self):
        if type(self.signatures)is not tuple or type(self.ordered)is not bool:raise ValueError("actual event-owned relation route")
        for s in self.signatures:signature(s)
    @property
    def types(self):return tuple(s[0]for s in self.signatures)
    def wire(self):return bytes((self.ordered,))+u(len(self.signatures))+b"".join(sigwire(s)for s in self.signatures)
    @classmethod
    def read(cls,R):
        q=R.raw(1)[0]
        if q not in(0,1):raise ValueError("actual occurrence order flag")
        return cls(tuple(sigread(R)for _ in range(R.uint())),bool(q))

@dataclass(frozen=True)
class Model:
    """Contextual complete role component plus ACTUAL old descriptor.
    Old expert decoder/STOP-floor proof belongs to owner. A finite
    authenticated target ledger alone is not a proof of proper future
    old law. Engine requires explicit complete owner contract.
    """
    old:bytes
    cuts:tuple # actual sorted (delimiter ID,nonempty raw bytes)
    stop_floor:F # verified old conditional STOP floor for source
    role:object # actual SRP latent path writer or paid PointBank
    policy:Policy
    rate:F
    mode:int=0 # bound, same-provider independent, original form
    literal_roles:bool=False
    fields:tuple=()
    routes:tuple=()
    program:object=None # actual optional WRL physical relation bank
    residual:object=None # actual paid two-sided observed context operation
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or type(self.cuts)is not tuple or tuple(sorted(self.cuts))!=self.cuts or len({j for j,w in self.cuts})!=len(self.cuts)or any(not nat(j)or not j or type(w)is not bytes or not w for j,w in self.cuts):raise ValueError("actual old descriptor and delimiter provider")
        if not isinstance(self.role,RoleModel):
            from point_role_writer import PointBank
            if not isinstance(self.role,PointBank)or self.literal_roles or self.fields or self.residual is not None:raise ValueError("actual point writer owns literal role semantics")
        if type(self.stop_floor)is not int and not isinstance(self.stop_floor,F)or not 0<self.stop_floor<=1 or type(self.rate)is not int and not isinstance(self.rate,F)or not 0<self.rate<1:raise ValueError("actual certified old STOP floor and strict reserve")
        if type(self.fields)is not tuple or len(self.fields)+(2 if self.residual is not None else 0)!=self.role.context or len(set(self.fields))!=len(self.fields)or any(type(x)is not int or x not in(0,1,2)for x in self.fields):raise ValueError("actual declared completed source context")
        if not isinstance(self.policy,Policy)or type(self.mode)is not int or self.mode not in(0,1,2)or type(self.literal_roles)is not bool or type(self.routes)is not tuple or any(not isinstance(r,Route)for r in self.routes)or bool(self.routes)!=(self.program is not None):raise ValueError("actual normalized binding role architecture")
        if self.residual is not None:
            from residual_context_automata import ContextCode
            if not isinstance(self.residual,ContextCode)or self.residual.left.alphabet<256:raise ValueError("actual paid raw residual context")
        if self.program is not None:
            from persistent_incidence_memory import Spec
            from weighted_relational_program import Program as WRL
            if not isinstance(self.program,WRL)or self.program.spec!=Spec(tuple(r.types for r in self.routes)):raise ValueError("actual typed relation bank")
        object.__setattr__(self,"rate",F(self.rate));object.__setattr__(self,"stop_floor",F(self.stop_floor))
        for r in self.routes:
            for s in r.signatures:
                if any(j>=self.role.types for j in s[1]):raise ValueError("actual existing content role label")
        for r in self.policy.rows:
            for x in r.rules:
                if any(j>=self.role.types for j in x.sig[1]):raise ValueError("actual existing binding dispatch label")
            for a in(r.default,*(x.action for x in r.rules)):
                if a.kind!=2:continue
                if self.program is None:raise ValueError("actual relation specialist unavailable")
                S=self.program.operations[index(a.ref,len(self.program.operations))].signature;index(a.output,len(S))
                for p,j in a.bindings:
                    if S[index(p,len(S))]!=self.policy.types[index(j,len(self.policy.types))]:raise ValueError("actual typed relation bound register")
    def wire(self):
        z=b"CBL3"+blob(self.old)+u(len(self.cuts))+b"".join(u(j)+blob(w)for j,w in self.cuts)+u(self.stop_floor.numerator)+u(self.stop_floor.denominator)+blob(self.role.wire())+blob(self.policy.wire())+bytes((self.mode,self.literal_roles))+u(self.rate.numerator)+u(self.rate.denominator)+vec(self.fields)+bytes((self.residual is not None,))+(b""if self.residual is None else blob(self.residual.wire()))+u(len(self.routes))
        if self.routes:z+=b"".join(r.wire()for r in self.routes)+blob(self.program.wire())
        return z
    @classmethod
    def read(cls,w,*,verify_old=None):
        R=Reader(w)
        if R.raw(4)!=b"CBL3":raise ValueError("actual CBL3 normalized binding law")
        b=R.blob();cuts=tuple((R.uint(),R.blob())for _ in range(R.uint()));floor=F(R.uint(),R.uint());z=R.blob()
        if z[:4]==b"PRW1":
            from point_role_writer import PointBank
            a=PointBank.read(z)
        else:a=RoleModel.read(z)
        P=Policy.read(R.blob());m,k=R.raw(2)
        if k not in(0,1):raise ValueError("actual literal role emission flag")
        q=F(R.uint(),R.uint());f=readvec(R);v=R.raw(1)[0];C=None
        if v not in(0,1):raise ValueError("actual residual context flag")
        if v:
            from residual_context_automata import ContextCode
            C=ContextCode.read(R.blob())
        D=tuple(Route.read(R)for _ in range(R.uint()));W=None
        if D:
            from persistent_incidence_memory import Spec
            from weighted_relational_program import Program as WRL
            W=WRL.read(R.blob(),Spec(tuple(r.types for r in D)))
        M=cls(b,cuts,floor,a,P,q,m,bool(k),f,D,W,C);finish(R,M.wire())
        if verify_old is not None and verify_old(M.old,M.cuts,M.stop_floor)is not True:raise ValueError("actual old decoder/certified STOP floor mismatch")
        return M
    def context(self,E):return tuple((E.ordinal,int(E.final),E.delimiter)[i]for i in self.fields)+((0,0)if self.residual is not None else())
    def role_token(self):return (self.role.wire(),None if self.residual is None else self.residual.wire(),self.literal_roles,self.fields)
    def edge_role(self,E,ctx,L):
        if self.residual is None:return self.role
        from residual_context_automata import contextual_role
        return contextual_role(self.role,ctx,E.body,L)
    def delimiters(self):return self.cuts
