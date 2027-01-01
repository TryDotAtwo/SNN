"""Actual RGP1 graph-event fork, exact proper byte+STOP causal law.

A public write invocation AFTER observation may open one physical
latent branch lifetime (arbitrary finite alternative templates).
All branch graph/address images then evolve on the SAME observed
bytes/ordinary writes, until exact store equality or declared public
reset. No newly opened fork while one remains live. This is a semantic
one-outstanding resource restriction, not a beam approximation.
A branch may affect arbitrarily many later normalized symbol reads;
its posterior is updated once per actual observed symbol. Detached
uses exactly the same shadow graph states but the original ticket row
on every cut. It is a separate decoded law, not an inferred posterior.

Full-string termination follows from decoded old PPM geometric STOP
floor and strict finite gate bank; no assumed latent STOP property.
Source collector uses already verified old target intervals only,
never reruns PPM or uses point midpoints as posterior. No raw IO.
"""
from dataclasses import dataclass
from math import gcd
from hashlib import sha256
from fractions import Fraction as F
from causal_native_package import u,blob,Reader as Code,finish,index
from raw_graph_language import Model as Base,Direct,Clock,STOP,LABEL,base_jml
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from streaming_fork_lifetimes import Birth,Read,Retire,Fold,ExactFilter,relative
from bayesian_marked_forest import guard,pbytes
from phase194_joint_local import read_jml
from jmr_online import PPMConfig

@dataclass(frozen=True)
class Rule:
    write:int
    alternatives:tuple # ordered actual nonbaseline templates
    tickets:tuple # baseline first, then ordered alternatives
    def __post_init__(self):
        if type(self.write)is not int or self.write<0 or type(self.alternatives)is not tuple or not self.alternatives or tuple(sorted(set(self.alternatives)))!=self.alternatives or any(type(i)is not int or i<0 for i in self.alternatives):raise ValueError("actual finite alternative write templates")
        if type(self.tickets)is not tuple or len(self.tickets)!=len(self.alternatives)+1 or any(type(n)is not int or n<=0 for n in self.tickets)or gcd(*self.tickets)!=1:raise ValueError("actual primitive positive branch tickets")
    @property
    def prior(self):
        n=sum(self.tickets);return tuple(F(x,n)for x in self.tickets)
    def wire(self):return u(self.write)+u(len(self.alternatives))+b"".join(map(u,self.alternatives))+b"".join(map(u,self.tickets))
    @classmethod
    def read(cls,R):
        j,n=R.uint(),R.uint();return cls(j,tuple(R.uint()for _ in range(n)),tuple(R.uint()for _ in range(n+1)))

def stop_floor(B):
    p,g,_=read_jml(base_jml(B.old));P=PPMConfig.read(p)
    if B.old.startswith(b"JML1"):m=F(*g)
    else:
        from causal_evidence_training import FixedModel
        m=max(F(x)for x in FixedModel.read(B.old).rates)
    if not 0<=m<1 or any(not b for a,b in P.length):raise ValueError("actual old positive geometric law and strict local gates")
    return (1-B.rate)*(1-m)*min(F(a,a+b)for a,b in P.length)

class Model:
    def __init__(self,base,rules,detached=False):
        if not isinstance(base,Base)or type(detached)is not bool:raise ValueError("actual RGP1 base and proper fork policy")
        R=tuple(rules)
        if not R or any(not isinstance(r,Rule)for r in R)or tuple(r.write for r in R)!=tuple(sorted({r.write for r in R})):raise ValueError("actual one ordered fork rule per write route")
        for r in R:
            w=base.writes[index(r.write,len(base.writes))];P=base.program
            if w.template in r.alternatives:raise ValueError("actual distinct baseline/alternative templates")
            T=P.templates[w.template]
            if any(P.templates[index(a,len(P.templates))].arg_types!=T.arg_types for a in r.alternatives):raise ValueError("actual same typed invocation arguments")
        self.base=base;self.rules=R;self.detached=detached;self.old=base.old
        self.by_write={r.write:i+1 for i,r in enumerate(R)}
        self.stop_floor=stop_floor(base)
    @property
    def rows(self):return ((F(1),),)+tuple(r.prior for r in self.rules)
    @property
    def row_sizes(self):return (1,)+tuple(len(r.tickets)for r in self.rules)
    def wire(self):
        return b"RGF1"+blob(self.base.wire())+bytes((int(self.detached),))+u(len(self.rules))+b"".join(r.wire()for r in self.rules)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RGF1":raise ValueError("actual recurrent fork CP")
        B=Base.read(R.blob());t=R.raw(1)[0]
        if t>1:raise ValueError("actual explicit persistent/detached law")
        M=cls(B,tuple(Rule.read(R)for _ in range(R.uint())),bool(t));finish(R,M.wire());return M
    def token(self):return sha256(self.wire()).digest()
    def minimum_bytes(self):
        # Positive primitive ticket integers each take >=1 byte.
        return len(self.wire())-sum(len(u(x))-1 for r in self.rules for x in r.tickets)

class Engine:
    """Exact graph/control state. Source-only interval mode retains no
    fictional point posterior; use causal Fold instead. Runtime mode
    uses exact old target probability (or same full old simplex).
    All public prepare/target queries precede post-observation writes.
    Caller owns one independently advancing actual old observer.
    Any mutation/resource failure poisons this engine, never selects
    an unauthorized branch or resets hidden state to pass a cap.
    """
    def __init__(self,M,L,*,source=False):
        if not isinstance(M,Model)or type(source)is not bool:raise ValueError("actual decoded fork model")
        self.M=M;self.B=M.base;self.L=L;self.source=source;self.G=[];self.A=Arena(L);self.posterior_hold=Arena(L)
        self.clock=None;self.V=None;self.T=None;self.owner=0;self.row=0;self.next_owner=1;self.F=None;self.poison=False;self.closed=False
        self.events=self.writes=self.resets=self.births=self.merges=self.max_branches=0
        try:self.clock=Clock(self.B,L);self.G.append(Direct(self.B,L))
        except BaseException:self.close();raise
    def ready(self):
        if self.poison or self.closed:raise Refused("actual failed/closed fork transaction")
        self.L.charge(0)
    def prepare(self):
        self.ready()
        if self.V is not None:return self.V
        X=self.clock.features();A=Arena(self.L)
        try:
            A.add(sum(1+(0 if x is None else len(x))for x in X)+len(X))
            R=tuple(r for r in self.B.reads if r.phases>>self.clock.phase&1);T=[]
            for G in self.G:
                q=G.query(X,R);A.add(1+3*len(q.parts)+q.owned);T.append(q)
            self.A.close();self.A=A;self.V=X;self.T=tuple(T);return X
        except BaseException:A.close();raise
    def counts(self,y):
        if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual raw byte or STOP")
        self.prepare()
        return tuple((T.hit(y),T.total)for T in self.T)
    def record(self,y,old):
        Q=self.counts(y);D=max(w for h,w in Q)
        return Read(self.owner,D,self.B.rate,tuple(old),Q)
    def prior(self):
        self.ready()
        if self.source:raise ValueError("directed source fold is not exact runtime posterior")
        return self.M.rows[self.row]if self.F is None or self.M.detached else self.F.p
    def probability(self,y,old):
        if not isinstance(old,F)and type(old)is not int:raise ValueError("actual exact positive old target")
        p=F(old);e=self.record(y,(p,p));Q=relative(e.denominator,e.alpha,e.old,e.counts,self.L,owner_certified=True)
        w=self.prior();z=sum(a*q[0]for a,q in zip(w,Q))*p;guard(self.L,z)
        if not 0<z<=1:raise ArithmeticError("actual normalized positive symbol law")
        return z
    def law(self,old):
        B=tuple(old)
        if len(B)!=STOP+1 or any(not isinstance(x,F)and type(x)is not int for x in B)or min(B)<=0 or sum(B)!=1:raise ValueError("actual complete exact old simplex")
        Q=tuple(self.probability(y,p)for y,p in enumerate(B))
        if sum(Q)!=1:raise ArithmeticError("actual full graph mixture normalization")
        return Q
    def _events(self,y,A):
        X=self.V;phase=self.clock.phase;E=[]
        for j,w in enumerate(self.B.writes):
            if not w.phases>>phase&1:continue
            Z=[];ok=True
            for i in w.refs:
                self.L.charge()
                if i&1:Z.append((i//2,LABEL[y]))
                elif X[i//2] is None:ok=False;break
                else:Z.append((self.B.features[i//2].namespace,X[i//2]))
            if ok:A.add(2+sum(2+len(z)for t,z in Z));E.append((j,tuple(Z)))
        return E
    def _invoke(self,G,j,keys,t):
        # Scoped capability of the private shadow, never changes shared
        # decoded Program/Base, and later calls restore actual route.
        R=G.K.routes;G.K.routes=R[:j]+(t,)+R[j+1:]
        try:G.consume_keys(j,keys)
        finally:G.K.routes=R
    def _open(self,row,j,keys):
        R=self.M.rules[row-1];G=self.G[0];A=Arena(self.L);Q=[]
        try:
            # The image is actual complete graph+live keys+fresh IDs.
            # Pre-admit coexistence of named logical image and clones.
            A.add(G.S.A.n);I=G.image()
            A.add(I.graph.cells+sum(2+len(k[1])for k,h in I.keys))
            for t in R.alternatives:
                q=Direct(self.B,self.L,I)
                try:Q.append(q);self._invoke(q,j,keys,t)
                except BaseException:
                    if q not in Q:q.close()
                    raise
            G.consume_keys(j,keys)
            # All same-prefix shadow writes complete before latent birth.
            self.G=[G]+Q;Q=[];self.row=row;self.owner=self.next_owner;self.next_owner+=1
            self.births+=1;self.max_branches=max(self.max_branches,len(self.G))
            if not self.source and not self.M.detached:
                self.F=ExactFilter(self.owner,R.prior,self.L)
                self.posterior_hold.add(sum(pbytes((p,p))for p in self.F.p))
            return Birth(self.owner,row,len(self.G))
        finally:
            for q in Q:q.close()
            A.close()
    def _same(self):
        A=self.G[0].S.D
        for q in self.G[1:]:
            B=q.S.D
            if len(A)!=len(B):return False
            self.L.charge(len(A)+1)
            if A!=B:return False
        return True
    def _retire(self):
        e=Retire(self.owner)
        for G in self.G[1:]:G.close()
        self.G=self.G[:1];self.owner=0;self.row=0;self.F=None;self.posterior_hold.close()
        return e
    def _advance(self,y):
        A=Arena(self.L);out=[]
        try:
            E=self._events(y,A)
            self.T=None
            for j,Z in E:
                r=self.M.by_write.get(j,0)
                if not self.row and r:out.append(self._open(r,j,Z))
                else:
                    for G in self.G:G.consume_keys(j,Z)
            reset=self.clock.commit(y)
            if self.row and (reset or (E and self._same())):
                if not reset:self.merges+=1
                out.append(self._retire())
            if reset:
                self.G[0].close();self.G=[];self.G.append(Direct(self.B,self.L));self.resets+=1
            self.events+=1;self.writes+=len(E);self.V=None;self.A.close();self.ready()
            return tuple(out)
        finally:A.close()
    def commit(self,y,old):
        """Exact runtime. Returns actual pre-observation probability.
        Old observer must separately commit actual symbol exactly once.
        """
        if self.source:raise ValueError("source-only engine uses observed directed step")
        if not isinstance(old,F)and type(old)is not int:raise ValueError("actual exact positive old target")
        p=F(old);e=self.record(y,(p,p));Q=relative(e.denominator,e.alpha,e.old,e.counts,self.L,owner_certified=True)
        w=self.prior();mass=sum(a*q[0]for a,q in zip(w,Q))*p;guard(self.L,mass)
        if not 0<mass<=1:raise ArithmeticError("actual normalized positive symbol law")
        T=self.F.stage(e)if self.F is not None else None
        try:
            if T is not None:
                n=sum(pbytes((p,p))for p in T.posterior);self.posterior_hold.add(n);self.F.commit(T);self.posterior_hold.drop(self.posterior_hold.n-n)
            self._advance(y);return mass
        except BaseException:self.poison=True;raise
    def source_step(self,y,old):
        """Read receipt followed by actual public post-target births/
        retirements. No exact posterior used. Owner appends to Fold.
        """
        if not self.source:raise ValueError("actual source-only interval engine")
        e=self.record(y,old);relative(e.denominator,e.alpha,e.old,e.counts,self.L,owner_certified=True)
        try:return (e,*self._advance(y))
        except BaseException:self.poison=True;raise
    def source_terminal(self):
        if not self.source or self.V is not None or self.clock.offset:raise ValueError("actual complete stopped source cut")
        return ((Retire(self.owner),)if self.row else ())+ (Retire(0),)
    def receipt(self):
        return dict(events=self.events,writes=self.writes,resets=self.resets,births=self.births,coalesced=self.merges,max_branches=self.max_branches,
                    fields=self.clock.fields,live_branches=len(self.G),named=self.L.receipt(),poisoned=self.poison)
    def close(self):
        if self.closed:return
        self.closed=True;self.poison=True;self.A.close();self.posterior_hold.close()
        for G in self.G:G.close()
        self.G.clear()
        if self.clock is not None:self.clock.close()
        self.V=self.T=self.F=None

def collect(fields,old_mass_iter,M,L,precision,source_token,old_token,*,owner_certified=False,keep_detached=True):
    """Complete source-only chronological fold over same actual old
    ledger ABI as raw_graph_language.source_rows. Refusal no complete
    certificate; never consumes hidden prospective/heldout data itself.
    """
    if owner_certified is not True:raise ValueError("actual source/old ledger framing and state binding")
    E=Engine(M,L,source=True);S=None;it=iter(old_mass_iter);n=0
    try:
        S=Fold(L,M.row_sizes,precision,M.token(),source_token,old_token,owner_certified=True,stopping_certified=M.stop_floor>0,keep_detached=keep_detached)
        S.add(Birth(0,0,1))
        for i,A in enumerate(fields):
            if len(A)!=2:raise ValueError("actual alternating source frames")
            for j,w in enumerate(A):
                if type(w)is not bytes:raise ValueError("actual complete observed raw field")
                q=next(it,None)
                if q is None:raise ValueError("actual truncated same old packet")
                a,b,P=q
                if a!=i or b!=j or len(P)!=len(w)+1 or E.clock.phase!=j:raise ValueError("actual exact old target alignment")
                for k in range(len(w)+1):
                    y=w[k]if k<len(w)else STOP
                    for e in E.source_step(y,P[k]):S.add(e)
                    n+=1
        sentinel=object()
        if next(it,sentinel)is not sentinel:raise ValueError("actual complete old packet extent")
        for e in E.source_terminal():S.add(e)
        S.seal(n,owner_reset_certified=True)
        return S,E.receipt()
    except BaseException:
        if S is not None:S.close()
        raise
    finally:E.close()
