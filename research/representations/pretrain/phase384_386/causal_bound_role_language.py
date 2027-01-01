"""Exact normalized sequential role binding + fresh old-law first cut.

Prior form paths proper, every hole conditional row proper. First
completed delimiter or raw STOP truncates the planned finite output;
NO validity rejection or global witness normalizer. Latent registers
local to generated span; observed post writes only actual completed body.

Actual target prefix path: fixed residual/copy pieces match prefix,
fresh emits full old byte+STOP row after private END hazard. All latent
paths compatible with same observed prefix share actual old shadow,
so only actual old next-target mass at each consumed position needed.
Once prefix consumed, all unused continuation choices integrate one.
Optional exact ratio coordinates divide deterministic consumed bytes
by their actual old masses and cancel every fresh old draw locally.
Physical action row/fresh marks exposed as positive Transition factors
for all-use learner; no numeric callback interpreted as path counts.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from causal_role_binding_policy import Model,Policy,Action
from causal_role_form_dag import Donor,Delimiters,STOP
from causal_maximal_atoms import Registry
from latent_rule_provenance import Arena

def _pow(A,x,n):
    z=A.one
    while n:
        if n&1:z=A.mul(z,x)
        n//=2
        if n:x=A.mul(x,x)
    return z
from joint_latent_parse import Refused

class RoleBank:
    """Actual expected prior role occurrence counts. Donor path DAGs
    retained ONLY if decoded relation operations need joint moments;
    otherwise form pool owns residual paths and marginal counts enough.
    """
    def __init__(self,A,keep=False):
        self.A=A;self.L=A.L;self.H=Arena(self.L);self.rows=defaultdict(dict);self.total={};self.donors=[];self.keep=keep;self.count=0;self.valid=True
    def close(self):
        self.valid=False
        for d in self.donors:d.close()
        self.donors=[];self.rows.clear();self.total.clear();self.H.close()
    def add(self,d):
        if not self.valid or not d.valid or d.A is not self.A:raise ValueError("actual prior role donor")
        A=self.A;H=Arena(self.L);L=self.L
        try:
            if self.keep:self.H.add(1);self.donors.append(d)
            H.add(len(d.rows));P=[A.zero]*len(d.rows);P[d.start]=A.one;z=A.zero
            for i,U in enumerate(d.rows):
                a=P[i]
                if not U:z=A.add(z,a);continue
                for e in U:
                    L.charge();w=A.mul(a,e.mass);P[e.dest]=A.add(P[e.dest],w)
                    if e.sig is None or not w[1]:continue
                    s=e.sig;k=d.segment(e)
                    if s not in self.rows:self.H.add(4+len(s[1]));self.total[s]=A.zero
                    R=self.rows[s]
                    if k not in R:self.H.add(3+len(k));R[k]=A.zero
                    R[k]=A.add(R[k],w);self.total[s]=A.add(self.total[s],w)
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual proper observed donor path")
            self.count+=1
        except BaseException:self.valid=False;raise
        finally:
            H.close()
            if not self.keep or d not in self.donors:d.close()

@dataclass(frozen=True)
class Choice:
    branch:int # physical action ticket index (union,special,fresh,original)
    key:object # bytes finite returned identity, None fresh
    weight:tuple # proper conditional WITHIN this physical branch

@dataclass(frozen=True)
class Transition:
    dest:object # None = requested raw prefix complete success
    fixed:tuple # actual form arc * within-branch donor * old target product
    slot:object=None # actual shared policy (state,rule index), None silent
    branch:int=-1
    ends:int=0 # actual private fresh END
    continues:int=0 # actual private fresh survive draws (force-first excluded)
    form_slot:object=None # optional actual marked prior form physical role row
    sig:object=None # actual selected content role signature (source split exposure)
    def probability(self,A,P,*,fresh_off=False):
        z=self.fixed
        if self.slot is None:return z
        q,j=self.slot;r=P.rows[q];a=r.default if j<0 else r.rules[j].action;t=a.tickets
        if fresh_off:
            n=t[0]+t[1]+t[3]
            if self.branch==2:return A.zero
            z=A.mul(z,A.number(F(t[self.branch],n)if n else F(self.branch==0)))
        else:z=A.mul(z,A.number(F(t[self.branch],sum(t))))
        if self.branch==2:
            if self.ends:z=A.mul(z,_pow(A,A.number(a.hazard),self.ends))
            if self.continues:z=A.mul(z,_pow(A,A.number(1-a.hazard),self.continues))
        return z

class Kernel:
    """One actual prior state and requested raw prefix (source or
    live next-symbol evaluation). Exact positive transition graph
    memo; general local register-value fallback. No future target
    used in action dispatch, only matching actual already requested
    raw prefix in the likelihood contraction.
    """
    def __init__(self,E,prefix,old_symbols,*,detached=False,fresh_off=False,relative=False):
        self.E=E;self.M=E.M;self.P=E.M.policy;self.A=E.A;self.L=E.L;self.D=E.D;self.p=tuple(prefix);self.N=len(self.p);self.detached=detached;self.fresh_off=fresh_off;self.relative=relative
        if any(type(y)is not int or not 0<=y<=STOP for y in self.p)or len(old_symbols)!=self.N or type(detached)is not bool or type(fresh_off)is not bool or type(relative)is not bool:raise ValueError("actual raw target prefix and old symbol ledger")
        self.old=tuple(self.A.bound(*z)if type(z)is tuple else self.A.number(z)for z in old_symbols)
        if relative and any(not x[0]for x in self.old):raise Refused("actual positive old prefix ratio denominator")
        self.Base=Arena(self.L);self.Base.add(2*self.N+1);self.H=Arena(self.L);self.rows={};self.memo={};self.cached=True;self.valid=True
    def close(self):self.valid=False;self.rows.clear();self.memo.clear();self.H.close();self.Base.close()
    def _remember(self,D,k,z,n):
        if self.cached:
            try:self.H.add(n);D[k]=z
            except Refused:
                self.rows.clear();self.memo.clear();self.H.close();self.cached=False
        return z
    def _union(self,sig):
        A=self.A;B=self.E.B;z=B.total.get(sig)
        # Every selected form signature is itself represented in the
        # same prior role donor bank. No hidden empty-row normalization.
        if z is None or not z[1]:raise ArithmeticError("actual prior form role missing identity support")
        if not z[0]:raise Refused("actual positive role union row unresolved")
        return tuple((w,A.div(c,z))for w,c in B.rows[sig].items())
    def _special(self,a,sig,regs,base):
        A=self.A;E=self.E
        if not a.tickets[1]or self.detached:return base
        if a.kind==1:
            k=regs[a.ref]
            return((k,A.one),)if k is not None and self.P.types[a.ref]==sig[0]else base
        if a.kind!=2:return base
        # Actual reusable learned relation operation. Bound inputs
        # are actual live typed keys; same-owner occurrence moments
        # within THIS read. Separate sequential reads are fresh draws
        # conditional on the retained register state (new proper law).
        from event_owned_relation_moments import Value
        B={}
        for p,r in a.bindings:
            w=regs[r]
            if w is None:return base
            B[p]=Value(self.P.types[r],w)
        O=self.M.program.operations[a.ref].signature
        if O[a.output]!=sig[0]:return base
        def joint(o,R):
            z=E.MB.joint(o,R)
            if type(z)is tuple:
                if not 0<=z[0]<=1 or z[1]<z[0]:raise ValueError("actual event joint probability enclosure")
                return z[0],min(z[1],1)
            return z
        D={};H=Arena(self.L);Q=self.M.program.rows(a.ref,E.G,B,A,joint)
        try:
            for X,w in Q:
                v=X[a.output]
                # Same actual role union domain; prior relation only
                # conditions weights, not a hidden new spelling bank.
                if v.sort!=sig[0]or type(v.key)is not bytes or v.key not in E.B.rows[sig]:continue
                if v.key not in D:H.add(3+len(v.key));D[v.key]=A.zero
                D[v.key]=A.add(D[v.key],w)
            z=A.sum(D.values())
            if not z[1]:return base
            if not z[0]:raise Refused("actual positive relation read normalizer unresolved")
            return tuple((k,A.div(w,z))for k,w in D.items()if w[1])
        finally:Q.close();H.close()
    def choices(self,q,sig,regs):
        k=q,sig,regs;v=self.rows.get(k)
        if v is not None:return v
        A=self.A;a=self.P.select(q,sig);base=self._union(sig);O=[]
        if a.tickets[0]or self.fresh_off and not(a.tickets[0]or a.tickets[1]or a.tickets[3]):O.extend(Choice(0,w,z)for w,z in base)
        if a.tickets[1]:O.extend(Choice(1,w,z)for w,z in self._special(a,sig,regs,base))
        if a.tickets[2]and not self.fresh_off:O.append(Choice(2,None,A.one))
        return self._remember(self.rows,k,tuple(O),3+len(O)*3+len(regs))
    def emit(self,w,q,p):
        """None failure, True requested prefix fully consumed,
        otherwise (live delimiter state,matched position). First cut
        discards every planned suffix, even inside a selected key."""
        for y in w:
            if p==self.N:return True
            self.L.charge()
            if self.p[p]!=y:return None
            p+=1
            if p==self.N:return True
            if y==STOP:return None
            q=self.D.rows[q][y]
            if q<0:return None
        return True if p==self.N else(q,p)
    def _literal_factor(self,i,j):
        A=self.A
        if not self.relative:return A.one
        z=A.one
        for k in range(i,j):z=A.mul(z,A.div(A.one,self.old[k]))
        return z
    def _advance(self,s,regs,a,sig,w,dest,q,p):
        if p==self.N:return None
        j,R=self.P.advance(regs,a,sig,w)
        # Detached no-state law: current role/control transition same,
        # every specialist replaced by role union. No future reg read.
        if self.detached:R=(None,)*len(R)
        return dest,q,p,j,R
    def _fresh(self,e,a,s,regs,q,p,slot):
        A=self.A;L=self.L;z=A.one;start=p;forced=a.nonempty;c=0
        # Enumerate ONLY actual observed-prefix endpoints, not all
        # unobserved fresh strings. END before draw, except force first.
        while True:
            L.charge()
            if p==self.N:
                yield Transition(None,A.mul(e.mass,z),slot,2,0,c,e.slot,e.sig);return
            if not forced:
                raw=bytes(self.p[start:p]);j=self._advance(s,regs,a,e.sig,raw,e.dest,q,p)
                yield Transition(j,A.mul(e.mass,z),slot,2,1,c,e.slot,e.sig)
            if not forced:c+=1
            forced=False;z=z if self.relative else A.mul(z,self.old[p])
            if not z[1]:return
            y=self.p[p];p+=1
            if p==self.N:
                yield Transition(None,A.mul(e.mass,z),slot,2,0,c,e.slot,e.sig);return
            if y==STOP:return
            q=self.D.rows[q][y]
            if q<0:return
    def transitions(self,state):
        """Actual positive prefix graph edges with physical row/hazard
        marks. Each transition coefficient uses only current prior
        law and requested prefix. Zero-ticket branch absent; neutral
        support birth requires actual new decoded policy.
        """
        if not self.valid:raise ValueError("actual live prefix kernel")
        u,q,p,s,regs=state;A=self.A
        if p==self.N:yield Transition(None,A.one);return
        a=self.E.P.nodes[u]
        if a.stop[1]and self.emit(self.D.term(*a.term),q,p)is True:yield Transition(None,A.mul(a.stop,self._literal_factor(p,self.N)))
        for e in a.arcs:
            if e.sig is None:
                z=self.emit(e.word,q,p)
                if z is not None:yield Transition(None if z is True else(e.dest,*z,s,regs),A.mul(e.mass,self._literal_factor(p,self.N if z is True else z[1])),form_slot=e.slot)
                continue
            a0=self.P.select(s,e.sig);slot=self.P.slot(s,e.sig)
            O=self.choices(s,e.sig,regs)
            if a0.tickets[3]:
                if not e.word:raise ValueError("actual retained original role payload missing")
                O=O+(Choice(3,e.word,A.one),)
            for x in O:
                if x.branch==2:yield from self._fresh(e,a0,s,regs,q,p,slot);continue
                z=self.emit(x.key,q,p)
                if z is None:continue
                d=None if z is True else self._advance(s,regs,a0,e.sig,x.key,e.dest,*z)
                yield Transition(d,A.mul(A.mul(e.mass,x.weight),self._literal_factor(p,self.N if z is True else z[1])),slot,x.branch,form_slot=e.slot,sig=e.sig)
    def root(self,u):
        A=self.A;L=self.L
        def go(k):
            if k is None:return A.one
            v=self.memo.get(k)
            if v is not None:return v
            z=A.zero
            for e in self.transitions(k):
                L.charge();w=e.probability(A,self.P,fresh_off=self.fresh_off)
                if w[1]:z=A.add(z,A.mul(w,go(e.dest)))
            return self._remember(self.memo,k,z,5+len(k[-1])+sum(len(w)for w in k[-1]if w is not None))
        try:return go((u,self.D.start,0,self.P.start,(None,)*len(self.P.types)))
        except RecursionError as e:raise Refused("actual normalized binding prefix stack")from e
    def mass(self):
        A=self.A;E=self.E
        if not self.N:return A.one
        z=A.zero
        for u,w in E.P.root_masses().items():z=A.add(z,A.mul(w,self.root(u)))
        return A.div(z,A.number(E.B.count))

@dataclass(frozen=True)
class Step:
    active:bool
    bound:tuple
    detached:tuple
    direct:tuple
    no_fresh:tuple
    relative:bool=False
    def point(self,mode):
        if type(mode)is not int or mode not in(0,1,2):raise ValueError("actual decoded source control mode")
        return (self.bound,self.detached,self.direct)[mode]
    def ratios(self,A,old):
        if not self.active:return(A.one,)*4
        if self.relative:return (self.bound,self.detached,self.direct,self.no_fresh)
        B=A.bound(*old)
        if not B[0]:raise Refused("actual positive old source span mass")
        return tuple(None if x is None else A.div(x,B)for x in(self.bound,self.detached,self.direct,self.no_fresh))

class Engine:
    """Actual external source events and exact per-symbol old ledger.
    Owner certifies the SAME decoded old descriptor and uniform STOP
    floor; a finite ledger alone cannot certify unseen raw law.
    No CMR valid-render global normalizer or high-order moment
    expansion. Relation graph only if physical program uses it.
    """
    def __init__(self,M,A,source_token,*,owner_certified=False,delimiters=None,marks=False):
        if not isinstance(M,Model)or owner_certified is not True or source_token is None or type(marks)is not bool:raise ValueError("actual same source owner and bound role model")
        self.M=M;self.A=A;self.L=A.L;self.token=source_token;self.marks=marks;self.valid=False;self.D=self.R=self.B=self.P=self.G=self.MB=self.H=self.CTXH=None;self.ctx=None;self.epoch=0
        self.stats={"events":0,"donors":0,"arcs":0,"atoms_born":0,"form_states_peak":0,"relation_occurrences":0,"prefix_memo_peak":0}
        self.special=any(a.tickets[1]for r in M.policy.rows for a in(r.default,*(x.action for x in r.rules)))
        self.fresh=any(a.tickets[2]for r in M.policy.rows for a in(r.default,*(x.action for x in r.rules)))
        self.original=any(a.tickets[3]for r in M.policy.rows for a in(r.default,*(x.action for x in r.rules)))
        from point_role_writer import PointBank
        self.point=isinstance(M.role,PointBank)
        try:
            D=M.delimiters()
            if delimiters is not None and D!=tuple(delimiters):raise ValueError("actual source delimiter binding")
            self.D=Delimiters(D,self.L);self.R=None if self.point else Registry(self.L,source_token,owner_certified=True)
            self.CTXH=Arena(self.L)
            if M.residual is not None:
                self.ctx=M.residual.bind(self.L)
                self.CTXH.add(sum(3+len(m.labels)+sum(1+2*len(r.overrides)for r in m.rows)for m in(self.ctx.left,self.ctx.right)))
            self._reset(True);self.valid=True
        except BaseException:self.close();raise
    def _reset(self,initial=False):
        from causal_role_form_pool import Pool
        if not initial:
            for x in(self.MB,self.G,self.P,self.B,self.H):
                if x is not None:x.close()
            if self.R is not None:self.R.reset()
            self.epoch+=1
        self.B=RoleBank(self.A,bool(self.M.routes));self.P=Pool(self.A,"form",editable=self.marks and not self.point,role_token=self.M.role_token(),retain_original=self.original or self.marks or self.point,owner_certified=True);self.H=Arena(self.L);self.words={};self.ordinal=0;self.frame=None;self.G=self.MB=None
        if self.M.routes:
            from role_event_moment import MomentBank
            from event_owned_relation_moments import Graph
            from persistent_incidence_memory import Spec
            self.G=Graph(Spec(tuple(r.types for r in self.M.routes)),self.L,owner_certified=True);self.MB=MomentBank((),self.A,(self.token,self.epoch),owner_certified=True)
    def close(self):
        self.valid=False
        for x in(self.MB,self.G,self.P,self.B,self.H,self.R,self.D,self.CTXH):
            if x is not None:x.close()
        self.MB=self.G=self.P=self.B=self.H=self.R=self.D=self.CTXH=None;self.ctx=None;self.words={}
    def _event(self,E):
        if not self.valid or type(E.body)is not bytes or type(E.final)is not bool or type(E.reset)is not bool or E.final!=E.reset or E.ordinal!=self.ordinal or self.frame is not None and self.frame!=E.frame or not self.D.accept(E.body,E.final,E.delimiter)or tuple(E.word)!=(*E.body,*self.D.term(E.final,E.delimiter)):raise ValueError("actual chronological complete source span")
    def _relations(self,d):
        if self.G is None:return
        from event_owned_relation_moments import Occurrence,Value
        self.MB.add(d);L=self.L;H=Arena(L);O=defaultdict(list)
        try:
            for U in d.rows:
                for e in U:
                    if e.sig is not None:H.add(1);O[e.sig].append(e)
            for j,r in enumerate(self.M.routes):
                for Q in product(*(O.get(s,())for s in r.signatures)):
                    L.charge(1+len(Q))
                    if r.ordered and any(a.end>b.start for a,b in zip(Q,Q[1:])):continue
                    X=tuple(Value(s[0],d.segment(e))for s,e in zip(r.signatures,Q));self.G.add(Occurrence(d.token,j,X,frozenset(e.ident for e in Q)));self.stats["relation_occurrences"]+=1
        finally:H.close()
    def commit(self,E):
        self._event(E)
        try:
            self.frame=E.frame;self.stats["events"]+=1
            if E.reset:self._reset();return
            if self.point:
                from point_role_writer import PointDonor
                d=PointDonor(self.M.role,E.body,E.final,E.delimiter,(self.token,self.epoch,self.ordinal),self.A)
                if d.template is not None:self.stats["point_matches"]=self.stats.get("point_matches",0)+1
            else:
                H0=Arena(self.L)
                try:
                    if self.ctx is not None:H0.add(2*(len(E.body)+1))
                    role=self.M.edge_role(E,self.ctx,self.L)
                    with self.R.bank()as B:d=Donor(B,role,self.M.context(E),E.body,E.final,E.delimiter,(self.token,self.epoch,self.ordinal),self.A,marks=self.marks,exact=True,project=False,literal_roles=self.M.literal_roles)
                finally:H0.close()
            try:
                self.P.add(d);self._relations(d);self.stats["donors"]+=1;self.stats["arcs"]+=d.arcs;self.B.add(d)
            except BaseException:
                if d not in self.B.donors:d.close()
                raise
            k=tuple(E.word)
            if k not in self.words:self.H.add(3+len(k));self.words[k]=0
            self.words[k]+=1;self.stats["form_states_peak"]=max(self.stats["form_states_peak"],len(self.P.nodes))
            if self.R is not None:self.stats["atoms_born"]+=self.R.commit(0,E.body)
            self.ordinal+=1
        except BaseException:self.valid=False;raise
    def measure(self,prefix,old_symbols,*,detached=False,fresh_off=False,relative=False):
        if not self.valid:raise ValueError("actual live source role memory")
        if not self.B.count:return None
        # Without fresh raw STOP draw, no retained source form donor
        # has STOP terminal (actual source reset), hence exact zero.
        if STOP in prefix and(not self.fresh or fresh_off):return self.A.zero
        K=Kernel(self,prefix,old_symbols,detached=detached,fresh_off=fresh_off,relative=relative)
        try:
            z=K.mass();self.stats["prefix_memo_peak"]=max(self.stats["prefix_memo_peak"],len(K.memo));return z
        finally:K.close()
    def direct(self,prefix,old_symbols=None,*,relative=False):
        A=self.A
        if not self.B.count:return None
        p=tuple(prefix);n=sum(c for w,c in self.words.items()if len(p)<=len(w)and w[:len(p)]==p)
        z=A.number(F(n,self.B.count))
        if relative:
            if old_symbols is None or len(old_symbols)!=len(p):raise ValueError("actual old prefix ratio ledger")
            for b in old_symbols:z=A.div(z,A.bound(*b)if type(b)is tuple else A.number(b))
        return z
    def target(self,E,old_symbols,*,controls=True):
        self._event(E);A=self.A
        if len(old_symbols)!=len(E.word):raise ValueError("actual same source span old symbol ledger")
        if not self.B.count:return Step(False,A.zero,A.zero,A.zero,A.zero)
        x=self.measure(E.word,old_symbols,relative=True);y=(self.measure(E.word,old_symbols,detached=True,relative=True)if controls else None)if self.special else x
        z=self.direct(E.word,old_symbols,relative=True);q=(self.measure(E.word,old_symbols,fresh_off=True,relative=True)if controls else None)if self.fresh else x
        return Step(True,x,y,z,q,True)
    def step(self,E,old_symbols,**kw):
        z=self.target(E,old_symbols,**kw);self.commit(E);return z
    def receipt(self):return dict(self.stats,named=self.L.receipt(),scope="actual normalized sequential binding/first-cut source law, exact target prefix with old symbol ledger")
