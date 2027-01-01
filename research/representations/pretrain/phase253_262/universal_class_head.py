"""Proper universal prequential class-conditioned answer head.

Actual JQG2 input law unchanged. Each attached class has a lazily
instantiated shared KT Dirichlet row over OLD stopped answer law +
actual embedded raw literal dictionary. Hidden witness/class ambiguity
is integrated in one positive joint factor posterior; no per-class
literal CP or expected-count shadow update.

Optional global neutral/adaptive structural choice is one binary
prefix-code bit (not a subjective probability estimate). It is
integrated as TWO conditional models, so a global flag does not
artificially connect all class row components.
"""
from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction as F
from collections import defaultdict
from bayesian_marked_forest import (Bank,Read,Refused,ONE,ZERO,q,pair,
                                    guard,add,mul,div,u,rational)
from latent_identity_registry import (MixedArena,Template,DIR,
                                      snapshot_wire,restore_snapshot)
from joint_local_bayes import Mixture
from joint_latent_parse import Arithmetic
CLASS,GLOBAL,HARD,PROFILE=range(4)
def blob(w):return u(len(w))+w

@dataclass(frozen=True)
class Attachment:
    recipe:int
    variable:int
    namespace:int=0
    def __post_init__(self):
        if any(type(x)is not int or x<0 for x in (self.recipe,self.variable,self.namespace)):
            raise ValueError("actual physical recipe/class variable/namespace")

class Model:
    """JQU1 contextual physical CP: reuse full decoded JQG2, append
    universal head flags and actual attachment ports. No observed
    class labels or per-class literal row payload. Modes GLOBAL/HARD/
    PROFILE are same-input public controls of the same universal head.
    """
    def __init__(self,query_cp,answers,attachments,mode=CLASS,optional=False):
        from phase234_query_library import decode as decode_query
        from phase194_joint_local import read_local
        self.query_cp=bytes(query_cp);self.old,self.bank,self.G,self.recipes,self.t=decode_query(self.query_cp)
        self.answers=tuple(answers);self.K=len(self.answers)
        _,Z=read_local(self.old);B=Z[-1]if isinstance(Z,tuple)else Z
        if not self.K or tuple(sorted(set(self.answers)))!=self.answers or any(type(w)is not bytes for w in self.answers)or tuple(B.answers)!=self.answers:
            raise ValueError("actual embedded shared raw answer dictionary")
        A=tuple(attachments)
        if not A or any(not isinstance(a,Attachment)or not 0<=a.recipe<len(self.recipes)or not 0<=a.variable<self.recipes[a.recipe].arity for a in A):
            raise ValueError("actual nonempty typed recipe class attachment")
        if len({a.recipe for a in A})!=len(A)or type(mode)is not int or mode not in (CLASS,GLOBAL,HARD,PROFILE)or type(optional)is not bool:
            raise ValueError("actual unique universal head structure")
        self.attachments=tuple(sorted(A,key=lambda a:a.recipe));self.D={a.recipe:a for a in self.attachments}
        self.mode=mode;self.optional=optional
    def wire(self):
        h=bytes((self.mode+4*int(self.optional),))+u(len(self.attachments))
        h+=b"".join(u(a.recipe)+u(a.variable)+u(a.namespace)for a in self.attachments)
        return b'JQU1'+self.query_cp[4:]+h
    @classmethod
    def read(cls,w,answers):
        from causal_native_package import Reader as Code,finish
        from joint_query_fixed_head import query_prefix
        R=Code(w)
        if R.raw(4)!=b'JQU1':raise ValueError("actual contextual universal class head tag")
        p=query_prefix(R);flags=R.raw(1)[0]
        if flags>=8:raise ValueError("actual universal head flags")
        A=tuple(Attachment(R.uint(),R.uint(),R.uint())for _ in range(R.uint()))
        M=cls(p,answers,A,flags%4,bool(flags&4));finish(R,M.wire());return M
    def templates(self):
        # KT/Jeffreys universal categorical code on actual complete
        # alphabet (old component + shared literal events). There is
        # NO fitted prior weight from the answer source.
        return (Template(b'universal-old-literal',DIR,(F(1,2),)*(self.K+1)),)
    def binding(self):return sha256(self.wire()).digest()
    def component_masses(self,V,x,Bx):
        """Exact prior query branch masses, not normalized posterior
        means; actual full JQG2 raw input law. Unattached recipes/empty
        join use old answer law. Each class witness contribution retained.
        """
        from joint_key_head import class_counts
        p=F(Bx);L=V.L
        if not 0<p<=1 or V.G.wire()!=self.G.wire()or V.bank.wire()!=self.bank.wire()or V.target_field!=1:
            raise ValueError("actual exact decoded prior query view")
        T=sum(self.t);old=F(self.t[0],T)*p;C={}
        for i,(r,t0)in enumerate(zip(self.recipes,self.t[1:])):
            t=F(t0,T);a=self.D.get(i)
            if a is None:
                n,h,_=r.counts(V,x);old+=t*(F(h,n)if n else p);guard(L,old)
            else:
                n,H=class_counts(r,V,x,a.variable)
                if not n:old+=t*p;guard(L,old)
                else:
                    for k,h in H:
                        z=(a.namespace,k);v=C.get(z,F(0))+t*F(h,n);guard(L,v);C[z]=v
        return old,tuple(sorted(C.items()))
    def panel_rate(self,base_query_cp):
        """Actual one-new-recipe source chart binding. Old query prior
        law exactly same normalized old library tickets; all old ops
        retained unchanged. Source class geometry owner independently
        binds observed chart to actual new recipe/variable."""
        from phase234_query_library import decode as decode_query
        old,b,G,R,t=decode_query(base_query_cp)
        if old!=self.old or G.wire()!=self.G.wire()or tuple(self.bank.ops[:len(b.ops)])!=b.ops or self.bank.routes!=b.routes or tuple(self.recipes[:-1])!=tuple(R)or len(self.recipes)!=len(R)+1:
            raise ValueError("actual same old query library + one new recipe")
        if len(self.attachments)!=1 or self.attachments[0].recipe!=len(R):raise ValueError("actual Panel one added attached recipe")
        s=sum(t);v=sum(self.t[:-1]);T=sum(self.t)
        if len(t)!=len(self.t)-1 or any(a*v!=b0*s for a,b0 in zip(t,self.t[:-1])):raise ValueError("actual same normalized old query weights")
        return F(self.t[-1],T)

def _key(z):
    n,w=z
    if type(n)is not int or n<0 or type(w)is not bytes:raise ValueError("actual typed class key")
    return u(n)+blob(w)

def route(mode,classes):
    """Return (physical row-key, ABSOLUTE actual class-hit query mass).
    Direct public controls keep same old-vs-attached branch mass; hard
    uses actual MAP-hit class, profile full actual rational hit vector.
    They neither change input law nor infer latent witness from answer."""
    D=defaultdict(F)
    for z,m in classes:
        _key(z);m=q(m)
        if m<0:raise ValueError("actual nonnegative class mass")
        if m:D[z]+=m
    A=tuple(sorted(D.items()))
    if not A:return ()
    if mode==CLASS:return tuple((b'C'+_key(z),v)for z,v in A)
    w=sum(D.values(),F(0))
    if mode==GLOBAL:return ((b'G',w),)
    if mode==HARD:
        z=min(D,key=lambda k:(-D[k],k))
        return ((b'C'+_key(z),w),)
    if mode==PROFILE:
        # Full public causal class-hit geometry, not selected feature
        # mask; exact absolute mass encodes denominator/gate confidence.
        k=b'P'+u(len(A))+b"".join(_key(z)+rational(v)for z,v in A)
        return ((k,w),)
    raise ValueError("actual universal row policy")

@dataclass(frozen=True)
class Trial:
    owner:object
    bank_trial:object
    mix_trial:object
    evidence:tuple # conditional answer ratio relative strongest old answer
    epoch:int
    session:object=None

class Head:
    """One actual fixed new query law, adaptive universal answer head.
    Source/query class probabilities are PUBLIC exact geometry; class
    choice for the answer is latent. Shared row posterior may correlate
    classes due ambiguous past answers. No query evidence double count.
    """
    def __init__(self,M,L,answer_reference,*,B=None,weights=None):
        if type(answer_reference)is not bytes or len(answer_reference)!=32:raise ValueError("actual strongest old answer law identity")
        self.M=M;self.L=L;self.reference=answer_reference
        if B is None:
            self.D=MixedArena(M.templates(),L,M.binding());self.B=Bank(self.D)
        else:
            self.D=B.D;self.B=B
            if self.D.parameter_token!=M.binding()or self.D.templates!=M.templates()or self.D.L is not L:raise ValueError("actual bound universal head prior state")
        self.mix=None;self.epoch=0;self.closed=False;self.pending=None
        try:
            # Two alternatives coded by one binary prefix-code decision.
            # Conditional adaptive row bank separate from neutral branch.
            if M.optional:self.mix=Mixture(Arithmetic(L),(F(1,2),F(1,2))if weights is None else weights)
            elif weights is not None:raise ValueError("no outer model-choice state")
        except BaseException:
            if B is None:self.D.close()
            raise
    def close(self):
        if not self.closed:
            self.closed=True
            if self.mix is not None:self.mix.close()
            self.D.close()
    def _row(self,k):
        if self.closed:raise ValueError("actual open universal head")
        return self.D.row(0,k)
    def weights(self,old_lohi,classes):
        """Tight directed conditional weights for one common old
        absolute query mass interval and exact actual class-hit masses.
        Shared normalizer Q=old+Σclass; no independent posteriors."""
        L=self.L;a,b=pair(old_lohi,L);R=route(self.M.mode,classes);z=sum((v for _,v in R),F(0));guard(L,z)
        if a<0 or a+z<=0:raise Refused("actual positive new query mass unresolved")
        if not z:return ONE,()
        w=(a/(a+z),b/(b+z))
        U=tuple((self._row(k),(v/(b+z),v/(a+z)))for k,v in R)
        guard(L,*w,*(x for _,p in U for x in p))
        return w,U
    def factor(self,weights,target,By):
        """Conditional answer relative factor; target actual dictionary
        index or None (literal unavailable). Every class row is proper
        old + finite stopped literal events. No extra query score."""
        D=self.D;L=self.L;By=pair(By,L)
        if not 0<By[0]<=By[1]<=1 or target is not None and(type(target)is not int or not 0<=target<self.M.K):raise ValueError("actual old answer target and literal identity")
        w,R=weights
        if not R:return D.one
        z=D.constant(w)
        for r,p in R:
            y=D.var(r,0)
            if target is not None:y=D.add(y,D.mul(D.var(r,target+1),D.constant(div(ONE,By,L))))
            z=D.add(z,D.mul(D.constant(p),y))
        return z
    def stage(self,weights,target,By,count=1,session=None):
        if self.closed or self.pending is not session or type(count)is not int or count<1:raise ValueError("actual source/online head update")
        D=self.D;r=self.factor(weights,target,By)
        if r==D.one:return Trial(self,None,None,ONE,self.epoch,session)
        T=self.B.stage_relative(D.power(r,count),self.reference)
        M=self.mix.stage((ONE,T.probability))if self.mix is not None else None
        return Trial(self,T,M,T.probability if M is None else M.evidence,self.epoch,session)
    def commit(self,T):
        if T.owner is not self or T.epoch!=self.epoch or T.session is not self.pending or self.closed:raise ValueError("actual current universal head stage")
        if T.bank_trial is None:return
        if self.mix is not None:self.mix.check(T.mix_trial)
        self.B.commit(T.bank_trial)
        if self.mix is not None:self.mix.commit(T.mix_trial)
        self.epoch+=1
    def discard(self,T):
        if T.owner is not self or T.epoch!=self.epoch or T.session is not self.pending:raise ValueError("actual current universal head stage")
        if T.mix_trial is not None:self.mix.discard(T.mix_trial)
    def components(self,weights):
        """Exact marginal ONE new stopped answer law. Aggregate
        joint posterior moments, not independent expected-count
        update. If state directed-only, explicit exact/envelope refusal."""
        D=self.D;L=self.L;w,R=weights
        if not R:return (F(1),)+(F(0),)*self.M.K
        A=[]
        for j in range(self.M.K+1):
            z=D.constant(w)if j==0 else D.zero
            for r,p in R:z=D.add(z,D.mul(D.constant(p),D.var(r,j)))
            l,h=self.B.predict(z)
            if l!=h:raise Refused("actual exact universal head posterior or certified new envelope")
            A.append(l)
        if sum(A,F(0))!=1:raise ArithmeticError("actual proper complete adaptive output mixture")
        if self.mix is not None:
            n,b=self.mix.exact();A=[(n if i==0 else F(0))+b*v for i,v in enumerate(A)]
        if not A[0]>0 or sum(A,F(0))!=1:raise ArithmeticError("actual positive old reserve")
        return tuple(A)
    def begin_answer(self,old_mass,classes,old_next,*,owner_certified=False):
        """Actual exact online prediction after decoded query complete.
        Existing proper raw STOP prefix reader. No head mutation until
        actual answer STOP. Public old observer remains owner-managed."""
        if not owner_certified or self.pending is not None:raise ValueError("actual complete decoded prior query/old answer observer")
        from dynamic_answer_transduction import Relative
        a=F(old_mass);W=self.weights((a,a),classes);p=self.components(W)
        R=Relative(p[0],tuple((w,v)for w,v in zip(self.M.answers,p[1:])if v))
        S=AnswerSession(self,W,R.reader(old_next,self.L),p[0],self.epoch);self.pending=S;return S
    def wire_state(self):
        if self.closed or self.pending is not None:raise ValueError("actual committed universal head boundary")
        z=snapshot_wire(self.B);w=()if self.mix is None else self.mix.exact()
        n=4+64+len(u(len(z)))+len(z)+sum(len(rational(v))for v in w)
        self.L.charge(n);self.L.take(n)
        try:return b'JUS1'+self.M.binding()+self.reference+blob(z)+b"".join(rational(v)for v in w)
        finally:self.L.release(n)
    @classmethod
    def restore(cls,M,w,L,answer_reference):
        R=Read(w,L)
        if R.get(4)!=b'JUS1'or R.get(32)!=M.binding()or R.get(32)!=answer_reference:raise ValueError("actual universal head state/old law binding")
        B=restore_snapshot(M.templates(),R.get(R.uint()),L,M.binding());H=None
        try:
            z=tuple(R.ratio()for _ in range(2))if M.optional else None
            H=cls(M,L,answer_reference,B=B,weights=z)
            if R.i!=len(w)or H.wire_state()!=w:raise ValueError("canonical exact universal head state")
            return H
        except BaseException:
            if H is not None:H.close()
            else:B.D.close()
            raise

class AnswerSession:
    def __init__(self,H,weights,reader,reserve,epoch):
        self.H=H;self.weights=weights;self.reader=reader;self.reserve=reserve;self.epoch=epoch;self.done=False
    def _check(self):
        if self.done or self.H.pending is not self or self.H.epoch!=self.epoch or self.H.closed:raise ValueError("actual pending answer session")
    def row(self):self._check();return self.reader.row()
    def observe(self,a):
        self._check()
        if a!=256:return self.reader.observe(a)
        # Stage positive posterior factor BEFORE actual STOP mutation.
        # Existing pure old_next(prefix) reader; actual By from old
        # survival times its prebyte STOP probability, no gold length.
        Q,O=self.reader._prepare();p=Q[256]
        if not p:raise ValueError("impossible actual answer STOP")
        By=self.reader.old_mass*O[256][0]/self.reserve
        if not By>0:raise Refused("actual positive old answer target required")
        w=self.reader.prefix
        try:j=self.H.M.answers.index(w)
        except ValueError:j=None
        T=self.H.stage(self.weights,j,(By,By),session=self)
        try:
            v=self.reader.observe(256)
            if v!=p:raise ValueError("actual same immutable old answer row")
        except BaseException:self.H.discard(T);raise
        self.H.commit(T);self.done=True;self.H.pending=None;return v

def panel_frame(H,f,rate):
    """Actual source Panel chart: target answer only in factor.
    Query probability relative old current p independent of head."""
    L=H.L;p=pair(f.current,L);o=pair(f.old,L)
    if not 0<p[0]<=p[1]<=1 or not 0<o[0]<=o[1]<=1 or not 0<rate<1:raise ValueError("actual fixed query law")
    if not f.n:
        Q=add((1-rate,1-rate),mul((rate,rate),div(o,p,L),L),L)
        return Q,(ONE,())
    a=H.M.attachments[0].namespace
    classes=tuple(((a,c),rate*F(h,f.n))for c,h in f.classes)
    z=sum((v for _,v in classes),F(0));guard(L,z)
    Q=add((1-rate,1-rate),div((z,z),p,L),L)
    return Q,H.weights(mul((1-rate,1-rate),p,L),classes)

