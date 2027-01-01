"""Proper causal variable-arity multi-donor role identity memory.

Form donor = independent draw from prior observed SRP1 path law.
Each selected hole of that arbitrary form path obtains an identity
occurrence from ALL prior event owners. Coupled count weight is
E[product of aggregate random role/key occurrence counts] divided by
product of actual marginal total role counts. Same owner path shared
across every assigned hole; repeated occurrence ordinary hom moment.
Form draw independent of identity owner paths (including same event).
Global valid-render normalization, strict old reserve.

Independent union control replaces joint count moments by product of
means on SAME role/key domain; not a claim of equal post-validity
marginals. Matched original-form control maps SAME accepted coupled
witness mass to original form word. Ordinary lexical separate.

Exact native contraction: form residual DAG x actual delimiter/prefix
automaton builds positive polynomial in observer-group random count
variables, never full owner/identity tuple Cartesian. Denominator
abstract DFA variables and coefficients reusable after weight-only donor births (support-change invalidation);
actual count moments updated. General streaming monomial fallback.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from causal_native_package import Reader as Code,u,blob,finish
from subspan_role_program import Model as RoleModel
from causal_role_form_memory import Model as OldFormModel
from causal_role_form_dag import Donor,Delimiters,STOP
from causal_maximal_atoms import Registry
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

@dataclass(frozen=True)
class Model:
    old:bytes
    role:RoleModel
    rate:F
    mode:int=0 # coupled, independent, same-coupled original form
    fields:tuple=()
    def __post_init__(self):
        OldFormModel(self.old,self.role,self.rate,False,self.fields)
        if type(self.mode)is not int or self.mode not in(0,1,2):raise ValueError("actual multi-role dynamic law")
        object.__setattr__(self,"rate",F(self.rate))
    def wire(self):return b"CMR1"+blob(self.old)+blob(self.role.wire())+bytes((self.mode,))+u(self.rate.numerator)+u(self.rate.denominator)+u(len(self.fields))+b"".join(map(u,self.fields))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"CMR1":raise ValueError("actual CMR1 model")
        old=R.blob();role=RoleModel.read(R.blob());m=R.raw(1)[0];q=F(R.uint(),R.uint());M=cls(old,role,q,m,tuple(R.uint()for _ in range(R.uint())));finish(R,M.wire());return M
    def context(self,E):return tuple((E.ordinal,int(E.final),E.delimiter)[i]for i in self.fields)
    def delimiters(self):return OldFormModel(self.old,self.role,self.rate,False,self.fields).delimiters()

class IdentityBank:
    """Actual positive prior expected role occurrence counts.
    Complete immutable donor DAGs retain the joint moment law, not
    just these marginal rows. Actual raw identity values are opaque
    bytes, not semantic labels or physical donor occurrence IDs.
    """
    def __init__(self,A,D):
        self.A=A;self.L=A.L;self.D=D;self.H=Arena(self.L);self.rows=defaultdict(dict);self.total={};self.donors=[];self.valid=True;self.occurrences=0;self.support=defaultdict(lambda:defaultdict(set));self.generation=0
    def close(self):
        self.valid=False
        for d in self.donors:d.close()
        self.donors=[];self.rows.clear();self.total.clear();self.support.clear();self.H.close()
    def add(self,d):
        if not self.valid or not d.valid or d.A is not self.A:raise ValueError("actual observed donor occurrence bank")
        A=self.A;L=self.L;H=Arena(L)
        try:
            self.H.add(1);self.donors.append(d);H.add(len(d.rows));P=[A.zero]*len(d.rows);P[d.start]=A.one;z=A.zero
            for i,U in enumerate(d.rows):
                a=P[i]
                if not U:z=A.add(z,a);continue
                for e in U:
                    L.charge();w=A.mul(a,e.mass);P[e.dest]=A.add(P[e.dest],w)
                    if e.sig is None or not w[1]:continue
                    self.occurrences+=1;s=e.sig;k=d.segment(e)
                    if s not in self.rows:self.H.add(4+len(s[1]));self.total[s]=A.zero
                    R=self.rows[s]
                    if k not in R:
                        self.H.add(3+len(k));R[k]=A.zero
                        for q,j in enumerate(self.D.transfer(k)):
                            if j<0:continue
                            U=self.support[s][q]
                            if j not in U:self.H.add(2);U.add(j);self.generation+=1
                    R[k]=A.add(R[k],w);self.total[s]=A.add(self.total[s],w)
            if not z[0]<=1<=z[1]:raise ArithmeticError("actual complete donor path occupancy")
        except BaseException:
            self.valid=False
            if d not in self.donors:d.close()
            raise
        finally:H.close()

@dataclass(frozen=True,order=True)
class Var:
    sig:tuple
    q0:int
    q1:int
    p0:int=-1 # -1 denominator abstract group, independent of target
    p1:int=-1

class Groups:
    """Actual consumer-equivalence groups of raw identity values.
    Denominator Var(sig,q0,q1) semantic predicate stable under future
    births. Target prefix groups additionally require actual match and
    prefix-state transition. No merge if future consumers see key
    identity; extra binding constraints use general owner monomials.
    """
    def __init__(self,B,D,prefix=()):
        self.B=B;self.D=D;self.A=B.A;self.L=B.L;self.p=tuple(prefix);self.N=len(self.p);self.H=Arena(self.L);self.cache={};self.opts={};self.trans={};self.valid=True
    def close(self):self.valid=False;self.cache.clear();self.opts.clear();self.trans.clear();self.H.close()
    def emit(self,w,q,p):
        n=min(len(w),self.N-p);self.L.charge(1+n)
        if any(w[i]!=self.p[p+i]for i in range(n)):return None
        k=w,q;v=self.trans.get(k)
        if v is None:
            v=q
            for b in w:
                self.L.charge();v=self.D.rows[v][b]
                if v<0:v=-1;break
            self.H.add(3+len(w));self.trans[k]=v
        return None if v<0 else(v,p+n)
    def options(self,s,q,p):
        if p==self.N:
            # Actual currently possible transfer outcomes. Denominator
            # cache remains exact across weight-only births; invalidate
            # when new semantic transfer support entry appears.
            return tuple((j,p,Var(s,q,j))for j in sorted(self.B.support.get(s,{}).get(q,())))
        k=s,q,p
        if k in self.opts:return self.opts[k]
        R=defaultdict(set)
        for w,a in self.B.rows.get(s,{}).items():
            if not a[1]:continue
            z=self.emit(w,q,p)
            if z is not None:R[z].add(w)
        Q=[]
        for (j,t),V in R.items():
            v=Var(s,q,j,p,t);self.H.add(4+sum(1+len(w)for w in V));S=frozenset(V);self.cache[v]=(S,self.A.sum(self.B.rows[s][w]for w in S));Q.append((j,t,v))
        self.H.add(2+len(Q));self.opts[k]=tuple(Q);return self.opts[k]
    def feature(self,v):
        z=self.cache.get(v)
        if z is not None:return z
        V=set();s=v.sig
        for w,a in self.B.rows.get(s,{}).items():
            b=self.emit(w,v.q0,self.N if v.p0<0 else v.p0)
            if b is not None and b[0]==v.q1 and(v.p0<0 or b[1]==v.p1):V.add(w)
        self.H.add(4+sum(1+len(w)for w in V));S=frozenset(V);z=S,self.A.sum(self.B.rows[s][w]for w in S);self.cache[v]=z;return z
    def terminal(self,term,q,p):
        f,d=term
        if not self.D.finish(q,f,d):return False
        w=self.D.term(f,d);n=min(len(w),self.N-p);self.L.charge(1+n)
        return p+n==self.N and all(w[i]==self.p[p+i]for i in range(n))

def bump(m,v):
    D=dict(m);D[v]=D.get(v,0)+1;return tuple(sorted(D.items()))

class Compiler:
    """Positive sparse polynomial of actual form residual graph.
    Denominator memo immutable under form pool append; prefix-specific
    memo lives only for one actual requested prefix. Optional sparse
    chart refusal can fall back to streaming complete monomial paths.
    """
    def __init__(self,P,D,A):
        self.P=P;self.D=D;self.A=A;self.L=A.L;self.H=Arena(self.L);self.memo={};self.visits=0;self.terms=0;self.support_token=None
    def close(self):self.memo.clear();self.H.close()
    def session(self,G):
        token=(G.B,G.B.generation)
        if self.support_token!=token:self.close();self.support_token=token
        return Session(self,G)

class Session:
    def __init__(self,C,G):
        self.C=C;self.G=G;self.A=C.A;self.L=C.L;self.H=Arena(self.L);self.memo={};self.valid=True
    def close(self):self.valid=False;self.memo.clear();self.H.close()
    def _edges(self,u,q,p):
        a=self.C.P.nodes[u];G=self.G
        if a.stop[1]and G.terminal(a.term,q,p):yield None,None,None,a.stop
        for e in a.arcs:
            if e.sig is None:
                z=G.emit(e.word,q,p)
                if z is not None:yield (e.dest,*z),None,None,e.mass
            else:
                for j,t,v in G.options(e.sig,q,p):yield(e.dest,j,t),v,e.sig,e.mass
    def poly(self,u,q=None,p=0):
        if not self.valid:raise ValueError("actual live form polynomial session")
        A=self.A;C=self.C;G=self.G;L=self.L
        if q is None:q=C.D.start
        def go(u,q,p):
            # Prefix consumed => same abstract denominator polynomial.
            own=p==G.N;D=C.memo if own else self.memo;H=C.H if own else self.H;k=(u,q)if own else(u,q,p)
            if k in D:return D[k]
            L.charge();C.visits+=1;R={}
            def put(m,w):
                if not w[1]:return
                if m not in R:H.add(3+2*len(m));R[m]=w;C.terms+=1
                else:R[m]=A.add(R[m],w)
            for nxt,v,s,w in self._edges(u,q,p):
                if nxt is None:put((),w);continue
                for m,a in go(*nxt).items():
                    L.charge();put(m if v is None else bump(m,v),A.mul(w,a))
            H.add(2);D[k]=R;return R
        try:return go(u,q,p)
        except RecursionError as e:raise Refused("actual role form polynomial stack")from e
    def stream(self,u):
        """Same-law complete monomial path reference. No aggregate
        polynomial retained, duplicate contributions ADD."""
        A=self.A;L=self.L;H=Arena(L)
        try:
            H.add(4*(1+len(self.C.P.nodes)))
            def go(u,q,p,m,c):
                for nxt,v,s,w in self._edges(u,q,p):
                    L.charge();a=A.mul(c,w)
                    if nxt is None:yield m,a
                    else:yield from go(*nxt,m if v is None else bump(m,v),a)
            try:yield from go(u,self.C.D.start,0,(),A.one)
            except RecursionError as e:raise Refused("actual role form streaming stack")from e
        finally:H.close()

def _pow(A,x,n):
    z=A.one
    while n:
        if n&1:z=A.mul(z,x)
        n//=2
        if n:x=A.mul(x,x)
    return z

class Evaluation:
    """Actual same-prefix moment and independent evaluations. Moment
    oracle takes feature groups (sig,allowed raw value set), powers.
    Each variable's denominator is actual total marginal role count.
    """
    def __init__(self,G,M):
        self.G=G;self.M=M;self.A=G.A;self.H=Arena(G.L);self.cache={};self.cached=True
    def close(self):self.cache.clear();self.H.close()
    def _describe(self,m):
        a=self.A;G=self.G;Q=defaultdict(int);den=a.one;ind=a.one
        for v,n in m:
            S,z=G.feature(v)
            if not z[1]:return None
            c=G.B.total[v.sig]
            if not c[0]:raise Refused("actual positive role occurrence total unresolved")
            # All actual present values may equivalently use whole
            # role count feature None; no hidden future observations.
            k=(v.sig,None if len(S)==len(G.B.rows[v.sig]) else S)
            Q[k]+=n;den=a.mul(den,_pow(a,c,n));ind=a.mul(ind,_pow(a,z,n))
        V=tuple(sorted(Q,key=lambda k:(k[0],0 if k[1]is None else 1,()if k[1]is None else tuple(sorted(k[1])))))
        return V,tuple(Q[k]for k in V),den,ind
    def _save(self,m,j,den,ind):
        a=self.A;j=a.bound(*j)if type(j)is tuple else a.number(j);z=(a.div(j,den),a.div(ind,den))
        if self.cached:
            try:self.H.add(5+2*len(m));self.cache[m]=z
            except Refused:self.cache.clear();self.H.close();self.cached=False
        return z
    def prepare(self,polys):
        """Actual batch of demanded sparse monomials; group equal
        feature supports, exact union downset moment compiler. Optional
        batch refusal leaves ordinary complete individual moment route.
        """
        a=self.A;L=self.G.L;seen=set();D=defaultdict(list);H=Arena(L)
        try:
            for P in polys:
                for m in P:
                    if not m or m in self.cache or m in seen:continue
                    H.add(1+2*len(m));seen.add(m);x=self._describe(m)
                    if x is None:
                        if self.cached:
                            try:self.H.add(1+len(m));self.cache[m]=(a.zero,a.zero)
                            except Refused:self.cache.clear();self.H.close();self.cached=False
                        continue
                    V,k,d,i=x
                    if sum(k)==1:self._save(m,i,d,i);continue
                    H.add(3+len(V));D[V].append((m,k,d,i))
            for V,R in D.items():
                if not self.cached:break
                K=tuple(dict.fromkeys(k for m,k,d,i in R))
                if len(K)<2:continue
                # Actual downset upper (union <= sum product boxes).
                cap=max(0,L.cells-L.live);z=0
                for k in K:
                    n=1
                    for j in k:n=min(cap+1,n*(j+1))
                    z=min(cap+1,z+n)
                if z*(1+len(V))>cap:continue
                try:P=self.M.compile_batch(V,K,mode="ordinary")
                except Refused:continue
                try:
                    for m,k,d,i in R:self._save(m,P.moment(k),d,i)
                finally:P.close()
        finally:H.close()
    def monomial(self,m):
        a=self.A
        if not m:return a.one,a.one
        if m in self.cache:return self.cache[m]
        x=self._describe(m)
        if x is None:return a.zero,a.zero
        V,k,den,ind=x
        j=ind if sum(k)==1 else self.M.moment(V,k,keep=all(v.p0<0 for v,n in m)and all(q is None for s,q in V))
        return self._save(m,j,den,ind)
    def terms(self,R):
        a=self.A;x=y=a.zero
        for m,w in R:
            j,i=self.monomial(m);x=a.add(x,a.mul(w,j));y=a.add(y,a.mul(w,i))
        return x,y

@dataclass(frozen=True)
class Step:
    active:bool
    coupled:tuple
    independent:tuple
    direct:tuple
    lexical:tuple
    def ratios(self,A,old):
        if not self.active:return (A.one,)*4
        b=A.bound(*old)
        if not b[0]:raise Refused("actual positive old source mass")
        return tuple(A.div(x,b)for x in(self.coupled,self.independent,self.direct,self.lexical))

class Engine:
    """Actual source event owner interface. Source-only optional
    broad-support certificate skips expensive target normalization
    if actual complete target provably outside every permitted
    atom-only multi-donor rendering. Never used as a generation gate.
    """
    def __init__(self,M,A,source_token,*,owner_certified=False,delimiters=None,moment_factory=None):
        if not isinstance(M,Model)or owner_certified is not True or source_token is None:raise ValueError("actual same causal source owner")
        self.M=M;self.A=A;self.L=A.L;self.token=source_token;self.factory=moment_factory;self.valid=False;self.R=self.D=self.B=self.P=self.C=self.H=self.MB=None;self.epoch=0
        self.stats={"events":0,"donors":0,"arcs":0,"atoms_born":0,"support_absent":0,"evaluated":0,"projection_fallback":0,"polynomial_terms":0}
        try:
            D=M.delimiters()
            if delimiters is not None and D!=tuple(delimiters):raise ValueError("actual prior source delimiter bank")
            self.D=Delimiters(D,self.L);self.R=Registry(self.L,source_token,owner_certified=True);self._reset(initial=True);self.valid=True
        except BaseException:self.close();raise
    def _reset(self,initial=False):
        from causal_role_form_pool import Pool
        if not initial:
            self.stats["polynomial_terms"]+=self.C.terms
            if self.MB is not None:self.MB.close()
            self.B.close();self.C.close();self.P.close();self.H.close();self.R.reset();self.epoch+=1
        self.B=IdentityBank(self.A,self.D);self.P=Pool(self.A,"form",owner_certified=True);self.C=Compiler(self.P,self.D,self.A);self.H=Arena(self.L);self.words={};self.ordinal=0;self.frame=None
        if self.factory is None:
            from role_event_moment import MomentBank
            self.MB=MomentBank((),self.A,(self.token,self.epoch),owner_certified=True)
    def close(self):
        self.valid=False
        for x in(self.MB,self.B,self.C,self.P,self.H,self.R,self.D):
            if x is not None:x.close()
        self.MB=self.B=self.C=self.P=self.H=self.R=self.D=None;self.words={}
    def _event(self,E):
        if not self.valid or type(E.body)is not bytes or type(E.final)is not bool or type(E.reset)is not bool or E.final!=E.reset or E.ordinal!=self.ordinal or self.frame is not None and self.frame!=E.frame or not self.D.accept(E.body,E.final,E.delimiter)or tuple(E.word)!=(*E.body,*self.D.term(E.final,E.delimiter)):raise ValueError("actual complete chronological source event")
    def _moments(self):
        if self.factory is not None:return self.factory(tuple(self.B.donors),self.A,(self.token,self.epoch,self.ordinal))
        return self.MB
    def _measure(self,prefix,roots,M):
        A=self.A;G=Groups(self.B,self.D,prefix);S=self.C.session(G);V=Evaluation(G,M);z=[A.zero,A.zero];H=Arena(self.L)
        try:
            # Batch only after full actual sparse polynomial admission.
            # If chart fails, no result published; stream every root.
            try:
                H.add(len(roots));R=tuple((w,S.poly(u))for u,w in roots.items())
            except Refused:
                S.close();self.C.close();S=self.C.session(G);self.stats["projection_fallback"]+=1
                R=None
            if R is not None:
                try:V.prepare(P for w,P in R)
                except Refused:pass # optional batch plan; exact individual moments remain
                rows=((w,P.items())for w,P in R)
            else:rows=((w,S.stream(u))for u,w in roots.items())
            for w,Q in rows:
                try:a,b=V.terms(Q)
                finally:
                    if hasattr(Q,"close"):Q.close()
                z[0]=A.add(z[0],A.mul(w,a));z[1]=A.add(z[1],A.mul(w,b))
            return tuple(z)
        finally:H.close();V.close();S.close();G.close()
    def measure(self,prefix):
        """Returns unnormalized dynamic prefix (coupled,independent,
        original-form coupled) and denominators. General no-target
        consumer; source absent certificate never used here."""
        A=self.A
        if not self.B.donors:return (A.zero,)*3,(A.zero,)*2
        M=self._moments()
        try:
            R=self.P.root_masses();N=self._measure((),R,M);H=self._measure(prefix,R,M)if prefix else N;W={};p=tuple(prefix)
            for (u,(body,final,delimiter)),w in self.P.form_roots().items():
                q=(*body,*self.D.term(final,delimiter))
                if len(p)<=len(q)and q[:len(p)]==p:W[u]=A.add(W.get(u,A.zero),w)
            J=N[0]if not p else self._measure((),W,M)[0]if W else A.zero
            return (H[0],H[1],J),N
        finally:
            if self.factory is not None:M.close()
    def target(self,E,*,broad_possible=None,support_certified=False,support_token=None):
        self._event(E);A=self.A
        if not self.B.donors:return Step(False,A.zero,A.zero,A.zero,A.zero)
        if broad_possible is False:
            if support_certified is not True or support_token!=self.token:raise ValueError("actual source-bound complete broad support certificate")
            if tuple(E.word)in self.words:raise ValueError("zero-hole source witness contradicts absence certificate")
            self.stats["support_absent"]+=1;return Step(True,A.zero,A.zero,A.zero,A.zero)
        self.stats["evaluated"]+=1
        if E.final:return Step(True,A.zero,A.zero,A.zero,A.zero)
        H,N=self.measure(E.word)
        if not N[0][0]or not N[1][0]:raise Refused("actual positive multi-role normalizer unresolved")
        b=A.div(self.words.get(tuple(E.word),A.zero),A.number(len(self.B.donors)))
        return Step(True,A.div(H[0],N[0]),A.div(H[1],N[1]),A.div(H[2],N[0]),b)
    def commit(self,E):
        self._event(E)
        try:
            self.frame=E.frame;self.stats["events"]+=1
            if E.reset:self._reset();return
            def donor():
                with self.R.bank()as B:return Donor(B,self.M.role,self.M.context(E),E.body,E.final,E.delimiter,(self.token,self.epoch,self.ordinal),self.A,exact=True,project=False)
            try:d=donor()
            except Refused as e:
                if str(e)!="retained vector cells"or not self.R.valid:raise
                self.C.close()
                if self.MB is not None:self.MB.shed()
                d=donor()
            try:self.P.add(d)
            except BaseException:d.close();raise
            self.B.add(d)
            if self.MB is not None:self.MB.add(d)
            self.stats["donors"]+=1;self.stats["arcs"]+=d.arcs
            k=tuple(E.word)
            if k not in self.words:self.H.add(3+len(k));self.words[k]=self.A.zero
            self.words[k]=self.A.add(self.words[k],self.A.one);self.stats["atoms_born"]+=self.R.commit(0,E.body);self.ordinal+=1
        except BaseException:self.valid=False;raise
    def step(self,E,**kw):
        q=self.target(E,**kw);self.commit(E);return q
    def receipt(self):
        return dict(self.stats,polynomial_terms=self.stats["polynomial_terms"]+self.C.terms,form_states_current=len(self.P.nodes),identity_occurrences_current=self.B.occurrences,named=self.L.receipt(),scope="actual positive multi-donor role moment witness law; independent union and same-coupled original form controls")

