"""Joint proper latent key-conditioned query and answer learning.

Same accepted JQG2 fixed input expert library, add one actual learned
class-key join recipe. Its query gate and proper key-conditioned answer
rows have an AFFINE perspective parameterization:
 z_cb=lambda*w_cb, sum_b z_cb=lambda for each actual class key.
Thus log of true joint target likelihood is concave over one polytope,
despite raw causal query/answer dependence. All-rate tangent upper
and finite actual discrete code directions; independent decoded CP
authority. Same-input detached comparator exact.
"""
from dataclasses import dataclass,field
from types import MappingProxyType
from collections import defaultdict,Counter
from contextlib import closing
from fractions import Fraction as F
from functools import reduce
from math import gcd,lcm,ceil,floor
from causal_native_package import u,blob,Reader as Code,finish,index
from phase234_query_library import decode as decode_query,wire as wire_query
from joint_query_fixed_head import query_prefix,row_prob
from raw_typed_answer import AnswerRow,compact_answer_wire,compact_answer_read
from latent_relation_head import NEUTRAL
from latent_relation_head_fit import primitive,rates
from leaf_role_policy import ref_codec,read_refs
from latent_join_keys import products
from latent_rule_provenance import Arena
from event_effect_patch_adapter import MixtureProfile
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Arithmetic,Refused
from weak_answer_witness import Replay,DiagramLimit,checked_interval
from semantic_shared_renewal_io import Unresolved

REFUSALS=(Refused,WorkRefused,DiagramLimit,Unresolved,MemoryError,RecursionError)


def class_counts(recipe,V,target,var):
    """Actual full input witness total and exact query-hit counts by a
    selected real variable. No query labels used to choose provider;
    all compatible anchored inverse maps. General operation fallback.
    """
    if type(var)is not int or not 0<=var<recipe.arity:raise ValueError('actual bound latent key variable')
    recipe.validate(V.G,V.bank,V.target_field);L=V.L;D=Counter()
    if recipe.render.op is not None:
        n=0
        with closing(recipe.assignments(V))as R:
            for E in R:
                n+=1
                if recipe.render.apply(E,V.bank,L)==target:D[E[var]]+=1
        return n,tuple(sorted(D.items()))
    n=recipe.count(V)
    if not n:return 0,()
    H=Arena(L);K=None;X=[]
    try:
        for a in recipe.atoms:
            for r,v in a.columns:
                if v!=var:continue
                with V.projected(a.route,(r,))as Q:
                    Z={w[0]for w in Q}
                    if K is None:K=Z;H.add(sum(1+len(w)for w in K))
                    else:K.intersection_update(Z)
        for E in recipe.render.inverse(target,L):
            H.add(2+len(E)+sum(map(len,E.values())));X.append(E)
        for c in sorted(K or ()):
            h=0
            for E in X:
                if var in E and E[var]!=c:continue
                B=dict(E);B[var]=c;h+=recipe.count(V,B)
            if h:D[c]=h;H.add(2+len(c))
        if sum(D.values())>n:raise AssertionError('actual complete matching class partition')
        return n,tuple(sorted(D.items()))
    finally:H.close()


@dataclass(frozen=True)
class Attachment:
    recipe:int # actual zero-based JQG2 recipe ID
    variable:int # actual decoded witness variable ID
    rows:tuple
    def __post_init__(self):
        A=tuple(self.rows)
        if type(self.recipe)is not int or self.recipe<0 or type(self.variable)is not int or self.variable<0 or any(type(k)is not bytes or not isinstance(r,AnswerRow)for k,r in A)or len({k for k,r in A})!=len(A):
            raise ValueError('actual class-conditioned proper answer attachment')
        object.__setattr__(self,'rows',tuple(sorted((k,r)for k,r in A if r!=NEUTRAL)))


class Model:
    """Actual contextual JQH1 over complete JQG2 input law. Unknown
    class key and all unattached recipes/old branch exactly old answer.
    Existing recipe weights/empty fallback, bank, query law unchanged.
    """
    def __init__(self,query_cp,answers,attachments=()):
        self.query_cp=bytes(query_cp);self.old,self.bank,self.G,self.recipes,self.t=decode_query(self.query_cp);self.answers=tuple(answers)
        if tuple(sorted(set(self.answers)))!=self.answers or any(type(w)is not bytes for w in self.answers):
            raise ValueError('actual shared stopped answer dictionary')
        from phase194_joint_local import read_local
        _,Z=read_local(self.old);B=Z[-1]if isinstance(Z,tuple)else Z
        if tuple(B.answers)!=self.answers:raise ValueError('actual embedded old shared answer dictionary mismatch')
        A=tuple(attachments);D={}
        for a in A:
            if not isinstance(a,Attachment)or a.recipe in D or not 0<=a.recipe<len(self.recipes)or not 0<=a.variable<self.recipes[a.recipe].arity or any(i>=len(self.answers)for k,r in a.rows for i,v in r.extra):
                raise ValueError('actual unique typed recipe key attachment')
            if a.rows:D[a.recipe]=a
        self.attachments=tuple(D[j]for j in sorted(D));self.D=D
    def head_wire(self):
        A=self.attachments;K=len(self.answers)
        if not A:return b''
        z=u(len(A))
        for a in A:
            T=a.rows;z+=u(a.recipe)+u(a.variable)+u(len(T))+b''.join(blob(k)for k,r in T)
            p=b'\0'+b''.join(compact_answer_wire(r,K)for k,r in T)
            B=tuple(sorted({r for k,r in T},key=lambda r:compact_answer_wire(r,K)));I={r:i for i,r in enumerate(B)}
            q=b'\1'+u(len(B))+b''.join(compact_answer_wire(r,K)for r in B)+ref_codec(tuple(I[r]for k,r in T),len(B))
            z+=min((p,q),key=lambda w:(len(w),w))
        return z
    def wire(self):
        h=self.head_wire();return self.query_cp if not h else b'JQH1'+self.query_cp[4:]+h
    @classmethod
    def read(cls,w,answers):
        if w[:4]==b'JQG2':return cls(w,answers)
        R=Code(w)
        if R.raw(4)!=b'JQH1':raise ValueError('actual contextual latent key answer CP')
        q=query_prefix(R);A=[];K=len(answers)
        for _ in range(R.uint()):
            i,v,n=R.uint(),R.uint(),R.uint();Z=tuple(R.blob()for _ in range(n));k=R.raw(1)[0]
            if k==0:B=tuple(compact_answer_read(R,K)for _ in Z)
            elif k==1:
                T=tuple(compact_answer_read(R,K)for _ in range(R.uint()));B=tuple(T[index(j,len(T))]for j in read_refs(R,n,len(T)))
            else:raise ValueError('actual class head row code')
            A.append(Attachment(i,v,tuple(zip(Z,B))))
        M=cls(q,answers,A);finish(R,M.wire());return M
    def detached(self):return self.query_cp
    def components(self,V,x,Bx):
        """Exact conditional proper answer mixture before answer observed.
        Actual old query point probability required for exact generation.
        Return (normalized mass, actual old-relative AnswerRow); reserve
        samples the strongest old answer law after actual query.
        """
        p=F(Bx);D={};z=F(0)
        if not 0<p<=1 or V.G.wire()!=self.G.wire()or V.bank.wire()!=self.bank.wire()or V.target_field!=1:
            raise ValueError('actual exact old query and decoded prior view')
        def put(row,q):
            nonlocal z
            if q:D[row]=D.get(row,F(0))+q;z+=q
        put(NEUTRAL,self.t[0]*p)
        for i,(r,t) in enumerate(zip(self.recipes,self.t[1:])):
            a=self.D.get(i)
            if a is None:
                n,h,_=r.counts(V,x);put(NEUTRAL,t*(F(h,n)if n else p))
            else:
                n,C=class_counts(r,V,x,a.variable)
                if not n:put(NEUTRAL,t*p)
                else:
                    H=dict(a.rows)
                    for c,h in C:put(H.get(c,NEUTRAL),F(t*h,n))
        return tuple((q/z,r)for r,q in D.items())
    def target(self,V,x,y,Bx,By):
        """Complete independently decoded actual probability of query,
        joint query+answer, conditional answer. Input law EXACT same
        JQG2; positive old reserve plus every matching class witness.
        """
        if V.G.wire()!=self.G.wire()or V.bank.wire()!=self.bank.wire()or V.target_field!=1:
            raise ValueError('actual decoded same prior source view')
        A=Arithmetic(V.L);Bx=tuple(map(F,Bx));By=tuple(map(F,By))
        if not 0<Bx[0]<=Bx[1]<=1 or not 0<By[0]<=By[1]<=1:raise ValueError('actual positive old stopped targets')
        qx=A.mul(A.number(self.t[0]),Bx);z=A.mul(qx,By)
        for i,(r,t)in enumerate(zip(self.recipes,self.t[1:])):
            h=self.D.get(i)
            if h is None:
                n,k,_=r.counts(V,x);p=Bx if not n else A.number(F(k,n));q=A.mul(p,By)
            else:
                n,C=class_counts(r,V,x,h.variable)
                if not n:p=Bx;q=A.mul(Bx,By)
                else:
                    p=A.number(F(sum(v for c,v in C),n));D=dict(h.rows);q=A.zero
                    for c,v in C:
                        r0=D.get(c,NEUTRAL);v0=(row_prob(By[0],y,self.answers,r0),row_prob(By[1],y,self.answers,r0))
                        q=A.add(q,A.mul(A.number(F(v,n)),v0))
            qx=A.add(qx,A.mul(A.number(t),p));z=A.add(z,A.mul(A.number(t),q))
        d=A.number(sum(self.t));ans=A.div(z,qx)
        return dict(query=A.div(qx,d),joint=A.div(z,d),answer=(ans[0],min(F(1),ans[1])))


@dataclass(frozen=True)
class Observation:
    old:tuple # original JML query probability (empty added recipe)
    current:tuple # accepted full JQG2 query probability
    old_answer:tuple # same strongest JDL1 conditional answer
    target:int # actual observed raw answer dictionary index
    n:int
    classes:tuple # (actual key bytes, matching witness count)
    count:int


def physical_key_map(P,labels,operations):
    """Verify actual pure transform outputs induce exactly the same
    global observed class equality as the source count chart.
    Returns conceptual label -> actual deployed raw key bytes. This
    certifies observed support only, not unseen transform equivalence.
    """
    D={};I={};O=dict(operations)
    for g,w in P.post:
        o=O[g];P.W.charge(1,kind='actual source class gauge')
        v=o.expr.apply((w,),P.P.bank,P.L);c=labels.get((g,w),0)
        if c in D and D[c]!=v or v in I and I[v]!=c:raise ValueError('actual source transform class gauge differs')
        D[c]=v;I[v]=c
    return D


def from_state(S,trial,answers,Y,By,*,key_map=None):
    """Exact all-use class hit counts from immutable key state/trial,
    no raw query or join recomputation. key_map actual deployed latent
    output byte value for each conceptual integer label; binary
    classifier default canonical u(class). Source-equivalent transform
    gauge must be bound by actual evaluator/full replay.
    """
    A=tuple(answers);I={y:i for i,y in enumerate(A)};Y=tuple(Y);By=tuple(By)
    if len(Y)!=len(S.P.frames)or len(By)!=len(Y):raise ValueError('actual full source answer extent')
    labels=S.mapping(trial);J={c:u(i)for i,c in enumerate(sorted({0,*labels.values()}))}if key_map is None else dict(key_map)
    if len(set(J.values()))!=len(J)or any(type(w)is not bytes for w in J.values()):raise ValueError('actual injective physical class gauge')
    D={}
    if trial is not None:S.check(trial);D={i:(R,n,h)for i,R,n,h,q in trial.changed}
    for i,(f,y,p)in enumerate(zip(S.P.frames,Y,By)):
        R,n,h=D.get(i,(S.rows[i],*S.nh[i]));C=[]
        for c in sorted(set().union(*(set(T)for T in R))):
            z=products(R,c,f.k,S.L);v=sum(z[1:])
            if v:C.append((J[c],v))
        if sum(v for c,v in C)!=h:raise AssertionError('actual exact state class hit partition')
        if y not in I:raise ValueError('actual observed shared answer support')
        q=tuple(map(F,p))
        if len(q)!=2 or not 0<q[0]<=q[1]<=1:raise ValueError('actual strongest conditional target')
        yield Observation(f.old,f.current,q,I[y],n,tuple(sorted(C)),f.count)


@dataclass(frozen=True)
class Point:
    rate:F
    rows:tuple # actual key -> perspective weights, default (rate,0,...)
    D:object=field(init=False,repr=False,compare=False,hash=False)
    def __post_init__(self):object.__setattr__(self,'D',MappingProxyType(dict(self.rows)))
    def row(self,k,K):
        return self.D.get(k,(self.rate,)+(F(0),)*K)


@dataclass(frozen=True)
class Gradient:
    gate:tuple
    rows:dict
    raw:tuple
    upper:int


class Panel:
    """Concave exact full joint source likelihood in perspective cells.
    No frozen input gate restriction; every class head row shares the
    same lambda, actual n0 fallback original JML exactly.
    """
    def __init__(self,observations,answers,bits,L,W,source_token,old_token,*,expected_frames=None):
        self.answers=tuple(answers);self.K=len(self.answers);self.bits=bits;self.S=1<<bits;self.L=L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.A=Arena(L)
        self.rows=[];self.keys=();self.N=0;self.raw_ceiling=0;K=set()
        if source_token is None or old_token is None or not self.K or tuple(sorted(set(self.answers)))!=self.answers:
            raise ValueError('actual complete fixed source/old binding')
        try:
            for f in observations:
                if not isinstance(f,Observation)or type(f.target)is not int or not 0<=f.target<self.K or type(f.n)is not int or f.n<0 or type(f.count)is not int or f.count<1 or len({c for c,h in f.classes})!=len(f.classes)or any(type(c)is not bytes or type(h)is not int or h<=0 for c,h in f.classes)or sum(h for c,h in f.classes)>f.n:
                    raise ValueError('actual full class observation')
                if any(len(q)!=2 or not 0<q[0]<=q[1]<=1 for q in (f.old,f.current,f.old_answer)):raise ValueError('actual directed stopped targets')
                self.A.add(5+sum(2+len(c)for c,h in f.classes));self.rows.append(f);K.update(c for c,h in f.classes);self.N+=f.count
                self.raw_ceiling+=f.count*ticks(1/(f.current[0]*f.old_answer[0]),bits)[1]
            if not self.rows or expected_frames is not None and len(self.rows)!=expected_frames:raise ValueError('actual complete nonempty source')
            self.keys=tuple(sorted(K))
        except BaseException:self.close();raise
    def close(self):self.rows.clear();self.A.close()
    def point(self,rate,R=()):
        a=F(rate);D={};K=self.K
        if not 0<=a<=1:raise ValueError('actual proper perspective gate')
        for c,w in R:
            w=tuple(map(F,w))
            if c not in self.keys or c in D or len(w)!=K+1 or min(w)<0 or sum(w,F(0))!=a:raise ValueError('actual perspective class simplex')
            if w!=(a,)+(F(0),)*K:D[c]=w
        return Point(a,tuple(sorted(D.items())))
    def mix(self,A,B,t):
        t=F(t);a=(1-t)*A.rate+t*B.rate
        return self.point(a,((c,tuple((1-t)*x+t*y for x,y in zip(A.row(c,self.K),B.row(c,self.K))))for c in self.keys))
    def ratio(self,f,P):
        a=P.rate;d=f.current;by=f.old_answer
        if not f.n:
            q=(1-a+a*f.old[0]/d[1],1-a+a*f.old[1]/d[0]);return q,q
        x=F(sum(h for c,h in f.classes),f.n);q=(1-a+a*x/d[1],1-a+a*x/d[0])
        l=r=1-a
        for c,h in f.classes:
            w=P.row(c,self.K);m=F(h,f.n);l+=m/d[1]*(w[0]+w[f.target+1]/by[1]);r+=m/d[0]*(w[0]+w[f.target+1]/by[0])
        return (l,r),q
    def score(self,P):
        out=[[0,0]for _ in range(3)]
        for f in self.rows:
            self.W.charge(1+len(f.classes),kind='actual joint class perspective score');z,q=self.ratio(f,P)
            if z[0]<=0 or q[0]<=0:raise Refused('actual positive joint reserve')
            for j,A in enumerate((z,q,(z[0]/q[1],z[1]/q[0]))):
                out[j][0]+=f.count*ticks(A[0],self.bits)[0];out[j][1]+=f.count*ticks(A[1],self.bits)[1]
        return dict(joint=tuple(out[0]),query=tuple(out[1]),answer=tuple(out[2]))
    def gradient(self,P):
        G={};D=[0,0];b=c=0;S=self.S
        def put(v,l,h,n):v[0]+=floor(n*l*S);v[1]+=ceil(n*h*S)
        for f in self.rows:
            self.W.charge(1+len(f.classes),kind='exact all-use perspective adjoint');R,_=self.ratio(f,P);a,z=R
            if not a:raise Refused('positive perspective tangent reference')
            b+=f.count*ticks(a,self.bits)[0];c+=f.count*ticks(z,self.bits)[1]
            e=(f.old[0]/f.current[1],f.old[1]/f.current[0])if not f.n else (F(0),F(0))
            V=tuple((x-1)/y for x in e for y in R);put(D,min(V),max(V),f.count)
            for k,h in f.classes:
                if k not in G:G[k]=[[0,0]for _ in range(self.K+1)]
                m=F(h,f.n);l=m/(f.current[1]*z);u=m/(f.current[0]*a)
                put(G[k][0],l,u,f.count);put(G[k][f.target+1],l/f.old_answer[1],u/f.old_answer[0],f.count)
        D=tuple(F(v,S)for v in D);H={k:tuple((F(l,S),F(h,S))for l,h in v)for k,v in G.items()}
        return gradient_enclosure(self,P,D,H,(b,c),source_token=self.source_token,old_token=self.old_token,complete=True)
    def line(self,A,B):
        H=Counter()
        for f in self.rows:
            x,_=self.ratio(f,A);y,_=self.ratio(f,B)
            if x[1]<=0:raise Refused('positive reference line')
            H[y[0]/x[1]]+=f.count;self.W.charge(1+len(f.classes),kind='actual joint perspective line')
        return MixtureProfile(tuple(H.items()))
    def vertex(self,G,rate=F(1),*,reserve=True):
        # Strict source-proposal reserve by actual N. Relative loss of
        # adding epsilon<=1/(N+1) to any pure target row is <log2 e bits
        # across N source events; exact CP score still authority.
        a=F(rate);eps=F(1,self.N+1)if reserve else F(0);T=[]
        for k in self.keys:
            v=G.rows[k];j=max(range(self.K+1),key=lambda j:(v[j][0],v[j][1],-j))
            w=[F(0)]*(self.K+1);w[0]=a*eps;w[j]+=a*(1-eps);T.append((k,tuple(w)))
        return self.point(a,T)


def gradient_enclosure(P,point,gate,rows,raw,*,source_token,old_token,complete=False):
    """Actual directed complete native or reference gradient adapter.
    Natural gradient boxes and raw log2 ticks. Same source/old, same
    actual feasible perspective point externally certified by caller.
    """
    if complete is not True or source_token!=P.source_token or old_token!=P.old_token:
        raise ValueError('actual complete same source gradient packet')
    D=tuple(map(F,gate));H={k:tuple(tuple(map(F,v))for v in R)for k,R in rows.items()};a,b=checked_interval(raw)
    if len(D)!=2 or D[0]>D[1]or set(H)!=set(P.keys)or any(len(R)!=P.K+1 or any(len(v)!=2 or v[0]<0 or v[0]>v[1]for v in R)for R in H.values()):
        raise ValueError('actual complete directed perspective tangent extent')
    v=max(F(0),D[1]+sum(max(h for l,h in H[k])for k in P.keys))
    w=point.rate*D[0]+sum(sum(x*l for x,(l,h)in zip(point.row(k,P.K),H[k]))for k in P.keys)
    U=min(P.raw_ceiling,b+ceil(F(3*P.S,2)*max(F(0),v-w)))
    return Gradient(D,H,(a,b),U)


def ticket_vector(w):
    D=1
    for x in w:D=lcm(D,x.denominator)
    T=tuple(int(x*D)for x in w);g=reduce(gcd,T);return tuple(x//g for x in T)


@dataclass(frozen=True)
class Candidate:
    cp:bytes
    point:Point
    score:dict
    paid:tuple
    verified:bool


class Fit:
    """Joint rate and class-conditioned row learning with full physical
    old JQG2 replacement. Actual one new recipe; original accepted
    library relative weights preserved. Can fit all observed source
    class structures, including query-only screen failures.
    """
    def __init__(self,old_query_cp,bank,recipe,keyvar,P,required,verify,fee_floor,physical,*,field_bits=None,accept=None):
        self.base=bytes(old_query_cp);self.old,self.oldbank,self.G,self.recipes,self.t=decode_query(self.base)
        if bank.G.wire()!=self.G.wire()or tuple(bank.ops[:len(self.oldbank.ops)])!=self.oldbank.ops:raise ValueError('actual shared unchanged old recipe operation IDs')
        recipe.validate(self.G,bank,1)
        if type(keyvar)is not int or not 0<=keyvar<recipe.arity:raise ValueError('actual new recipe latent key variable')
        self.bank=bank;self.recipe=recipe;self.keyvar=keyvar;self.P=P;self.required=required;self.verify=verify
        self.fee_floor=fee_floor;self.physical=physical;self.field_bits=field_bits;self.accept=accept;self.best=required
        self.winner=None;self.provisional=None;self.U=P.raw_ceiling-fee_floor;self.seen=set();self.stats=Counter()
    def build(self,A):
        a=A.rate
        if not a:return self.base
        if not 0<a<1:raise Refused('actual positive fixed old mixture reserve')
        s=sum(self.t);w=ticket_vector(tuple((1-a)*F(t,s)for t in self.t)+(a,))
        if self.field_bits is not None and any(t.bit_length()>self.field_bits for t in w):raise Refused('actual physical mixture field cap')
        q=wire_query(self.old,self.bank,self.G,self.recipes+(self.recipe,),w);R=[]
        for c,z in A.rows:
            r=primitive(tuple(v/a for v in z),self.field_bits)
            if r!=NEUTRAL:R.append((c,r))
        return Model(q,self.P.answers,(Attachment(len(self.recipes),self.keyvar,tuple(R)),)).wire()
    def price(self,A):
        P=self.P
        if not 0<A.rate<1 or A in self.seen:return
        P.A.add(3+sum(1+len(c)+len(w)for c,w in A.rows));self.seen.add(A)
        try:cp=self.build(A)
        except Refused:return
        if self.physical is not None and len(cp)>self.physical:return
        fee=8*(len(cp)-len(self.base))*P.S
        if fee<self.fee_floor:raise ValueError('unsafe actual active full CP fee floor')
        R=P.score(A);a,b=R['joint'];paid=a-fee,b-fee;self.stats['priced']+=1
        if self.provisional is None or paid[0]>self.provisional.paid[0]:self.provisional=Candidate(cp,A,R,paid,False)
        if paid[0]<=self.best:return
        Q=self.verify(cp);self.stats['independent_replays']+=1
        if not isinstance(Q,Replay)or not Q.complete or Q.cp!=cp or Q.source_token!=P.source_token or Q.old_token!=P.old_token or Q.bits!=P.bits or Q.frames!=P.N:
            raise Refused('actual complete decoded joint source replay')
        l,h=checked_interval(Q.raw)
        if max(l,a)>min(h,b):raise ValueError('actual source class count vs decoded prediction disagreement')
        if l-fee<=self.required:return
        z=(max(l,a)-fee,min(h,b)-fee)
        if z[0]>self.best:
            self.best=z[0];self.winner=Candidate(cp,A,R,z,True);self.stats['verified']+=1
            if self.accept is not None:self.accept(self.winner,Q,self.required)
    def direction(self,A,B):
        Q=self.P.line(A,B)
        for t in rates(self.P,Q):self.price(self.P.mix(A,B,t))
        if 0<B.rate<1:self.price(B)
    def solve(self,initial_rate=F(1,2),*,em=None,refine=True):
        """All-rate upper over gate+every class row (fixed structure).
        Initial actual rate may come from earlier query fit. Poor
        query-only score is NOT structural exclusion for joint class law.
        """
        P=self.P;reason=None
        try:
            A=P.point(F(initial_rate))
            if em is None:
                G=P.gradient(P.point(F(0)));self.U=min(self.U,G.upper-self.fee_floor)
            else:
                if em.panel is not P:raise ValueError('actual same complete perspective EM panel')
                self.U=min(self.U,em.gradient.upper-self.fee_floor)
            if self.U<=self.best:return dict(winner=None,provisional=None,upper=self.U,all_rate_excluded=True,stats=dict(self.stats),reason=None)
            if not 0<A.rate<1:raise ValueError('actual positive initial query rate')
            self.price(A)
            if em is not None:
                for q in em.offers:self.price(q)
                if self.provisional is not None:A=self.provisional.point
            while refine:
                G=P.gradient(A);self.U=min(self.U,G.upper-self.fee_floor)
                if self.U<=self.best:break
                old=self.provisional;self.direction(A,P.vertex(G));self.direction(A,P.point(F(0)))
                self.direction(A,P.vertex(G,A.rate))
                # Actual full row death / class-specific source
                # simplex changes at fixed input, shared physical code.
                for c in P.keys:
                    R=dict(A.rows);R.pop(c,None);self.price(P.point(A.rate,tuple(R.items())))
                    R=dict(A.rows);R[c]=P.vertex(G,A.rate).row(c,P.K);self.direction(A,P.point(A.rate,tuple(R.items())))
                if self.provisional is old or self.provisional is None:break
                A=self.provisional.point
        except REFUSALS as e:reason=str(e)
        if self.winner is not None:self.U=max(self.U,self.winner.paid[1])
        return dict(winner=self.winner,provisional=self.provisional,upper=self.U,all_rate_excluded=self.U<=self.best,stats=dict(self.stats),reason=reason)

