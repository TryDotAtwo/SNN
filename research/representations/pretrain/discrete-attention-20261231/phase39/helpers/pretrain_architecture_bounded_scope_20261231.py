"""Certified bounded causal belief memory with reclaimable common subkernel.
Generic probability kernel and ranked lexical specialization. Exact Fraction
reference + actual persistent lower-state codec and cap selector.
"""
from fractions import Fraction as F
from collections import defaultdict
from dataclasses import dataclass
import pretrain_architecture_latent_scope_20261231 as L

def total(D):return sum(D.values(),F(0))

class BoundedOutput:
    """Known absolute submeasure of next stopped-word law plus unknown
    residual mass eps. Residual's normalized law is assumed to dominate
    reserve*base (actual declared certificate, not empirical heuristic).
    Optional envelope(w,closed) gives stronger interval on residual law."""
    def __init__(self,known_mass,known_event,base,reserve=F(0),envelope=None,known_vector=None):
        self.mass=F(known_mass);assert 0<=self.mass<=1
        self.eps=1-self.mass;self.known=known_event;self.base=base
        self.reserve=F(reserve);assert 0<=self.reserve<=1
        self.envelope=envelope;self.vector=known_vector
        assert base.both(b'')[0]==1 and self.known(b'',False)==self.mass
    def event(self,w,closed):
        w=bytes(w);b=self.base.both(w)[int(closed)];v=self.known(w,closed)
        assert 0<=b<=1 and 0<=v<=self.mass
        return v,b
    def bounds(self,w,closed):
        v,b=self.event(w,closed)
        if not w and not closed:return F(1),F(1)
        a=self.reserve*b;h=a+1-self.reserve
        if self.envelope is not None and self.eps:
            q,r=self.envelope(bytes(w),closed);assert 0<=q<=r<=1
            a=max(a,q);h=min(h,r);assert a<=h
        return v+self.eps*a,min(F(1),v+self.eps*h)
    def approximate(self,w,closed):
        v,b=self.event(w,closed);return v+self.eps*b
    def TV(self):return self.eps*(1-self.reserve)
    def conditional_bounds(self,w,closed,prefix):
        assert bytes(w).startswith(prefix)
        l,h=self.bounds(prefix,False)
        if not h:return None
        a,b=self.bounds(w,closed)
        return a/h,min(F(1),b/l)if l else F(1)
    def conditional_TV(self,prefix):
        v,b=self.event(prefix,False);common=v+self.eps*self.reserve*b
        h=self.bounds(prefix,False)[1];q=v+self.eps*b
        if not h or not q:return None
        return 1-common/max(h,q)
    def next_law(self,prefix):
        if self.vector is None:
            R=(self.approximate(prefix,True),*(self.approximate(prefix+bytes([x]),False)for x in range(256)))
        else:
            a=self.vector(prefix);b=L.source_vector(self.base,prefix);R=tuple(v+self.eps*w for v,w in zip(a,b))
        z=sum(R,F(0))
        assert all(v>=0 for v in R) and z==self.approximate(prefix,False)
        if not z:return None
        return R[0]/z,tuple(v/z for v in R[1:])
    def posterior(self,joint,w):
        """joint is known absolute successor measure for this complete
        observed word. Normalize only by upper TRUE event probability."""
        v,b=self.event(w,True);assert total(joint)==v and all(z>=0 for z in joint.values())
        lo,hi=self.bounds(w,True)
        if not hi:return None,(lo,hi)
        return {s:p/hi for s,p in joint.items()if p},(lo,hi)

class GenericStep:
    """Arbitrary countable hidden state/kernel. K.event(s,w,closed) and
    K.joint(s,w); C.event(w,closed), C.joint(w) is common SUBkernel of mass c,
    pointwise dominated by every state carrying any residual mass, even
    partially known states' remainder, in the actual true joint transition.
    All known/common successor states returned exactly. No archive access
    or certification of a guessed common kernel."""
    def __init__(self,lower,K,C,c,base,reserve=F(0),envelope=None):
        self.K=K;self.C=C;self.c=F(c);assert 0<=c<=1
        # With a separately certified GLOBAL unit common kernel, the caller
        # may discard all state and pass None. Otherwise common dominance
        # may be proved only for residual-support states; keep known rows.
        if lower is None:
            assert c==1
            self.lower={}
        else:self.lower={s:F(p)for s,p in lower.items()if p}
        a=total(self.lower);assert 0<=a<=1 and all(p>0 for p in self.lower.values())
        self.r=1-a
        assert all(K.event(s,b'',False)==1 for s in self.lower)and C.event(b'',False)==c
        def known(w,closed):
            return sum((p*K.event(s,w,closed)for s,p in self.lower.items()),F(0))+self.r*C.event(w,closed)
        self.output=BoundedOutput(a+self.r*c,known,base,reserve,envelope)
    def observe(self,w):
        D=defaultdict(F)
        for s,p in self.lower.items():
            for t,v in self.K.joint(s,w).items():D[t]+=p*v
        for t,v in self.C.joint(w).items():D[t]+=self.r*v
        return self.output.posterior(D,w)

@dataclass
class LowerRank:
    order:tuple
    weights:dict
    def __post_init__(self):
        self.order=tuple(map(bytes,self.order));assert len(set(self.order))==len(self.order)
        assert all(isinstance(k,int)for k in self.weights)
        self.weights={k:F(p)for k,p in self.weights.items()if p}
        assert all(p>0 for p in self.weights.values())and total(self.weights)<=1
        assert all(0<=k<=len(self.order)for k in self.weights)and len(self.order)==max(self.weights,default=0)
    @property
    def residual(self):return 1-total(self.weights)
    @classmethod
    def empty(cls):return cls((),{0:F(1)})
    def concrete(self):return {frozenset(self.order[:k]):p for k,p in self.weights.items()}

class RankStep:
    """Reuse exact rank compiler on normalized known pre-emission measure.
    rho must be a certified common reset lower for ALL actual depths/values;
    reserve must be guaranteed on all actual emission rows. Unknown names
    are never read or restored unless a semantic synchronization allows it."""
    def __init__(self,state,src,retain,emit,rho,fallback=0,reserve=F(0),envelope=None):
        self.src=tuple(src);rho=F(rho);reserve=F(reserve)
        assert 0<=rho<=1 and 0<=reserve<=1
        # rho=1 is the certified synchronizing semantic route. Caller may
        # release old memory and pass None; no archive or state read.
        if rho==1:beta={0:F(1)};mass=F(1);order=()
        else:
            assert state is not None
            order=state.order;beta=defaultdict(F)
            for k,p in state.weights.items():
                a=tuple((m,F(v),lab)for m,v,lab in retain(k,L.PrefixView(order,k)))
                assert all(isinstance(m,int)and 0<=m<=k and v>=0 for m,v,lab in a)and sum(v for m,v,lab in a)==1
                assert sum((v for m,v,lab in a if m==0),F(0))>=rho
                for m,v,lab in a:
                    if v:beta[m]+=p*v
            if state.residual*rho:beta[0]+=state.residual*rho
            mass=total(beta);assert mass==1-state.residual*(1-rho)
        self.P=None
        if mass:
            S=L.RankState(order[:max(beta)],{k:p/mass for k,p in beta.items()})
            self.P=L.Prepared(S,self.src,lambda k,o:((k,F(1),None),),emit,fallback)
            # Necessary check on evaluated rows; model-wide reserve premise
            # covers unknown ones, cannot infer it from these rows alone.
            assert all(sum((p for i,mode,p,lab in a if i==fallback and mode=='all'),F(0))>=reserve for a in self.P.emits.values())
        def known(w,closed):return mass*self.P.law(w,closed)if self.P is not None else F(0)
        def vector(w):
            if self.P is None:return (F(0),)*257
            z=self.P.law(w,False)
            if not z:return (F(0),)*257
            a,b=self.P.next_law(w);return tuple(mass*z*v for v in (a,*b))
        self.known_mass=mass;self.output=BoundedOutput(mass,known,self.src[fallback],reserve,envelope,vector)
    def observe(self,w,bind=True,drop=(),cap=None,max_bits=None,max_work=None,allow_exact=True):
        A=None;v=F(0)
        if self.P is not None:
            A,z,_=self.P.observe(w,bind,drop);v=self.known_mass*z
        lo,hi=self.output.bounds(w,True)
        if not hi:return None,(lo,hi),dict(status='impossible')
        assert v==self.output.event(w,True)[0]
        # A normalized posterior under the known component, scaled by the
        # true likelihood upper (not by arbitrary residual imputation).
        S=LowerRank(A.order,{k:p*v/hi for k,p in A.alpha.items()})if A is not None else LowerRank((),{})
        if cap is None:return S,(lo,hi),dict(status='unbounded',wire_bytes=size_of(S),retained=total(S.weights))
        z=select(S,cap,max_bits,max_work,allow_exact)
        return z['state'],(lo,hi),z

def uvlen(n):
    assert isinstance(n,int)and n>=0
    return max(1,(n.bit_length()+6)//7)
def uv(n):
    assert isinstance(n,int)and n>=0
    R=[]
    while n>=128:R.append(128|(n&127));n>>=7
    return bytes(R+[n])
def uvread(w,i):
    p=i;n=0;b=0
    while i<len(w):
        c=w[i];i+=1;n|=(c&127)<<b;b+=7
        if c<128:
            assert w[p:i]==uv(n);return n,i
    raise ValueError('truncated varint')
def name_bytes(order):return sum(uvlen(len(w))+len(w)for w in order)
def width(b):return (b+8)//8
def base_size(order,bits):
    return 4+(0 if bits is None else uvlen(bits))+uvlen(len(order))+name_bytes(order)
def record_size(k,p,bits):
    return uvlen(k)+(uvlen(p.numerator)+uvlen(p.denominator)if bits is None else width(bits))
def size_of(S,bits=None):
    if not S.weights:return 0
    return base_size(S.order,bits)+uvlen(len(S.weights))+sum(record_size(k,p,bits)for k,p in S.weights.items())
def pack(S,bits=None):
    if not S.weights:return b''
    out=bytearray(b'LSX1'if bits is None else b'LSQ1')
    if bits is not None:
        assert isinstance(bits,int)and bits>=0
        out+=uv(bits);D=1<<bits
    out+=uv(len(S.order))
    for w in S.order:out+=uv(len(w))+w
    out+=uv(len(S.weights))
    for k,p in sorted(S.weights.items()):
        out+=uv(k)
        if bits is None:out+=uv(p.numerator)+uv(p.denominator)
        else:
            q=p*D;assert q.denominator==1 and 0<q<=D
            out+=int(q).to_bytes(width(bits),'little')
    assert len(out)==size_of(S,bits);return bytes(out)
def unpack(w):
    if not w:return LowerRank((),{}),None
    q=w[:4];assert q in (b'LSX1',b'LSQ1');i=4;bits=None
    def get():
        nonlocal i
        n,i=uvread(w,i);return n
    if q==b'LSQ1':bits=get();D=1<<bits
    O=[]
    for _ in range(get()):
        n=get();v=w[i:i+n];assert len(v)==n;i+=n;O.append(v)
    A={}
    for _ in range(get()):
        k=get();assert k not in A
        if bits is None:p=F(get(),get())
        else:
            n=width(bits);v=w[i:i+n];assert len(v)==n;i+=n;p=F(int.from_bytes(v,'little'),D)
        assert p>0;A[k]=p
    assert i==len(w);S=LowerRank(tuple(O),A);assert pack(S,bits)==w
    return S,bits

class Limit(Exception):pass
class Work:
    def __init__(self,cap):self.cap=cap;self.used=0
    def step(self):
        if self.cap is not None and self.used>=self.cap:raise Limit()
        self.used+=1

def select(S,cap,max_bits=None,max_work=None,allow_exact=True):
    """Exact within declared sparse depth+raw-name LSX/LSQ layouts when
    complete. Jointly select depth subset and dyadic ticket bit width,
    floor (never round up) each lower mass. Maximize retained certified mass,
    not imagined future task utility. Caps give feasible incumbent & upper."""
    assert isinstance(cap,int)and cap>=0
    B=8*cap-1 if max_bits is None else min(max_bits,8*cap-1)
    assert max_bits is None or isinstance(max_bits,int)and max_bits>=0
    W=Work(max_work);best=LowerRank((),{});bb=None;mass=F(0);cost=0;tested=0
    def consider(A,b):
        nonlocal best,bb,mass,cost,tested
        U=LowerRank(S.order[:max(A,default=0)],A);c=size_of(U,b);v=total(A);tested+=1
        assert c<=cap
        if v>mass or (v==mass and c<cost):best,bb,mass,cost=U,b,v,c
    if allow_exact and size_of(S)<=cap:
        consider(S.weights,None)
        # Exact mass is already maximal. Canonical dyadic alternative may
        # save actual state bytes if all lower coordinates are dyadic.
        den=[p.denominator for p in S.weights.values()]
        if den and all(not d&(d-1)for d in den):
            b=max(d.bit_length()-1 for d in den)
            if b<=B and size_of(S,b)<=cap:consider(S.weights,b)
        return dict(status='optimum',state=best,bits=bb,wire=pack(best,bb),wire_bytes=cost,retained=mass,upper=mass,work=0,layouts=tested)
    if not S.weights or cap==0:
        return dict(status='optimum',state=best,bits=bb,wire=b'',wire_bytes=0,retained=F(0),upper=F(0),work=0,layouts=0)
    def dp(m,A,b):
        """Forced maximum retained depth m, exact count/cost knapsack."""
        if not A.get(m):return
        h=base_size(S.order[:m],b);r=record_size(m,A[m],b)
        if h+uvlen(1)+r>cap:return
        D={(1,r):(A[m],(m,))}
        for k,p in sorted(A.items()):
            if k==m or not p:continue
            c=record_size(k,p,b);E=dict(D)
            for (n,d),(v,J)in D.items():
                W.step();q=n+1,d+c
                if h+uvlen(q[0])+q[1]>cap:continue
                z=v+p
                if q not in E or z>E[q][0]:E[q]=z,J+(k,)
            D=E
        key=max(D,key=lambda q:(D[q][0],-(h+uvlen(q[0])+q[1])))
        consider({k:A[k]for k in D[key][1]},b)
    done=True
    try:
        for m in sorted(S.weights):
            A={k:p for k,p in S.weights.items()if k<=m}
            W.step()
            if allow_exact:dp(m,A,None)
            if B<0:continue
            # For any selected subset with actual max depth m, count n and
            # total depth varint cost c, its largest fitting bitwidth is
            # enough: downward dyadic approximations monotone with width.
            # Derive all possible (n,c) without enumerating subsets.
            C={(1,uvlen(m))}
            for k in A:
                if k==m:continue
                E=set(C)
                for n,c in C:
                    W.step();E.add((n+1,c+uvlen(k)))
                C=E
            bits=set()
            raw=4+uvlen(m)+name_bytes(S.order[:m])
            for n,c in C:
                W.step()
                h=raw+uvlen(n)+c
                if h+1+n>cap:continue
                l=0;r=min(B,8*(cap-h)//n-1)
                while l<r:
                    W.step();b=(l+r+1)//2
                    if h+uvlen(b)+n*width(b)<=cap:l=b
                    else:r=b-1
                if h+uvlen(l)+n*width(l)<=cap:bits.add(l)
            for b in sorted(bits):
                W.step();D=1<<b;Q={}
                for k,p in A.items():
                    W.step();q=(p.numerator<<b)//p.denominator
                    if q:Q[k]=F(q,D)
                dp(m,Q,b)
    except Limit:done=False
    wire=pack(best,bb);u,b=unpack(wire);assert u==best and b==bb and len(wire)==cost
    return dict(status='optimum'if done else 'bounded',state=best,bits=bb,wire=wire,wire_bytes=cost,
                retained=mass,upper=mass if done else total(S.weights),work=W.used,layouts=tested)

if __name__=='__main__':
    import random,json,math,resource
    from time import perf_counter
    # Generic kernel: small dropped state, rare event hugely amplifies it.
    class K:
        def __init__(self,rows,dst=None,scale=F(1)):self.rows=rows;self.dst=dst;self.scale=scale
        def event(self,s,w,cl):return self.rows[s].both(w)[int(cl)]*self.scale
        def joint(self,s,w):return {s if self.dst is None else self.dst:self.event(s,w,True)}
    class C:
        def __init__(self,q,scale,dst):self.q=q;self.scale=scale;self.dst=dst
        def event(self,w,cl):return self.q.both(w)[int(cl)]*self.scale
        def joint(self,w):return {self.dst:self.event(w,True)}
    delta=F(1,100);B=L.Finite({b'a':F(1,2),b'ab':F(1,2)})
    Q0=L.Finite({b'a':1-delta**2,b'ab':delta**2});Q1=L.Finite({b'ab':F(1)})
    G=GenericStep({0:1-delta},K({0:Q0,1:Q1}),C(B,F(0),0),F(0),B)
    true=(1-delta)*delta**2+delta;l,h=G.output.bounds(b'ab',True);assert l<=true<=h
    z,I=G.observe(b'ab');assert z[0]<F(1,100) and z[0]<=(1-delta)*delta**2/true
    assert G.output.TV()==delta
    # Common reset recovers full normalized state even from unknown posterior.
    G2=GenericStep(None,K({0:B,1:B},0),C(B,F(1),0),F(1),B)
    assert G2.output.TV()==0 and G2.output.bounds(b'a',True)==(F(1,2),F(1,2))
    A,I=G2.observe(b'a');assert A=={0:F(1)}and I==(F(1,2),F(1,2))
    checks=5
    # Exact sparse state/bitwidth selector vs every subset/ticket precision on
    # small variable-name physical budgets. No data, actual wire sizes.
    r=random.Random(313)
    for it in range(32):
        n=1+r.randrange(4);O=tuple(bytes([65+i])*(1+r.randrange(3))for i in range(n))
        w=[1+r.randrange(12)for k in range(n+1)];d=sum(w)+r.randrange(8)
        S=LowerRank(O,{k:F(v,d)for k,v in enumerate(w)})
        cap=8+r.randrange(28);MB=12;allow=bool(it%2)
        a=select(S,cap,max_bits=MB,allow_exact=allow);assert a['status']=='optimum'and len(a['wire'])<=cap
        best=F(0)
        for m in range(1,1<<(n+1)):
            A={k:p for k,p in S.weights.items()if m>>k&1}
            U=LowerRank(O[:max(A)],A)
            if allow and size_of(U)<=cap:best=max(best,total(A))
            for b in range(MB+1):
                D=1<<b;B0={k:F((p.numerator<<b)//p.denominator,D)for k,p in A.items()}
                B0={k:p for k,p in B0.items()if p};V=LowerRank(O[:max(B0,default=0)],B0)
                if size_of(V,b)<=cap:best=max(best,total(B0))
        assert a['retained']==best and unpack(a['wire'])[0]==a['state'];checks+=1
    a=select(S,12,max_work=0,allow_exact=False);assert a['retained']<=a['upper'] and a['wire_bytes']<=12
    checks+=1
    # Actual raw identity payload itself may forbid keeping deep states.
    O=tuple(bytes([65+i])*20 for i in range(5))
    S=LowerRank(O,{0:F(1,4),1:F(1,4),5:F(1,2)})
    payload=select(S,40)
    assert len(payload['state'].order)==1 and payload['retained']==F(1,2) and payload['wire_bytes']<=40
    checks+=1
    # Full finite lexical reference, deterministic observed raw fixture with
    # genuine common reset and positive emission reserve. Compare ordinary
    # quantized normalized posterior using same actual persistent byte cap.
    W=(b'a',b'ab',b'aa',b'b',b'ba',b'bb',b'c',b'')
    D0={w:F(i+1,36)for i,w in enumerate(W)};D1={w:F(8-i,36)for i,w in enumerate(W)}
    src=(L.Finite(D0),L.Finite(D1));reserve=F(1,4);cap=44
    def emission(k,o):
        f=F(1+(k%2),4)
        return [(0,'all',reserve,'base'),(1,'fresh',f,'fresh'),(0,'alias',1-reserve-f,'alias')]
    def normal_round(S,b):
        D=1<<b;m=total(S.weights);assert m
        A={k:p/m*D for k,p in S.weights.items()};N={k:p.numerator//p.denominator for k,p in A.items()}
        rem=D-sum(N.values())
        for k in sorted(A,key=lambda k:(A[k]-N[k],-k),reverse=True)[:rem]:N[k]+=1
        A={k:F(p,D)for k,p in N.items()if p};assert total(A)==1
        return L.RankState(S.order[:max(A)],A)
    def naive_select(X):
        S=LowerRank(X.order,X.alpha)
        if size_of(S)<=cap:return X,pack(S)
        a=select(S,cap,allow_exact=False)
        if not a['retained']:
            Z=L.RankState.empty();return Z,pack(LowerRank(Z.order,Z.alpha))
        Z=normal_round(a['state'],a['bits'])
        wire=pack(LowerRank(Z.order,Z.alpha),a['bits']);assert len(wire)<=cap
        return Z,wire
    X=L.RankState.empty();Y=LowerRank.empty();N=L.RankState.empty()
    trueprod=loprod=hiprod=approxprod=naiveprod=F(1)
    logs=[];et=bt=nt=0.;mx=mxn=F(0);boundmax=F(0);worst_names=0;fullnames=0;fullwire=0;maxwire=0;nwire=0;work=0;hard=[];name_savings=0;verify_time=0.
    obs=(W*4)+W[:4]
    for t,word in enumerate(obs):
        rho=F(1)if t in (10,25)else F(1,5)
        def retention(k,o):
            h=rho+(1-rho)*F(k%3,5)
            return [(0,h,'reset'),(k,1-h,'stay')]
        a=perf_counter();P=L.Prepared(X,src,retention,emission);law={w:P.law(w,True)for w in W};X1,z,_=P.observe(word)
        et+=perf_counter()-a
        a=perf_counter();S=RankStep(None if rho==1 else Y,src,retention,emission,rho,reserve=reserve)
        O=S.output;Q={w:O.approximate(w,True)for w in W}
        Y1,I,meta=S.observe(word,cap=cap);bt+=perf_counter()-a
        a=perf_counter();assert total(Q)==total(law)==1
        tv=sum((abs(law[w]-Q[w])for w in W),F(0))/2;assert tv<=O.TV()
        for w in W:
            l,u=O.bounds(w,True);assert l<=law[w]<=u;checks+=1
        for p in (b'',b'a',b'b'):
            p0=P.law(p,False);q0=O.approximate(p,False)
            if p0 and q0:
                tvp=sum((abs(law[w]/p0-Q[w]/q0)for w in W if w.startswith(p)),F(0))/2
                assert tvp<=O.conditional_TV(p)
                for w in W:
                    if w.startswith(p):
                        l,u=O.conditional_bounds(w,True,p);assert l<=law[w]/p0<=u
                q=O.next_law(p);assert q is not None and q[0]+sum(q[1])==1;checks+=1
        l,h=I;assert l<=z<=h and Y1 is not None
        assert len(meta['wire'])<=cap and meta['status']=='optimum'
        assert all(p<=X1.concrete().get(k,F(0))for k,p in Y1.concrete().items())
        verify_time+=perf_counter()-a
        a=perf_counter();P0=L.Prepared(N,src,retention,emission);naive={w:P0.law(w,True)for w in W};N1,v,_=P0.observe(word)
        ntv=sum((abs(law[w]-naive[w])for w in W),F(0))/2
        N1,nc=naive_select(N1);assert len(nc)<=cap
        nt+=perf_counter()-a
        if rho==1:
            assert O.TV()==0 and Q==law and I==(z,z);hard.append(dict(t=t,pre_residual=str(Y.residual),post_residual=str(Y1.residual)))
        trueprod*=z;loprod*=l;hiprod*=h;approxprod*=Q[word];naiveprod*=v
        assert loprod<=trueprod<=hiprod
        mx=max(mx,tv);mxn=max(mxn,ntv);boundmax=max(boundmax,O.TV())
        name_savings=max(name_savings,len(X1.order)-len(Y1.order));worst_names=max(worst_names,len(Y1.order));fullnames=max(fullnames,len(X1.order));fullwire=max(fullwire,size_of(LowerRank(X1.order,X1.alpha)))
        maxwire=max(maxwire,len(meta['wire']));nwire=max(nwire,len(nc));work+=meta.get('work',0)
        logs.append((float(tv),float(ntv),float(O.TV())));X,Y,N=X1,Y1,N1;checks+=3
    # Exact fallback from actual state checkpoint, not fake restoration of
    # omitted names. Same candidate without physical clipping is exact.
    p=L.Prepared(X,src,retention,emission);s=RankStep(LowerRank(X.order,X.alpha),src,retention,emission,rho,reserve=reserve)
    A,z,_=s.observe(W[0]);B,z0,_=p.observe(W[0]);assert A.weights==B.alpha and z==(z0,z0)
    checks+=1
    def log(q):return math.log(q.numerator)-math.log(q.denominator)if q else -math.inf
    print(json.dumps(dict(checks=checks,rare_event_true=str(true),rare_event_naive=str(delta**2),resync_exact=True,
     events=len(obs),cap_bytes=cap,max_full_wire=fullwire,max_bounded_wire=maxwire,max_naive_wire=nwire,
     max_full_names=fullnames,max_bounded_names=worst_names,max_name_savings=name_savings,
     explicit_identity_payload_control=dict(full_names=5,retained_names=len(payload['state'].order),cap=40,wire=payload['wire_bytes']),max_actual_TV=float(mx),max_naive_TV=float(mxn),
     max_certificate_V=float(boundmax),mean_actual_TV=sum(x[0]for x in logs)/len(logs),
     mean_naive_TV=sum(x[1]for x in logs)/len(logs),mean_certificate_TV=sum(x[2]for x in logs)/len(logs),
     exact_log=log(trueprod),true_log_interval=[log(loprod),log(hiprod)],approx_log=log(approxprod),naive_log=log(naiveprod),
     hard_reset=hard,exact_seconds=et,bounded_seconds=bt,naive_seconds=nt,verification_seconds=verify_time,selector_work=work,maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
