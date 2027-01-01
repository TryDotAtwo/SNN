"""Positive directed online field arithmetic for actual JMR/JXA.

No new model, parser, PPM observer or fit. A Session temporarily
owns the input frontier of actual jmr_online.Reader at field start.
All positive paths keep a common EXACT decimal power gauge; never
normalize uncertain posterior boxes separately. Whole field mass
telescopes before STOP, not product of uncertain conditionals.
Exact fallback replays grammar from exact origin and actual saved
old target p's within this field, NEVER replays old PPM history.
"""
from decimal import Decimal as D,Context,ROUND_FLOOR,ROUND_CEILING,MAX_EMAX,MIN_EMIN,MAX_PREC,DecimalException
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
from jmr_online import BAS,END,STOP,nbytes,qbytes,Closure,mass,Refused

ZERO=(D(0),D(0));ONE=(D(1),D(1));HALF=(D("0.5"),D("0.5"))

class Arithmetic:
    def __init__(self,p):
        if type(p)is not int or not 1<=p<=MAX_PREC:raise ValueError("actual directed decimal precision")
        self.p=p;self.lo=Context(prec=p,rounding=ROUND_FLOOR,Emin=MIN_EMIN,Emax=MAX_EMAX,clamp=0)
        self.hi=Context(prec=p,rounding=ROUND_CEILING,Emin=MIN_EMIN,Emax=MAX_EMAX,clamp=0)
        # Listed mantissa+exponent payload, not Decimal object RSS.
        self.cell=2*((4*p+7)//8+8)
    def check(self,a,b):
        if not a.is_finite()or not b.is_finite()or a<0 or a>b:raise Refused("actual directed positive arithmetic enclosure")
        return a,b
    def integer(self,n):
        if type(n)is not int or n<0:raise ValueError("actual nonnegative scalar")
        d=D(n);return d,d
    def q(self,x):
        x=F(x)
        if x<0:raise ValueError("actual nonnegative exact rational")
        a=D(x.numerator);b=D(x.denominator)
        try:return self.check(self.lo.divide(a,b),self.hi.divide(a,b))
        except DecimalException as e:raise Refused("actual directed rational conversion")from e
    def add(self,x,y):
        try:return self.check(self.lo.add(x[0],y[0]),self.hi.add(x[1],y[1]))
        except DecimalException as e:raise Refused("actual directed positive sum")from e
    def mul(self,x,y):
        try:return self.check(self.lo.multiply(x[0],y[0]),self.hi.multiply(x[1],y[1]))
        except DecimalException as e:raise Refused("actual directed positive product")from e
    def div(self,x,y):
        if y[0]<=0:raise Refused("actual positive directed divisor unresolved")
        try:return self.check(self.lo.divide(x[0],y[1]),self.hi.divide(x[1],y[0]))
        except DecimalException as e:raise Refused("actual directed positive quotient")from e
    def scale(self,x,k):
        # Exact mathematical common 10**k gauge, endpoints rounded
        # outward if finite decimal exponent arithmetic needs it.
        try:return self.check(self.lo.scaleb(x[0],k),self.hi.scaleb(x[1],k))
        except DecimalException as e:raise Refused("actual directed common gauge extent")from e
    def clip(self,x):
        # Actual probability known in [0,1] analytically.
        return self.check(max(D(0),x[0]),min(D(1),x[1]))

class Bank:
    def __init__(self,A,L,other=lambda:0):
        self.A=A;self.L=L;self.D={};self.named=0;self.other=other
    def add(self,k,q):
        if q[1]<=0:return
        if k in self.D:z=0;q=self.A.add(self.D[k],q)
        else:z=16+8*len(k)+self.A.cell
        self.L.check(1,self.named+self.other()+z,"actual directed frontier record")
        self.D[k]=q;self.named+=z
    def get(self,k):return self.D.get(k,ZERO)

def total(V,T,A,L,extra=0):
    z=ZERO
    for k,q in V.D.items():
        L.check(1,extra,"actual directed ready mass")
        if k[0]==3:q=A.mul(q,A.integer(T.total[k[2]]-T.term[k[2]]))
        z=A.add(z,q)
    return z

class Field:
    """Immutable actual grammar/length rows for this field; cache
    their directed scalar probabilities once. No future update."""
    def __init__(self,r,A):
        self.r=r;self.P=r.C;self.G=r.G;self.T=None if r.G is None else r.G.trie
        self.j=r.phase;self.A=A;self.L=r.L
        a,b=r.M.P.length[self.j];self.base=(A.q(F(a,a+b)),A.q(F(b,a+b)))
        self.t=();self.d=();self.capture=ZERO
        if self.G is not None:
            t,d=self.G.rows[self.j];s=sum(t);q=sum(d)
            self.t=tuple(A.q(F(x,s))for x in t);self.d=tuple(A.q(F(x,q))for x in d)
            self.capture=A.q(F(1,1+self.T.total[0]))
        self.named=(3+len(self.t)+len(self.d))*A.cell

class DC:
    """Same topological epsilon program as owner's exact Closure,
    but positive BOX linear weights, no uncertain normalization."""
    def __init__(self,F):
        self.F=F;self.A=F.A;self.L=F.L
        self.V=Bank(F.A,F.L);self.E=Bank(F.A,F.L)
        self.V.other=lambda:self.E.named;self.E.other=lambda:self.V.named
    def gate(self,i,q):self.E.add((i,),q)
    def atom(self,g,i,q):
        if q[1]<=0:return
        T=self.F.T;t=T.term[i]
        if t:self.gate(g,self.A.mul(q,self.A.integer(t)))
        if T.total[i]>t:self.V.add((3,g,i),q)
    def raw(self,g,q):
        q=self.A.mul(q,HALF);self.gate(g,q);self.V.add((1,g),q)
    def lit(self,i,k,g,q):
        if q[1]<=0:return
        if k==len(self.F.P.words[i]):self.gate(g,q)
        else:self.V.add((2,i,k,g),q)
    def base(self,q):
        a,b=self.F.base;self.V.add(END,self.A.mul(q,a));self.V.add(BAS,self.A.mul(q,b))
    def close(self):
        F=self.F;P=F.P;A=self.A
        if P is not None:
            for i in range(len(P.gates)):
                self.L.check(1,self.V.named+self.E.named,"actual directed acyclic epsilon gate")
                q=self.E.get((i,))
                if q[1]<=0:continue
                if i==0:
                    for g,w in zip(P.starts,F.t):self.gate(g,A.mul(q,w))
                elif i==P.end:
                    self.V.add(END,A.mul(q,F.d[0]))
                    for w,s in zip(P.delims[F.j],F.d[1:]):self.lit(w,0,0,A.mul(q,s))
                else:
                    kind,w,g=P.gates[i]
                    if kind==0:self.lit(w,0,g,q)
                    else:
                        z=A.mul(q,F.capture);self.raw(g,z);self.atom(g,0,z)
        z=total(self.V,F.T,A,self.L,self.V.named+self.E.named)
        if z[1]<=0:raise Refused("actual directed prefix mass unresolved")
        self.V.other=lambda:0
        return self.V,z

def transition(F,V,y,p):
    C=DC(F);A=F.A;L=F.L
    for k,q in V.D.items():
        L.check(1,C.V.named+C.E.named,"actual directed ready transition")
        t=k[0]
        if t==0:C.base(q)
        elif t==1:C.raw(k[1],q)
        elif t==2:
            _,w,i,g=k
            if F.P.words[w][i]==y:C.lit(w,i+1,g,A.div(q,p))
        elif t==3:
            _,g,i=k;v=F.T.children[i].get(y)
            if v is not None:C.atom(g,v,A.div(q,p))
    return C.close()

def rescale(V,z,gauge,A,L):
    # Scale every coefficient by one common mathematical power.
    # No division by uncertain normalizer. Preserve true unscaled
    # state = scaled state * 10**gauge.
    k=-z[1].adjusted()
    for j in V.D:
        L.check(1,V.named,"actual directed common frontier gauge")
        V.D[j]=A.scale(V.D[j],k)
    return gauge-k,A.scale(z,k)

def product_scale(x,e,y,A):
    z=A.mul(x,y)
    if z[1]<=0:raise Refused("actual directed old path product unresolved")
    k=-z[1].adjusted();return A.scale(z,k),e-k

def exact_transition(r,V,y,p,extra):
    """The owner's actual exact Closure; only observed p is passed
    instead of querying/replaying the already advanced old PPM."""
    L=r.L;C=Closure(r.C,r.G,L,r.phase,extra);T=None if r.G is None else r.G.trie
    for k,q in V.D.items():
        L.check(1,C.V.named+C.E.named+extra,"actual exact fallback ready transition")
        t=k[0]
        if t==0:C.base(q,r.M.P)
        elif t==1:C.raw(k[1],q)
        elif t==2:
            _,w,i,g=k
            if r.C.words[w][i]==y:C.lit(w,i+1,g,L.div(q,p))
        elif t==3:
            _,g,i=k;v=T.children[i].get(y)
            if v is not None:C.atom(g,v,L.div(q,p))
    H,z=C.close();return H,L.mul(p,z)

def decimal_fraction(x,L):
    # Decimal conversion must obey actual integer limit. A compact
    # exponent alone is not permission to allocate a huge bigint.
    if x.is_zero():return F(0)
    t=x.as_tuple();n=len(t.digits);e=t.exponent
    if 4*(n+max(0,e))>L.bits or 4*max(0,-e)>L.bits:
        raise Refused("actual explicit decimal endpoint limb extent")
    return L.q(F(x))

class Session:
    """Field-boundary scoring companion, source-ready same-law.

    An exact origin is retained and each actually observed old p
    saved once (bounded current-field history only). PPM state is
    advanced exactly once per observed input byte. No answer bytes
    or known target length in this Session. stop returns directed
    whole stopped field mass (or exact fallback) then invokes
    owner's deterministic internal STOP effect once.
    """
    def __init__(self,r,precision,error=None):
        r.ready()
        if r.phase not in(0,1)or r.prefix or r.V is None or not hasattr(r,"_commit_stop"):
            raise ValueError("actual directed field-boundary reader contract")
        self.r=r;self.L=r.L;self.A=Arithmetic(precision);self.F=Field(r,self.A);self.origin=r.V
        self.external=r.external;self.history=[];self.history_named=0;self.gauge=0
        self.prod=ONE;self.prod_exp=0;self.Z=ONE;self.done=False;self.exact_mode=False;self.exact_product=None;self.stats=Counter()
        self.error=None if error is None else F(error)
        if self.error is not None and self.error<=0:raise ValueError("actual directed field error contract")
        V=Bank(self.A,self.L,lambda:self.F.named)
        for k,q in self.origin.D.items():V.add(k,self.A.q(q))
        self.V=V
        ext=self.external+self.named
        self.L.check(0,self.named-self.origin.named,'actual directed field transaction admission')
        r.V=None;r.external=ext
    @property
    def named(self):
        return (0 if self.F is None else self.F.named)+(0 if self.origin is None else self.origin.named)+(0 if self.V is None else self.V.named)+self.history_named+2*self.A.cell+nbytes(self.gauge)+nbytes(self.prod_exp)+(0 if self.exact_product is None else qbytes(self.exact_product))
    def sync(self):
        self.r.external=self.external+self.named;self.r.ready()
    def ready(self):
        if self.done:raise Refused('actual directed field already committed')
        self.sync()
    def observe(self,y,p=None):
        self.ready();r=self.r;L=self.L;A=self.A
        if type(y)is not int or not 0<=y<256:raise ValueError("actual observed input byte")
        p=r.old(y)if p is None else L.q(p)
        # Optional supplied p must be actual selected old query at
        # this exact state; owner driver verifies and passes it.
        # If not cached, bind by exact target query before mutation.
        if r.oldtarget is None or r.oldtarget[0]!=y:
            actual=r.old(y)
            if actual!=p:raise ValueError("actual selected old probability binding")
        elif r.oldtarget[1]!=p:raise ValueError("actual selected old cache binding")
        if not 0<p<=1:raise ValueError("actual positive old byte probability")
        if self.exact_mode:
            q=r.observe(y)
            try:self.exact_product=L.mul(self.exact_product,q)
            except BaseException:self.done=True;raise
            r.external=self.external+self.named;return q
        failed=False;V=None
        try:
            Q=A.q(p);old=self.Z
            V,z=transition(self.F,self.V,y,Q)
            if old[0]<=0:qi=(D(0),D(1));self.stats["unresolved_prefix_denominator"]+=1
            else:qi=A.clip(A.mul(Q,A.div(z,old)))
            gauge,GZ=rescale(V,z,self.gauge,A,L);prod,pe=product_scale(self.prod,self.prod_exp,Q,A)
            h=16+qbytes(p);extra=V.named+h+1+2*A.cell+nbytes(gauge)+nbytes(pe)
            L.check(0,extra,"actual directed next frontier/history admission")
        except Refused:failed=True
        if failed:
            # Exception traceback and tentative frontier must be
            # released before admitting exact reconstruction.
            V=None
            # All failures here precede the actual old byte update.
            # Drop unneeded directed state, reconstruct the exact
            # same prefix with saved p's, then commit once.
            L.check();self.to_exact();r.record("directed_midfield_exact_fallbacks")
            q=r.observe(y)
            try:self.exact_product=L.mul(self.exact_product,q)
            except BaseException:self.done=True;raise
            r.external=self.external+self.named;return q
        self.history.append(p)
        try:r.prefix.append(y)
        except BaseException:self.history.pop();raise
        try:r.P.observe(y,extra)
        except BaseException:
            r.prefix.pop();self.history.pop();r.poison=True;raise
        self.V=V;self.gauge=gauge;self.Z=GZ;self.prod=prod;self.prod_exp=pe;self.history_named+=h
        r.oldrow=None;r.oldtarget=None;r.external=self.external+self.named
        r.record('input_bytes');r.record('directed_input_bytes')
        return qi
    def law(self):
        """Actual prefix marginal enclosure. Returned intervals
        are NOT a substitute normalized midpoint probability row.
        Exact generation can reconstruct same state if unresolved."""
        self.ready();A=self.A;L=self.L;r=self.r
        if self.exact_mode:return tuple(A.clip(A.q(p))for p in r.law())
        z=self.Z
        if z[0]<=0:return tuple((D(0),D(1))for _ in range(257))
        raw=ZERO;C={}
        for k,q in self.V.D.items():
            L.check(1,len(C)*(16+A.cell),"actual directed correction query")
            t=k[0]
            if t in(0,1):raw=A.add(raw,q)
            elif t==2:
                y=self.F.P.words[k[1]][k[2]];C[y]=A.add(C.get(y,ZERO),q)
            elif t==3:
                for y,v in self.F.T.children[k[2]].items():
                    C[y]=A.add(C.get(y,ZERO),A.mul(q,A.integer(self.F.T.total[v])))
        B=r.old()if raw[1]>0 else (F(0),)*256
        Q=tuple(A.clip(A.div(A.add(A.mul(raw,A.q(p)),C.get(y,ZERO)),z))for y,p in enumerate(B))+(A.clip(A.div(self.V.get(END),z)),)
        L.check(257,(len(C)+257)*(16+A.cell),"actual directed prefix law enclosure")
        return Q
    def certified_greedy(self):
        """Only return a winner already certified by actual bounds.
        None -> exact fallback/explicit unresolved, never midpoint."""
        Q=self.law();j=max(range(257),key=lambda y:(Q[y][0],-y))
        if all(y==j or Q[j][0]>Q[y][1]or Q[j][0]==Q[y][1]and j<y for y in range(257)):return j
        return None
    def exact(self):
        """Reconstruct exact normalized prefix state and exact
        product of prefix conditionals. No second old observer.
        Reader grammar rows still frozen UNTIL STOP here."""
        self.ready();r=self.r;L=self.L
        if self.exact_mode:return r.V,self.exact_product
        V=self.origin;z=F(1)
        if len(self.history)!=len(r.prefix):raise ArithmeticError("actual fallback field history alignment")
        for y,p in zip(r.prefix,self.history):
            V,q=exact_transition(r,V,y,p,(0 if V is self.origin else V.named)+qbytes(z))
            z=L.mul(z,q)
        return V,z

    def to_exact(self):
        """Release directed packet before exact replay; retain
        exact origin and p history only. Explicit fail-stop if
        even fallback cannot fit. Same actual causal PPM state."""
        if self.exact_mode:return self.r
        self.ready();r=self.r;t=perf_counter()
        self.V=None;self.F=None
        try:
            self.sync();V,z=self.exact()
            # Publish full reconstructed state, no old replay.
            self.origin=None;self.history.clear();self.history_named=0
            self.exact_product=z;self.exact_mode=True;r.V=V
            r.external=self.external+self.named
        except BaseException:
            r.poison=True;raise
        r.record("directed_exact_switch_seconds",perf_counter()-t)
        return r
    def whole_box(self):
        # Telescoping true prefix product, including field STOP.
        # No multiplication of perbyte conditional interval ratios.
        x=self.A.mul(self.prod,self.V.get(END))
        x=self.A.scale(x,self.prod_exp+self.gauge)
        return self.A.clip(x)
    def stop(self):
        self.ready();r=self.r;L=self.L;t=perf_counter();x=None
        if self.exact_mode:
            q=r.probability(STOP);x=L.mul(self.exact_product,q)
            if not x:raise Refused('actual positive exact fallback STOP')
            r.external+=qbytes(x);r.ready();r._commit_stop();self.finish();return x
        try:
            b=self.whole_box();lo,hi=(decimal_fraction(q,L)for q in b);x=(lo,hi)
        except Refused:lo,hi=F(0),F(1)
        # log2(hi/lo)<=2*(hi-lo)/lo since ln2>=1/2.
        # Exact fallback if actual field error contract cannot close.
        if lo<=0 or self.error is not None and 2*(hi-lo)>self.error*lo:
            self.to_exact();q=L.mul(self.exact_product,r.V.get(END))
            if not q or x is not None and not x[0]<=q<=x[1]:raise ArithmeticError('actual directed/exact fallback whole field')
            x=q;r.record('directed_exact_fallback_fields');r.record('directed_exact_fallback_seconds',perf_counter()-t)
        require_positive=x[0]>0 if type(x)is tuple else x>0
        if not require_positive:raise Refused("actual positive directed STOP unresolved")
        # q_STOP>0 follows from positive whole stopped mass and
        # actual positive earlier prefix. Owner effect is exact.
        r.external+=sum(qbytes(q)for q in x)if type(x)is tuple else qbytes(x)
        r.ready();r._commit_stop();self.finish();return x
    def finish(self):
        # Release retained packets before removing their named
        # external charge, and no fallible deadline after STOP.
        self.done=True;self.origin=None;self.V=None;self.F=None;self.history.clear();self.history_named=0;self.exact_product=None
        self.r.external=self.external;self.r.record('directed_complete_fields')

