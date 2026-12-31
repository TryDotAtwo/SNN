"""Exact affine/rational-polynomial latent execution observer.
No fitted algebra or corpus parser here: actual operations and raw emitter
must be supplied by a learner. Finite acyclic independent-slot semantics.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from itertools import product
from math import lcm,prod
import random

@dataclass(frozen=True)
class Poly:
    weight:F
    children:tuple
    terms:tuple  # (rational coefficient, exponent tuple by independent slot)
    ops:int=0

@dataclass(frozen=True)
class Native:
    children:tuple
    terms:tuple # integral coeff, exponent tuple
    mass:int
    ops:int

def mulrange(a,b):
    v=[x*y for x in a for y in b];return min(v),max(v)
def powrange(a,n):
    if not n:return (1,1)
    l,u=a
    if n&1:return l**n,u**n
    return (0 if l<=0<=u else min(l**n,u**n),max(l**n,u**n))
def polyrange(terms,ranges):
    L=U=0
    for c,exp in terms:
        a=(c,c)
        for r,k in zip(ranges,exp):a=mulrange(a,powrange(r,k))
        L+=a[0];U+=a[1]
    return L,U

def affine_coeff(terms,k):
    b=0;a=[0]*k
    for c,exp in terms:
        d=sum(exp)
        if d==0:b+=c
        elif d==1:a[exp.index(1)]+=c
        else:return None
    return b,tuple(a)

class Program:
    def __init__(self,G,maxops=2):
        assert G and isinstance(maxops,int) and maxops>=0
        self.maxops=maxops;self.native=[];self.D=[];self.P=[];self.ranges=[];self.Z=[];self.derivs=[]
        for i,es in enumerate(G):
            prep=[];D=P=1
            for e in es:
                assert isinstance(e.weight,(int,F)) and e.weight>=0 and isinstance(e.ops,int) and e.ops>=0 and all(isinstance(j,int) and 0<=j<i for j in e.children)
                if not e.weight or any(self.ranges[j] is None for j in e.children):continue
                terms=defaultdict(F)
                for c,exp in e.terms:
                    assert isinstance(c,(int,F)) and len(exp)==len(e.children) and all(isinstance(n,int) and n>=0 for n in exp)
                    c=F(c)/prod(self.D[j]**n for j,n in zip(e.children,exp))
                    terms[tuple(exp)]+=c
                terms={a:c for a,c in terms.items() if c}
                for c in terms.values():D=lcm(D,c.denominator)
                den=F(e.weight).denominator*prod(self.P[j] for j in e.children);P=lcm(P,den)
                prep.append((e,terms))
            self.D.append(D);self.P.append(P)
            out=[];bounds=[];counts=[0]*(maxops+1);num=0
            for e,terms in prep:
                def integral(x):
                    assert F(x).denominator==1
                    return F(x).numerator
                t=tuple((integral(c*D),a) for a,c in terms.items())
                w=integral(F(e.weight)*P/prod(self.P[j] for j in e.children))
                out.append(Native(e.children,t,w,e.ops))
                bounds.append(polyrange(t,[self.ranges[j] for j in e.children]))
                num+=prod(self.derivs[j] for j in e.children)
                # Exact structural integer mass scaling, saturated count.
                acc=[0]*(maxops+1);acc[min(maxops,e.ops)]=w
                for j in e.children:
                    nex=[0]*(maxops+1)
                    for a,u in enumerate(acc):
                        for b,v in enumerate(self.Z[j]):nex[min(maxops,a+b)]+=u*v
                    acc=nex
                counts=[a+b for a,b in zip(counts,acc)]
            self.native.append(tuple(out))
            self.ranges.append((min(a for a,b in bounds),max(b for a,b in bounds)) if bounds else None)
            self.Z.append(tuple(counts));self.derivs.append(num)
    def support_bound(self,i,M):
        r=self.ranges[i]
        if r is None:return 0
        n=min(r[1]-r[0]+1,self.derivs[i])
        if M is not None:n=min(n,M)
        # count-state product, also number actual derivations.
        return min(n*(self.maxops+1),self.derivs[i])
    def work_bound(self,M,affine=True):
        # Conservative *tuple combination* count only. No CPU/memory/bit bound.
        # Affine intermediate supports can be larger than final node range;
        # use full product bound (or residue×count cap) during convolution.
        H=[self.support_bound(i,M) for i in range(len(self.native))]
        total=0
        for es in self.native:
            for e in es:
                if affine and affine_coeff(e.terms,len(e.children)) is not None:
                    if not e.children:total+=1;continue
                    h=1
                    for j in e.children:
                        total+=h*H[j];h*=H[j]
                        if M is not None:h=min(h,M*(self.maxops+1))
                else:total+=prod(H[j] for j in e.children)
        return total
    def evaluate(self,M=None,entry_cap=None,work_cap=None,affine=True):
        assert M is None or isinstance(M,int) and M>0
        assert entry_cap is None or entry_cap>=0
        assert work_cap is None or work_cap>=0
        K=self.maxops;tables=[];work=0;drops=0;peak=0
        canonical=lambda x:x if M is None else x%M
        def offer(tab,k,v,w):
            nonlocal drops,peak
            if not w:return
            tab[k,v]+=w
            if entry_cap is not None and len(tab)>entry_cap:
                q=min(tab,key=lambda x:(tab[x],x));tab.pop(q);drops+=1
            peak=max(peak,len(tab))
        def can_work():
            nonlocal work
            if work_cap is not None and work>=work_cap:return False
            work+=1;return True
        for i,es in enumerate(self.native):
            tab=defaultdict(int)
            for e in es:
                af=affine_coeff(e.terms,len(e.children)) if affine else None
                if af is not None:
                    b,a=af
                    if not e.children:
                        if can_work():offer(tab,min(K,e.ops),canonical(b),e.mass)
                        continue
                    cur={(min(K,e.ops),canonical(b)):e.mass}
                    for j,c in zip(e.children,a):
                        pushed=defaultdict(int)
                        for (k,x),w in tables[j].items():pushed[k,canonical(c*x)]+=w
                        nex=defaultdict(int)
                        for (k,x),w in cur.items():
                            for (l,y),u in pushed.items():
                                if not can_work():break
                                offer(nex,min(K,k+l),canonical(x+y),w*u)
                            if work_cap is not None and work>=work_cap:break
                        cur=nex
                    for (k,x),w in cur.items():offer(tab,k,x,w)
                else:
                    for combo in product(*(tuple(tables[j].items()) for j in e.children)):
                        if not can_work():break
                        k=min(K,e.ops+sum(q[0] for q,w in combo));xs=[q[1] for q,w in combo]
                        w=e.mass*prod(w for q,w in combo)
                        y=sum(c*prod(x**n for x,n in zip(xs,exp)) for c,exp in e.terms)
                        offer(tab,k,canonical(y),w)
            sums=[0]*(K+1)
            for (k,x),w in tab.items():sums[k]+=w
            assert all(a<=b for a,b in zip(sums,self.Z[i]))
            tables.append(dict(tab))
        return tables,{'tuple_products':work,'evictions':drops,'peak_entries_single_table':peak,
                       'retained_table_entries':sum(map(len,tables)),
                       'max_value_scale_bits':max(x.bit_length() for x in self.D),
                       'max_mass_scale_bits':max(x.bit_length() for x in self.P)}
    def equality_event(self,target):
        t=F(target)*self.D[-1]
        if t.denominator!=1:return []
        return [(t.numerator,t.numerator)]
    def event_mass(self,intervals,M=None,wanted=None,entry_cap=None,work_cap=None,affine=True):
        # intervals in SCALED root coordinate, union may overlap.
        wanted=self.maxops if wanted is None else wanted
        P=self.P[-1];z=self.Z[-1][wanted];Z=sum(self.Z[-1])
        if self.ranges[-1] is None or not z:return (F(0),F(0)),F(z,P),F(Z,P),{'tuple_products':0}
        L,U=self.ranges[-1];E=union_clipped(intervals,L,U)
        if not E:return (F(0),F(0)),F(z,P),F(Z,P),{'tuple_products':0}
        if E==[(L,U)]:return (F(z,P),F(z,P)),F(z,P),F(Z,P),{'tuple_products':0}
        C=complement(E,L,U);tables,meta=self.evaluate(M,entry_cap,work_cap,affine)
        lo=hi=ret=0
        for (k,x),w in tables[-1].items():
            if k!=wanted:continue
            ret+=w
            if M is None:
                if any(a<=x<=b for a,b in E):lo+=w;hi+=w
            else:
                if any(residue_exists(a,b,x,M) for a,b in E):hi+=w
                if not any(residue_exists(a,b,x,M) for a,b in C):lo+=w
        assert ret<=z and lo<=hi<=ret
        return (F(lo,P),F(hi+z-ret,P)),F(z,P),F(Z,P),meta
    def equality(self,target,**kw):
        return self.event_mass(self.equality_event(target),**kw)
    def choose_equality(self,target,tuple_budget=None,entry_cap=None,wanted=None):
        """Robust arithmetic-only selector. Budget counts tuple products, not
        all physical cost. Exact full values if admitted by bound; otherwise
        maximal admitted low-bit modulus refinement. No prior or magic base
        size; powers of two native and monotone under divisibility.
        """
        E=self.equality_event(target)
        if not E or self.ranges[-1] is None:return self.equality(target,wanted=wanted),{'backend':'structural'}
        x=E[0][0];L,U=self.ranges[-1]
        if not L<=x<=U:return self.equality(target,wanted=wanted),{'backend':'range-prune'}
        K=max(abs(L-x),abs(U-x)).bit_length();M=1<<K
        # M>max difference, including exact threshold 0→M1.
        a=self.work_bound(None);b=self.work_bound(M)
        if tuple_budget is None or min(a,b)<=tuple_budget:
            chosen=None if a<=b else M
        else:
            z=0;h=K
            while z<h:
                k=(z+h+1)//2
                if self.work_bound(1<<k)<=tuple_budget:z=k
                else:h=k-1
            chosen=1<<z
        value=self.equality(target,M=chosen,wanted=wanted,entry_cap=entry_cap,work_cap=tuple_budget)
        return value,{'backend':'native-exact' if chosen is None else 'modulus',
                      'modulus':chosen,'exact_event_partition':chosen is None or chosen>=M,
                      'estimated_tuple_bound':self.work_bound(chosen),
                      'fully_admitted_by_tuple_bound':tuple_budget is None or self.work_bound(chosen)<=tuple_budget,
                      'exact_result':value[0][0]==value[0][1]}

def union_clipped(A,L,U):
    out=[]
    for l,u in sorted((max(L,l),min(U,u)) for l,u in A if l<=u):
        if l>u:continue
        if out and l<=out[-1][1]+1:out[-1]=(out[-1][0],max(out[-1][1],u))
        else:out.append((l,u))
    return out
def complement(A,L,U):
    out=[];n=L
    for a,b in A:
        if n<a:out.append((n,a-1))
        n=b+1
    if n<=U:out.append((n,U))
    return out
def residue_exists(L,U,r,M):
    return (L-r+M-1)//M<=(U-r)//M

def literal(G,K=2):
    tab=[]
    for es in G:
        a=defaultdict(F)
        for e in es:
            for C in product(*(tuple(tab[j].items()) for j in e.children)):
                x=[q[1] for q,w in C];k=min(K,e.ops+sum(q[0] for q,w in C))
                y=sum(F(c)*prod(v**n for v,n in zip(x,exp)) for c,exp in e.terms)
                a[k,y]+=e.weight*prod(w for q,w in C)
        tab.append(dict(a))
    return tab

def controls():
    rng=random.Random(1);exact=bounded=selectors=0
    for _ in range(24):
        G=[(Poly(F(1,3),(),((F(-1,2),()),),0),Poly(F(2,3),(),((F(2,3),()),),0))]
        for i in range(1,4):
            es=[]
            for j in range(2):
                ch=tuple(rng.randrange(i) for k in range(rng.randrange(4)))
                terms=[(F(rng.randint(-2,2),rng.randint(1,3)),(0,)*len(ch))]
                for k in range(len(ch)):
                    e=[0]*len(ch);e[k]=rng.randint(1,2) if j else 1
                    terms.append((F(rng.randint(-2,2),rng.randint(1,3)),tuple(e)))
                es.append(Poly(F(1,2),ch,tuple(terms),j))
            G.append(tuple(es))
        P=Program(G);truth=literal(G)[-1]
        x,z=P.evaluate();y,_=P.evaluate(affine=False)
        assert x==y
        assert {(k,F(v,P.D[-1])):F(w,P.P[-1]) for (k,v),w in x[-1].items()}=={q:w for q,w in truth.items() if w}
        actual=sorted({t for k,t in truth});possible={actual[0],actual[len(actual)//2],actual[-1],F(17,19),F(0)}
        for t in possible:
            for k in (0,1,2):
                w=truth.get((k,t),F(0))
                z,*_=P.equality(t,wanted=k);assert z==(w,w);exact+=1
                for M in (1,2,8):
                    z,*_=P.equality(t,M=M,wanted=k,entry_cap=3);assert z[0]<=w<=z[1];bounded+=1
                (z,*_),meta=P.choose_equality(t,wanted=k);assert z==(w,w);selectors+=1
        for n in (0,1,3):
            z,*_=P.equality(F(0),work_cap=n,entry_cap=2)
            assert z[0]<=truth.get((2,F(0)),0)<=z[1]
    return {'exact_events':exact,'bounded_events':bounded,'selector_exact_events':selectors}

def integer_surface_intervals(y,complete,L,U,suffix=b''):
    """Exact union of integer intervals n in [L,U] for canonical signed
    decimal spelling str(n)+suffix in exact/prefix raw observer event.
    Digit lengths derived from finite value range, not an input cutoff.
    """
    if L>U:return []
    out=[]
    for negative in (False,True):
        a,b=(max(L,0),U) if not negative else (-min(U,-1),-L)
        if a>b:continue
        sign=b'-' if negative else b''
        if len(y)<len(sign):
            if not complete and sign.startswith(y):out.append((-b,-a) if negative else (a,b))
            continue
        if not y.startswith(sign):continue
        r=y[len(sign):]
        for k in range(1,len(str(b))+1):
            lower=max(a,10**(k-1) if k>1 else int(negative));upper=min(b,10**k-1)
            if lower>upper:continue
            if complete:
                if len(r)!=k+len(suffix) or r[k:]!=suffix:continue
                digits=r[:k]
                if not digits.isdigit() or (k>1 and digits.startswith(b'0')):continue
                lo=hi=int(digits)
            elif len(r)<=k:
                digits=r
                if digits and (not digits.isdigit() or (k>1 and digits.startswith(b'0'))):continue
                if digits:
                    n=int(digits);d=10**(k-len(digits));lo=n*d;hi=(n+1)*d-1
                else:lo=lower;hi=upper
            else:
                digits=r[:k]
                if not digits.isdigit() or (k>1 and digits.startswith(b'0')) or not suffix.startswith(r[k:]):continue
                lo=hi=int(digits)
            lo=max(lo,lower);hi=min(hi,upper)
            if lo<=hi:out.append((-hi,-lo) if negative else (lo,hi))
    return union_clipped(out,L,U)

@dataclass(frozen=True)
class RationalCodec:
    pre:bytes=b''
    suf:bytes=b'\n'
    def render(self,N,D):
        f=F(N,D);u=str(f.numerator).encode()
        if f.denominator!=1:u+=b'/'+str(f.denominator).encode()
        return self.pre+u+self.suf
    def alphabet(self):return tuple(sorted(set(self.pre+self.suf+b'-/0123456789')))
    def class_event(self,y,complete,r,M,L,U,D):
        """Boolean (all, any) raw event among bounded values of one class.
        Full exact M=None or M divisible by D (fixes gcd/reduced denom).
        """
        if M is None:
            w=self.render(r,D);a=w==y if complete else w.startswith(y)
            return a,a
        assert M%D==0 and 0<=r<M
        if not residue_exists(L,U,r,M):return False,False
        if len(y)<len(self.pre):
            a=not complete and self.pre.startswith(y)
            return a,a
        if not y.startswith(self.pre):return False,False
        from math import gcd
        g=gcd(r,D);d=D//g
        A=(L+g-1)//g;B=U//g
        rr=r//g;mm=M//g
        suffix=(b'/'+str(d).encode() if d!=1 else b'')+self.suf
        E=integer_surface_intervals(y[len(self.pre):],complete,A,B,suffix)
        upper=any(residue_exists(a,b,rr,mm) for a,b in E)
        lower=not any(residue_exists(a,b,rr,mm) for a,b in complement(E,A,B))
        return lower,upper

def codec_from_table(P,codec,y,complete,M,tab,wanted=None):
    wanted=P.maxops if wanted is None else wanted
    z=P.Z[-1][wanted];den=P.P[-1];lo=hi=ret=0
    if P.ranges[-1] is None or not z:return (F(0),F(0))
    L,U=P.ranges[-1];D=P.D[-1]
    for (k,r),w in tab.items():
        if k!=wanted:continue
        ret+=w;a,b=codec.class_event(y,complete,r,M,L,U,D)
        if a:lo+=w
        if b:hi+=w
    assert lo<=hi<=ret<=z
    return F(lo,den),F(hi+z-ret,den)

def codec_mass(P,codec,y,complete,M=None,wanted=None,entry_cap=None,work_cap=None):
    t,m=P.evaluate(M,entry_cap,work_cap);z=codec_from_table(P,codec,y,complete,M,t[-1],wanted)
    return z,m

def codec_extensions(P,codec,y,M=None,wanted=None,entry_cap=None,work_cap=None):
    # One semantic table, all prefix extension byte queries (including exact
    # ending probability). Interval bounds coupled via common omission;
    # only exact intervals have additive equality.
    t,m=P.evaluate(M,entry_cap,work_cap);tab=t[-1]
    prefix=codec_from_table(P,codec,y,False,M,tab,wanted)
    end=codec_from_table(P,codec,y,True,M,tab,wanted)
    nxt={b:codec_from_table(P,codec,y+bytes([b]),False,M,tab,wanted) for b in codec.alphabet()}
    if all(l==u for l,u in [prefix,end,*nxt.values()]):
        assert prefix[0]==end[0]+sum(v[0] for v in nxt.values())
    return prefix,end,nxt,m

def choose_codec_backend(P,tuple_budget=None):
    # M must be multiple of final D to fix reduced denominator. Exact
    # partition once M exceeds full scaled output interval width.
    if P.ranges[-1] is None:return None,{'backend':'no-support'}
    L,U=P.ranges[-1];D=P.D[-1];K=((U-L)//D).bit_length();M=D<<K
    a=P.work_bound(None);b=P.work_bound(M)
    if tuple_budget is None or min(a,b)<=tuple_budget:
        chosen=None if a<=b else M
    elif P.work_bound(D)>tuple_budget:
        chosen=None if a<=P.work_bound(D) else D
    else:
        lo=0;hi=K
        while lo<hi:
            k=(lo+hi+1)//2
            if P.work_bound(D<<k)<=tuple_budget:lo=k
            else:hi=k-1
        chosen=D<<lo
    w=P.work_bound(chosen)
    return chosen,{'backend':'native-exact' if chosen is None else 'modulus',
                   'modulus':chosen,'fully_admitted_by_tuple_bound':tuple_budget is None or w<=tuple_budget,
                   'exact_event_partition':chosen is None or chosen>=M,'estimated_tuple_bound':w}

def codec_controls():
    # Check canonical decimal interval inversion and arbitrary rational
    # class gcd semantics against direct raw serialization, no data fitting.
    checks=0
    for L,U in [(-100,113),(-30,-1),(0,0),(0,80)]:
        for suffix in (b'\n',b'/12\n',b''):
            targets={b'',b'-',b'0',b'1',b'10',b'-1',b'2/',b'0\n',b'001',b'x'}
            for y in targets:
                for complete in (False,True):
                    E=integer_surface_intervals(y,complete,L,U,suffix)
                    a={n for l,u in E for n in range(l,u+1)}
                    b={n for n in range(L,U+1) if (str(n).encode()+suffix==y if complete else (str(n).encode()+suffix).startswith(y))}
                    assert a==b;checks+=1
    classes=0
    for D in (1,2,6,12):
        C=RationalCodec(b'  ',b'\n');L,U=-43,58
        targets={b'',b' ',b'  ',b'  -',b'  0',b'  1',b'  -1',b'  1/',b'  1/2',b'  0\n',b'  3/2\n',b'x'}
        for M in (D,2*D,8*D):
            for r in range(M):
                vals=[n for n in range(L,U+1) if n%M==r]
                if not vals:continue
                for y in targets:
                    for comp in (False,True):
                        a,b=C.class_event(y,comp,r,M,L,U,D)
                        vs=[C.render(n,D)==y if comp else C.render(n,D).startswith(y) for n in vals]
                        assert (a,b)==(all(vs),any(vs));classes+=1
    # Small true correlated shared draw affine output; exact extension mass.
    G=[(Poly(F(1,2),(),((F(-1,2),()),)),Poly(F(1,2),(),((F(2,3),()),))),
       (Poly(F(1),(0,),((F(2),(1,)),(F(1,3),(0,))),2),)]
    P=Program(G);C=RationalCodec(b'  ',b'\n');truth=literal(G)[-1];n=0
    ys={b'',b' ',b'  ',b'  -',b'  0',b'  1',b'  2',b'  -2/3'}
    for (_,v) in truth:
        y=C.render(v.numerator,v.denominator)
        ys.update(y[:i] for i in range(len(y)+1))
    for y in ys:
        for comp in (False,True):
            t=sum(w for (k,v),w in truth.items() if k==2 and (C.render(v.numerator,v.denominator)==y if comp else C.render(v.numerator,v.denominator).startswith(y)))
            z,_=codec_mass(P,C,y,comp);assert z==(t,t)
            z,_=codec_mass(P,C,y,comp,M=P.D[-1],entry_cap=1);assert z[0]<=t<=z[1]
            n+=1
        codec_extensions(P,C,y)
    return {'integer_interval_checks':checks,'rational_class_event_checks':classes,'actual_program_codec_checks':n}

@dataclass(frozen=True)
class NativeRule:
    weight:F
    children:tuple
    # Exactly one primitive descriptor. Polynomial terms are rational and
    # require rational typed operands. Native fn accepts tuple of untagged
    # int/Fraction/bool values, returns exact rational/bool or None=domain fail.
    terms:object=None
    fn:object=None
    ops:int=0

def typed(v):
    if v is None:return ('fail',None)
    if isinstance(v,bool):return ('bool',v)
    if isinstance(v,(int,F)):return ('rat',F(v))
    raise TypeError('native semantic output must be exact rational/bool/failure')

def native_value(e,values):
    if any(t=='fail' for t,v in values):return ('fail',None)
    xs=[v for t,v in values]
    if e.terms is not None:
        if any(t!='rat' for t,v in values):return ('fail',None)
        return typed(sum(F(c)*prod(x**n for x,n in zip(xs,exp)) for c,exp in e.terms))
    return typed(e.fn(tuple(xs)))

def native_structural(G,K):
    z=[]
    for i,es in enumerate(G):
        t=[F(0)]*(K+1)
        for e in es:
            assert isinstance(e.weight,(int,F)) and e.weight>=0 and isinstance(e.ops,int) and e.ops>=0
            assert (e.terms is None)!=(e.fn is None) and all(0<=j<i for j in e.children)
            if e.terms is not None:
                assert all(isinstance(c,(int,F)) and len(a)==len(e.children) and all(isinstance(n,int) and n>=0 for n in a) for c,a in e.terms)
            a=[F(0)]*(K+1);a[min(K,e.ops)]=F(e.weight)
            for j in e.children:
                b=[F(0)]*(K+1)
                for k,v in enumerate(a):
                    for l,w in enumerate(z[j]):b[min(K,k+l)]+=v*w
                a=b
            t=[a+b for a,b in zip(t,a)]
        z.append(tuple(t))
    return z

class Hybrid:
    """Safe exact-demand closure for heterogeneous native ops.
    Nonpoly production nodes and all their ancestors evaluated exact.
    Polynomial-only downstream cones get exact rational leaf distributions
    and may select modular quotient. This cut is sufficient, not minimal.
    """
    def __init__(self,G,maxops=2,force_exact_root=False,exact_tuple_cap=None):
        assert G and isinstance(maxops,int) and maxops>=0
        self.G=G;self.K=maxops;self.Z=native_structural(G,maxops);self.tab={};self.work=0;self.complete=False
        needed=set();todo=[len(G)-1]
        while todo:
            i=todo.pop()
            if i in needed:continue
            needed.add(i);todo.extend(j for e in G[i] if e.weight for j in e.children)
        todo=[i for i in needed if any(e.fn is not None and e.weight for e in G[i])]
        if force_exact_root:todo.append(len(G)-1)
        self.exact=set()
        while todo:
            i=todo.pop()
            if i in self.exact:continue
            self.exact.add(i);todo.extend(j for e in G[i] if e.weight for j in e.children)
        for i,es in enumerate(G):
            if i not in self.exact:continue
            t=defaultdict(F)
            for e in es:
                if not e.weight:continue
                for combo in product(*(tuple(self.tab[j].items()) for j in e.children)):
                    if exact_tuple_cap is not None and self.work>=exact_tuple_cap:return
                    self.work+=1
                    k=min(maxops,e.ops+sum(q[0] for q,w in combo))
                    vals=[q[1] for q,w in combo];w=F(e.weight)*prod(w for q,w in combo)
                    t[k,native_value(e,vals)]+=w
            assert all(sum(v for (j,x),v in t.items() if j==k)==u for k,u in enumerate(self.Z[i]))
            self.tab[i]=dict(t)
        self.complete=True
        self.poly=None
        if len(G)-1 not in self.exact:
            H=[]
            for i,es in enumerate(G):
                if i not in needed:H.append(())
                elif i in self.exact:
                    H.append(tuple(Poly(w,(),((v,()),),k) for (k,(t,v)),w in self.tab[i].items() if t=='rat' and w))
                else:
                    H.append(tuple(Poly(F(e.weight),e.children,tuple(e.terms),e.ops) for e in es if e.weight))
            self.poly=Program(H,maxops)
    def score(self,y,complete,P0,gate,codec=RationalCodec(),bool_surfaces=None,wanted=None,
              tuple_budget=None,entry_cap=None):
        # Proper specialist: non-wanted count or invalid/native failed output
        # reverts to SAME P0. Retain failure mass, never condition on success.
        assert isinstance(P0,(F,int)) and 0<P0<=1 and isinstance(gate,(F,int)) and 0<=gate<=1
        P0=F(P0);gate=F(gate);k=self.K if wanted is None else wanted
        Z=sum(self.Z[-1]);A=self.Z[-1][k]
        meta={'exact_tuple_products':self.work,'exact_nodes':len(self.exact),'exact_boundary_complete':self.complete}
        if not Z or not A or not gate:return (F(1),F(1)),meta
        if not self.complete:
            # No semantic certainty in desired mass; all could be valid miss
            # or valid hit/fallback.
            lo=(Z-A)*P0/Z;hi=((Z-A)*P0+A)/Z
            return (1-gate+gate*lo/P0,1-gate+gate*hi/P0),meta
        if self.poly is None:
            V=F(0);hit=F(0)
            for (c,(t,v)),w in self.tab[len(self.G)-1].items():
                if c!=k:continue
                if t=='rat':raw=codec.render(v.numerator,v.denominator)
                elif t=='bool' and bool_surfaces is not None:raw=bool_surfaces[int(v)]
                else:continue
                V+=w
                if raw==y if complete else raw.startswith(y):hit+=w
            lo=hi=hit
        else:
            # Exact valid mass from polynomial structural program, independent
            # of subsequent modular or retained-table approximation.
            V=F(self.poly.Z[-1][k],self.poly.P[-1])
            M,META=choose_codec_backend(self.poly,tuple_budget)
            (lo,hi),q=codec_mass(self.poly,codec,y,complete,M,wanted=k,entry_cap=entry_cap,work_cap=tuple_budget)
            meta.update(META);meta.update(q)
        assert 0<=lo<=hi<=V<=A<=Z
        fallback=(Z-V)*P0
        meta.update({'structural_mass':Z,'wanted_mass':A,'valid_wanted_mass':V,'failed_wanted_mass':A-V})
        return (1-gate+gate*(fallback+lo)/(Z*P0),1-gate+gate*(fallback+hi)/(Z*P0)),meta

def hybrid_controls():
    # Actual typed domain contract, no fitted toy. A non-polynomial division
    # may fail, downstream rational polynomial may be quotient-evaluated.
    G=[(NativeRule(F(1,3),(),((F(0),()),)),NativeRule(F(2,3),(),((F(2),()),))),
       (NativeRule(F(1),(0,),fn=lambda xs:None if not xs[0] else F(1)/xs[0],ops=1),),
       (NativeRule(F(1),(1,),((F(2),(1,)),(F(1),(0,))),ops=1),)]
    H=Hybrid(G);F0=Hybrid(G,force_exact_root=True);C=RationalCodec(b'',b'\n');n=0
    for y in (b'',b'2',b'2\n',b'0',b'3\n'):
        for comp in (False,True):
            a,m=H.score(y,comp,F(1,7),F(3,4),codec=C)
            b,v=F0.score(y,comp,F(1,7),F(3,4),codec=C)
            assert a==b and m['failed_wanted_mass']==F(1,3);n+=1
            c,_=H.score(y,comp,F(1,7),F(3,4),codec=C,entry_cap=0)
            assert c[0]<=a[0]<=c[1]
            h=Hybrid(G,exact_tuple_cap=1);c,_=h.score(y,comp,F(1,7),F(3,4),codec=C)
            assert c[0]<=a[0]<=c[1]
    # Boolean must not alias integer one; exact unsupported type->fallback.
    G=[(NativeRule(F(1,2),(),fn=lambda xs:True,ops=2),
        NativeRule(F(1,2),(),((F(1),()),),ops=2))]
    H=Hybrid(G);a,_=H.score(b'T\n',True,F(1,5),F(1),bool_surfaces=(b'F\n',b'T\n'))
    assert a==(F(5,2),)*2
    return {'hybrid_score_checks':n}
