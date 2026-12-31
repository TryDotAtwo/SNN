"""Frozen WMP1 exact ticket certifier. Reads ONLY coordinator-derived rational rows.
Relative objective and exact support byte prices; one anchor reused over all boxes.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import gcd,lcm,prod,comb
from itertools import product as choices
from heapq import heappush,heappop
from time import perf_counter
from pathlib import Path
import gzip,json,hashlib,resource,sys
import qrnn as Q
from mixture_power import Power,zero,product as powers
from mixture_global import box,extreme,dot

def idot(a,b):return sum(x*y for x,y in zip(a,b))
def ceil(x):return -((-x.numerator)//x.denominator)
def primitive(N):
    g=0
    for n in N:g=gcd(g,n)
    if not g:return tuple(N),0
    return tuple(n//g for n in N),g
def powcopy(s,bits=0):
    if s.s is None:return None
    t=Q.Score();t.N=0;t.S=s.s.S+bits;t.Z=Counter(s.s.Z);return t
def addfactor(s,r,w):
    r=F(r);assert r>=0 and w>=0
    if not w:return True
    if not r:return False
    if r.numerator!=1:s.Z[r.numerator]-=w
    if r.denominator!=1:s.Z[r.denominator]+=w
    return True
def extend(base,terms,extra_bits):
    s=powcopy(base,extra_bits)
    if s is None:return zero()
    for r,w in terms:
        if not addfactor(s,r,w):return zero()
    s.Z=Counter({z:w for z,w in s.Z.items()if w})
    return Power(s)
def quotient(a,b):
    if a.s is None:return zero()
    assert b.s is not None
    s=powcopy(a,-b.s.S);s.Z.subtract(b.s.Z)
    return Power(s)
class Hi:
    def __init__(self,s):self.s=s
    def __lt__(self,o):return self.s>o.s
    def __eq__(self,o):return self.s==o.s

def log2_interval(v,tol):
    """Directed exact rational bounds on log2 positive power product.
    Uses existing Decimal-ln certified one-ulp enclosure from qrnn.
    """
    if v.s is None:return None
    e=v.s.S;C=Counter()
    for n,w in v.s.Z.items():
        if not w or n==1:continue
        k=(n&-n).bit_length()-1;e-=k*w
        C[n>>k]-=w
    R=[(n,w)for n,w in C.items()if n!=1 and w]
    if not R:return F(e),F(e),0
    # Initial decimal precision derives from coefficient magnitudes and desired width.
    p=max(2,len(str(sum(abs(w)for n,w in R)))+len(str(max(n.bit_length()for n,w in R)))+
          max(0,len(str(tol.denominator))-len(str(tol.numerator)))+2)
    while True:
        a=b=F(0)
        for n,w in R:
            x,y,z=Q.ln_bound(n,p);k=F(10)**z
            a+=k*w*(x if w>=0 else y);b+=k*w*(y if w>=0 else x)
        x,y,z=Q.ln_bound(2,p);d=F(10)**z;l=x*d;h=y*d
        assert l>0
        g=[a/l,a/h,b/l,b/h];lo=F(e)+min(g);hi=F(e)+max(g)
        if hi-lo<=tol:return lo,hi,p
        p*=2
def decimal_out(x,digits,up=False):
    s=10**digits;z=ceil(x*s)if up else (x.numerator*s)//x.denominator
    return ("-"if z<0 else "")+str(abs(z)//s)+("."+str(abs(z)%s).rjust(digits,"0")if digits else "")
def show_interval(v,digits=6,negative=False):
    z=log2_interval(v,F(1,10**digits))
    if z is None:return dict(lower="-inf",upper="-inf",precision=0)
    a,b,p=z
    if negative:a,b=-b,-a
    return dict(lower=decimal_out(a,digits),upper=decimal_out(b,digits,True),precision=p)

class Matrix:
    def __init__(self,data):
        self.arm=data['arm'];self.D=int(data['D']);self.K=int(data['K'])
        self.old=tuple(data['incumbent']);self.fixed=int(data['wire_fixed_bytes']);self.fee=tuple(data['active_bytes'])
        assert self.D>0 and self.K==len(self.old)==len(self.fee)
        assert all(isinstance(k,int)and k>=0 for k in self.old)and sum(self.old)==self.D
        assert self.fixed>=0 and all(isinstance(k,int)and k>=0 for k in self.fee)
        self.old_bytes=self.cost(self.old);assert self.old_bytes==data['actual_wire_bytes']
        self.meta={k:data[k]for k in ('arm','exact_source_sha','module_sha','scope')if k in data}
        self.log=Counter();R=Counter();old=Q.Score();old.N=0;old.S=0
        assert len(data['rows'])==data['unique_rows']
        for row in data['rows']:
            w=row['weight'];P=tuple(F(int(a),int(b))for a,b in row['p'])
            E=tuple(row['exponents']);assert len(P)==len(E)==self.K
            assert all(isinstance(e,int)for e in E)and all(0<=x<=1 for x in P)and isinstance(w,int)and w>0
            z=min(E);D=tuple(1<<(e-z)for e in E) # common dyadic gauge, gcd1
            F0=[p*d for p,d in zip(P,D)];q=lcm(*(p.denominator for p in F0))
            N0=tuple(p.numerator*(q//p.denominator)for p in F0)
            N,g=primitive(N0);assert g>0,"export has identically zero observed row"
            a=idot(N,self.old);b=idot(D,self.old)
            assert a>0,"incumbent observed likelihood is zero: relative certificate undefined"
            p=F(g*a,q*b);assert 0<p<=1
            assert addfactor(old,p,w)
            self.log['export_rows']+=1;self.log['total_weight']+=w
            self.log['primitive_int_bits']+=sum(n.bit_length()for n in N)+sum(d.bit_length()for d in D)
            self.log['max_number_bits']=max(self.log['max_number_bits'],max(n.bit_length()for n in N+D))
            if all(N[j]*D[0]==N[0]*D[j]for j in range(self.K)):
                self.log['constant_rows']+=1;self.log['constant_weight']+=w;continue
            R[N,D]+=w
        assert self.log['total_weight']==data['row_count']
        self.old_raw=Power(old);self.G=defaultdict(list);self.baseline=Counter();self.W=0
        for (N,D),w in R.items():
            a=idot(N,self.old);self.G[D].append((N,w,a));self.baseline[a]+=w;self.W+=w
        self.old_d={}
        for D,R0 in self.G.items():
            W=sum(w for N,w,a in R0);b=idot(D,self.old);self.old_d[D]=(b,W);self.baseline[b]-=W
        self.log['relative_rows']=len(R);self.log['gate_groups']=len(self.G);self.log['varying_weight']=self.W
        self.log['stored_int_bits']=sum(sum(n.bit_length()for n in N)for G in self.G.values()for N,w,a in G)+sum(sum(d.bit_length()for d in D)for D in self.G)
        self.log['baseline_factors']=len(old.Z)
        assert self.relative(self.old)==powers((),0)
    def cost(self,k):return self.fixed+sum(b for b,t in zip(self.fee,k)if t)
    def relative(self,k,priced=True,integer=True):
        """Relative score to frozen incumbent; integers use dot directly.
        Rational anchors supported by clearing one common ticket denominator.
        """
        assert len(k)==self.K and sum(k)==self.D and all(x>=0 for x in k)
        if integer:
            assert all(isinstance(x,int)for x in k);A=k
        else:
            k=tuple(map(F,k));q=lcm(*(x.denominator for x in k));A=tuple(x.numerator*(q//x.denominator)for x in k)
        assert not priced or integer
        s=Q.Score();s.N=0;s.S=8*(self.old_bytes-self.cost(k))if priced else 0
        s.Z=Counter(self.baseline)
        for D,R in self.G.items():
            b,W=self.old_d[D];d=idot(D,A);assert d>0;s.Z[d]+=W
            for N,w,a in R:
                n=idot(N,A)
                if not n:return zero()
                s.Z[n]-=w
        s.Z=Counter({z:w for z,w in s.Z.items()if w and z!=1})
        return Power(s)
    def wire_lower(self,l,u):
        """Mandatory bits + ceil fractional optional capacity cover.
        Actual code charges each active component once; lower never overprices.
        """
        mandatory=[j for j,x in enumerate(l)if x>0 or self.fee[j]==0]
        c=F(self.fixed+sum(self.fee[j]for j in mandatory));need=self.D-sum(u[j]for j in mandatory)
        if need<=0:return int(c)
        R=[(F(self.fee[j],u[j]),u[j],j)for j in range(self.K)if j not in mandatory and u[j]>0]
        for r,v,j in sorted(R):
            n=min(need,v);c+=n*r;need-=n
            if not need:break
        assert not need
        return ceil(c)

def ratio_upper(A,D,l,u,T,steps,log):
    """Linear-fractional positive mean ratio (may exceed one)."""
    m,k=extreme(D,l,u,T,False);n,_=extreme(A,l,u,T);base=n/m
    t=dot(A,k)/dot(D,k);log['linear_calls']+=2
    for _ in range(steps):
        c=tuple(a-t*d for a,d in zip(A,D));g,k=extreme(c,l,u,T);log['linear_calls']+=1
        assert g>=0
        if not g:return t
        base=min(base,t+g/m);z=dot(A,k)/dot(D,k);assert z>t;t=z
    return base

def vertex_envelope(M,base,G,C,l,u,cap,limit,log):
    """Exact code-coupled affine envelope at ORIGINAL box vertices.
    Increasing affine mean and nonnegative support-only fees imply any two
    interior coords can shift from smaller coeff to larger to a boundary,
    without opening fee; therefore an optimum is a vertex even under cap.
    Pure/simplex lower-face vertices cheap; general endpoint knapsack with
    at most one residual coord, abort safely if transition budget exhausted.
    """
    T=M.D;h=T-sum(l);gap=[b-a for a,b in zip(l,u)];J=[j for j,x in enumerate(gap)if x]
    best=bc=None;ans=ac=None
    def evaluate(k,mean=None):
        nonlocal best,bc,ans,ac
        mean=G+dot(C,k)if mean is None else mean;assert mean>=0
        c=M.cost(k);s=extend(base,((mean,M.W),),8*(M.old_bytes-c));log['vertex_scores']+=1
        if best is None or s>best:best,ans=s,k
        if cap is not None and c<=cap and (bc is None or s>bc):bc,ac=s,k
    if not h:
        evaluate(tuple(l));return True,best,bc,ans,ac
    if all(gap[j]>=h for j in J):
        for j in J:
            k=list(l);k[j]+=h;evaluate(tuple(k))
        log['vertex_simple']+=1;return True,best,bc,ans,ac
    if not limit:return False,None,None,None,None
    baseC=G+dot(C,l);work=0
    def put(R,c,z):
        if c not in R or z[0]>R[c][0]or (z[0]==R[c][0]and z[1]<R[c][1]):R[c]=z
    def prune(R):
        A={};a=None
        for c,z in sorted(R.items()):
            if a is None or z[0]>a:A[c]=z;a=z[0]
        return A
    # Each vertex indicated by upper-bound endpoint mask plus one residual r.
    for r in J:
        A={0:{0:(F(0),0)}}
        for j in J:
            if j==r or gap[j]>h:continue
            B={}
            for t,R in A.items():
                for c,(v,mask)in R.items():
                    for x in (0,1):
                        if work>=limit:
                            log['vertex_pairs']+=work;log['vertex_aborted']+=1
                            return False,None,None,None,None
                        work+=1;s=t+x*gap[j]
                        if s>h:continue
                        d=c+(M.fee[j]if x and not l[j]else 0)
                        z=(v+x*gap[j]*C[j],mask|((1<<j)if x else 0))
                        put(B.setdefault(s,{}),d,z)
            A={t:prune(R)for t,R in B.items()}
        for t,R in A.items():
            x=h-t
            if not 0<=x<=gap[r]:continue
            for c,(v,mask)in R.items():
                if work>=limit:
                    log['vertex_pairs']+=work;log['vertex_aborted']+=1
                    return False,None,None,None,None
                work+=1;k=list(l)
                for j in J:
                    if mask>>j&1:k[j]=u[j]
                k[r]+=x;k=tuple(k);assert sum(k)==T
                assert M.cost(k)==M.cost(l)+c+(M.fee[r]if x and not l[r]else 0)
                evaluate(k,baseC+v+x*C[r])
    log['vertex_pairs']+=work;log['vertex_complete']+=1
    assert best is not None
    return True,best,bc,ans,ac

class Anchor:
    """Group denominator signatures BEFORE AMGM chord. Reusable over all subboxes."""
    def __init__(self,M,k,l,u,eta=None,grouping='denominator'):
        self.M=M;self.k=tuple(k);self.raw=M.relative(k,False);assert self.raw.s is not None
        self.log=Counter();T=M.D;temp=[];sigma=0
        assert grouping in ('denominator','winner')
        self.grouping=grouping
        groups=[]
        for D,R in M.G.items():
            if grouping=='denominator':groups.append((D,R))
            else:
                B=defaultdict(list)
                for N,w,n0 in R:
                    h=max(range(M.K),key=lambda j:(F(N[j],D[j]),-j))
                    B[h].append((N,w,n0))
                groups.extend((D,r)for r in B.values())
        for D,R in groups:
            a=idot(D,k);w=sum(w for N,w,n0 in R)
            m,_=extreme(D,l,u,T,False)
            B=defaultdict(lambda:[0]*M.K)
            for N,v,n0 in R:
                n=idot(N,k);assert n>0
                z=B[n]
                for j,q in enumerate(N):z[j]+=v*q
            sigma+=len(B)*ceil(F(a,m))
            temp.append((D,a,w,B))
            self.log['denominator_buckets']+=len(B)
        if eta is None:p=None
        elif not sigma:p=0
        else:
            eta=F(eta);assert eta>0
            s=F(2*T*sigma)/eta
            p=max(0,s.numerator.bit_length()-s.denominator.bit_length())
            while (1<<p)<s:p+=1
        self.p=p;self.sigma=sigma;self.groups=[];self.log['bound_groups']=len(groups)
        for D,a,w,B in temp:
            # Choose exact denominator LCM if it is no wider than declared
            # directed dyadic precision, else accumulate upward integers.
            q=1;exact=True
            for n in B:
                q=lcm(q,n)
                if p is not None and q.bit_length()>p+1:
                    exact=False;break
            Y=[0]*M.K
            if exact:
                for n,z in B.items():
                    c=q//n
                    for j,v in enumerate(z):Y[j]+=v*c
                self.log['exact_groups']+=1
            else:
                q=1<<p
                for n,z in B.items():
                    for j,v in enumerate(z):Y[j]+=(v*q+n-1)//n
                self.log['rounded_groups']+=1
            A=tuple(F(v*a,q*w)for v in Y)
            assert dot(A,k)>=a and (not exact or dot(A,k)==a)
            self.log['max_mean_factor_bits']=max(self.log['max_mean_factor_bits'],max(max(v.numerator.bit_length(),v.denominator.bit_length())for v in A))
            self.groups.append((D,A,w))
        # Uniform additive mean-rounding guarantee; at root each exact group
        # max>=1, so total log2 inflation of independent group maxima <=eta.
        self.round_root_bits=F(0)if p is None else F(2*T*sigma,1<<p)
        if eta is not None:assert self.round_root_bits<=eta
    def affine(self,l,u,steps,log):
        M=self.M;G=F(0);C=[F(0)]*M.K;R=[]
        if not M.W:return F(1),tuple(C),R
        for D,A,w in self.groups:
            md,_=extreme(D,l,u,M.D,False);Md,_=extreme(D,l,u,M.D)
            c=tuple(a-d for a,d in zip(A,D));x,_=extreme(c,l,u,M.D,False);y,_=extreme(c,l,u,M.D)
            log['linear_calls']+=4
            f=lambda z:max(z/md,z/Md)
            if x==y:s=F(0);b=f(x)
            else:s=(f(y)-f(x))/(y-x);b=f(x)-s*x
            G+=w*(1+b)
            for j,z in enumerate(c):C[j]+=w*s*z
            R.append((ratio_upper(A,D,l,u,M.D,steps,log),w))
        return G/M.W,tuple(z/M.W for z in C),R
    def bound(self,l,u,steps,support_limit,cap,log,vertex_pairs=0):
        M=self.M;G,C,R=self.affine(l,u,steps,log)
        v,k=extreme(C,l,u,M.D);mean=G+v;assert mean>=0
        log['linear_calls']+=1
        bytes0=M.wire_lower(l,u);shift=8*(M.old_bytes-bytes0)
        a=extend(self.raw,((mean,M.W),),shift)
        b=extend(self.raw,R,shift);ub=min(a,b)
        uc=None if cap is None else (ub if bytes0<=cap else None)
        candidates=[k]
        done,z,zc,w,wc=vertex_envelope(M,self.raw,G,C,l,u,cap,vertex_pairs,log)
        if done:
            ub=min(ub,z);candidates.append(w)
            if cap is not None:
                uc=None if zc is None else min(ub,zc)
                if wc is not None:candidates.append(wc)
            return ub,uc,tuple(dict.fromkeys(candidates))
        # Exact support-coupled affine bound only if caller's mask budget fits.
        J=[j for j in range(M.K)if l[j]==0<u[j]and M.fee[j]>0]
        n=1<<len(J)
        if n<=support_limit:
            z=None;zc=None;w=None;wc=None
            for h in range(n):
                a=list(l);b=list(u)
                for i,j in enumerate(J):
                    if h>>i&1:a[j]=1
                    else:b[j]=0
                if sum(a)>M.D or sum(b)<M.D:continue
                t,v=extreme(C,a,b,M.D);log['support_masks']+=1;log['linear_calls']+=1
                price=M.cost(v);q=G+t;assert q>=0
                s=extend(self.raw,((q,M.W),),8*(M.old_bytes-price))
                if z is None or s>z:z,w=s,v
                if cap is not None and price<=cap and (zc is None or s>zc):zc,wc=s,v
            assert z is not None
            ub=min(ub,z);candidates.append(w)
            if cap is not None:
                uc=None if zc is None else min(ub,zc)
                if wc is not None:candidates.append(wc)
        else:log['support_skips']+=1
        return ub,uc,tuple(dict.fromkeys(candidates))

def search(M,anchor,max_nodes,max_seconds,support_limit,ratio_steps,cap=None,started=None,vertex_pairs=0,seed=None):
    """Two objectives from same exact boxes: full priced and optional cap.
    Stop checked between atomic bound+score batches; report actual overshoot.
    """
    assert max_nodes>=1 and support_limit>=0 and ratio_steps>=0 and (vertex_pairs is None or vertex_pairs>=0)
    tick=perf_counter;st=tick()if started is None else started
    L=(0,)*M.K;U=(M.D,)*M.K
    vp=0 if vertex_pairs is None else vertex_pairs
    best=M.relative(M.old);kbest=M.old;bc=best if cap is not None and M.old_bytes<=cap else None;kc=M.old if bc is not None else None
    log=Counter();seen={M.old};todo=[];serial=0;nodes=0
    def good(u,c):
        return u>best or (c is not None and (bc is None or c>bc))
    def consider(k):
        nonlocal best,kbest,bc,kc
        if k in seen:return
        seen.add(k);p=M.relative(k);log['actual_scores']+=1
        if p>best:best,kbest=p,k
        if cap is not None and M.cost(k)<=cap and (bc is None or p>bc):bc,kc=p,k
    def attempt(l,u):
        nonlocal nodes,serial
        t=tick();q=box(l,u,M.D)
        if q is None:return
        l,u=q;nodes+=1
        if l==u:
            consider(l);log['max_atomic_ms']=max(log['max_atomic_ms'],int(1000*(tick()-t)));return
        a,c,K=anchor.bound(l,u,ratio_steps,support_limit,cap,log,vp)
        if good(a,c):
            for k in K:consider(k)
        if good(a,c):
            heappush(todo,(Hi(a),serial,l,u,c));serial+=1;log['peak_queue']=max(log['peak_queue'],len(todo))
        log['max_atomic_ms']=max(log['max_atomic_ms'],int(1000*(tick()-t)))
    if seed is not None:consider(tuple(seed))
    attempt(L,U)
    if vertex_pairs is None:
        # Per-box endpoint DP record ceiling from actually counted root
        # group-linear oracle calls times live ticket dimension. Not wall.
        vp=max(1,log['linear_calls']*M.K)
    log['vertex_pair_cap_per_box']=vp
    stop='exhausted_or_certified'
    while todo:
        a,i,l,u,c=heappop(todo)
        if not good(a.s,c):continue
        if nodes+2>max_nodes or (max_seconds is not None and tick()-st>=max_seconds):
            heappush(todo,(a,i,l,u,c));stop='node_quota'if nodes+2>max_nodes else 'wall_check';break
        j=max((j for j in range(M.K)if l[j]<u[j]),key=lambda j:(l[j]==0<u[j]and M.fee[j]>0,u[j]-l[j],-j))
        m=0 if l[j]==0<u[j]and M.fee[j]>0 else (l[j]+u[j])//2
        a=list(u);a[j]=m;attempt(l,tuple(a))
        b=list(l);b[j]=m+1;attempt(tuple(b),u)
    ub=max([best]+[a.s for a,i,l,u,c in todo])
    Uc=None
    if cap is not None:
        R=([bc]if bc is not None else [])+[c for a,i,l,u,c in todo if c is not None]
        Uc=max(R)if R else None
    log.update(boxes=nodes,actual_seen=len(seen))
    return dict(best=best,kbest=kbest,upper=ub,best_cap=bc,kbest_cap=kc,upper_cap=Uc,
         certified=(ub==best),cap_certified=(Uc==bc)if cap is not None else None,
         stop=stop,ledger=dict(log),search_end=tick()-st)

def report(M,A,R,cap,prep,anchor_time,digits=6):
    def one(k,b,u,cert):
        if k is None:return dict(certified=cert,feasible=False,upper_gain_bits=show_interval(u,digits)if u is not None else None)
        raw=M.relative(k,False)
        return dict(certified=cert,feasible=True,tickets=k,code_bytes=M.cost(k),
          priced_gain_bits=show_interval(b,digits),raw_gain_bits=show_interval(raw,digits),
          upper_gain_bits=show_interval(u,digits),gap_bits=show_interval(quotient(u,b),digits),
          best_score_factors=b.ledger(),upper_score_factors=u.ledger())
    return dict(meta=M.meta,old_tickets=M.old,old_code_bytes=M.old_bytes,
      old_raw_nll_bits=show_interval(M.old_raw,digits,True),
      full=one(R['kbest'],R['best'],R['upper'],R['certified']),
      capped=one(R['kbest_cap'],R['best_cap'],R['upper_cap'],R['cap_certified'])if cap is not None else None,
      cap_bytes=cap,compiler=dict(M.log),anchor=dict(A.log,grouping=A.grouping,dyadic_precision=A.p,
       rounding_root_independent_bound_bits=f"{A.round_root_bits.numerator}/{A.round_root_bits.denominator}"),
      stop=R['stop'],timing=dict(compile_sec=prep,anchor_sec=anchor_time,through_search_sec=R['search_end']),
      search=R['ledger'],comparator=dict(Q.COUNTS),ln_cache_entries=len(Q.LOGCACHE),peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def run_file(path,max_nodes,max_seconds,support_limit,ratio_steps,eta,cap_inc=True,vertex_pairs=0,grouping='denominator',anchor_seed=None):
    st=perf_counter()
    p=Path(path)
    # trusted coordinator-derived export may contain long exact integer strings.
    if hasattr(sys,'set_int_max_str_digits'):sys.set_int_max_str_digits(0)
    b=p.read_bytes();data=json.loads(gzip.decompress(b));M=Matrix(data);prep=perf_counter()-st
    if max_nodes is None:max_nodes=2*comb(M.D+M.K-1,M.K-1)+1
    if ratio_steps is None:ratio_steps=M.K*(M.K-1)+2
    a0=perf_counter();A=Anchor(M,M.old if anchor_seed is None else anchor_seed,(0,)*M.K,(M.D,)*M.K,eta,grouping);at=perf_counter()-a0
    cap=M.old_bytes if cap_inc else None
    R=search(M,A,max_nodes,max_seconds,support_limit,ratio_steps,cap,st,vertex_pairs,anchor_seed)
    z=report(M,A,R,cap,prep,at);z['matrix_sha256']=hashlib.sha256(b).hexdigest();z['full_wall_sec']=perf_counter()-st
    return z
