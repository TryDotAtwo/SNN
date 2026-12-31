"""Causal interval-constrained relational captures and all-variable query prefix compiler.
Companion Archive+Relation provide exact end-position law and generic feature counts.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_left,bisect_right
from time import perf_counter
import math,json,random
from pretrain_architecture_relational_compile_20261231 import Relation,brute,eval_brute,chain,starts
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_span_compiler_batch_20261231 import exactbatch
class IntervalRelation(Relation):
    def __init__(self,I,A,B,C,factors,bounds):
        super().__init__(I,A,B,C,factors)
        self.lo=[0]*(self.n+1);self.hi=self.lo.copy()
        for p in range(1,self.n+1):
            l,h=bounds(p);self.lo[p]=max(l,p+1);self.hi[p]=min(self.n,h)
    def _range_factor(self,j,p,T,d):
        a=max(self.lo[p],p+max(1,d));b=min(self.hi[p],T)
        if a>b:return 0
        u,v=self.factors[j];V=self.V[j]
        return u(p)*(V[b]-V[a-1])
    def mass(self,s,t):
        T=t-len(self.C)
        if T<1 or s<0:return F(0)
        z=sum((self.weight(s,1,T-1,lambda p:self._range_factor(j,p,T,0))for j in range(len(self.factors))),F(0))
        assert z>=0;return z
    def numerator(self,s,r,t,complete=False):
        if s<0:return F(0)
        if not r:return F(0)if complete else self.mass(s,t)
        d=len(r);k=len(self.C);T=t-k;z=F(0)
        if T<1:return z
        if complete:
            s=self.I.walk(r+self.C,s)
            for u,v in self.factors:z+=self.weight(s,d+k+1,t,lambda p:u(p)*v(p+d) if self.lo[p]<=p+d<=self.hi[p]else 0,d+k)
        else:
            s=self.I.walk(r,s)
            for j in range(len(self.factors)):z+=self.weight(s,d+1,T,lambda p:self._range_factor(j,p,T,d),d)
        assert z>=0;return z
    def batch_sweep(self,d,qs,j):
        """qs=(state,cutoff of C starts T); shared d, arbitrary causal admissible interval per potential AXB end."""
        I=self.I;u,v=self.factors[j];V=self.V[j];N=len(I.to);n=self.n;ans=[0]*len(qs);valid=[];count=0
        for i,(s,T)in enumerate(qs):
            T=min(T,n-len(self.C))
            if s<0 or T<d+1:continue
            # Only actual eligible endpoint candidates can be useful, not all conceptual pairs p,c.
            parts=tuple(I.windows(s,d+1,T if d else T-1));num=sum(b-a for k,a,b in parts)
            if num:valid.append((i,s,T,parts,num));count+=num
        if not valid:return ans,dict(mode='empty',reference_endpoint_visits=0,selected_endpoint_visits=0,fenwick_steps=0)
        maxT=max(T for i,s,T,p,n0 in valid)
        def steps(x):
            s=0
            while x<=N:s+=1;x+=x&-x
            return s
        # Work cost from actual index shape. Count both Fenwick coordinates, actual available update endpoints, query prefix-popcounts.
        P=[];E=0
        for p in range(1,n-d+1):
            a=max(self.lo[p],p+max(1,d));b=self.hi[p]
            if a<=min(b,maxT):
                x=I.tin[I.pref[p+d]]+1;P.append((p,a,b,x));E+=(1+int(b+1<=maxT))*steps(x)
        reads=sum(2*(I.tin[s].bit_count()+I.tout[s].bit_count())for i,s,T,p,n0 in valid);cost=len(P)*3+2*E+reads+maxT
        # Direct fallback has one endpoint visit and a small fixed factor arithmetic expression; explicit proxy, not wall-opt.
        if 4*count<=cost:
            for i,s,T,parts,num in valid:
                z=0
                for k,a,b in parts:
                    for e in I.A[k][a:b]:z+=self._range_factor(j,e-d,T,d)
                ans[i]=z
            return ans,dict(mode='enumerate',reference_endpoint_visits=count,selected_endpoint_visits=count,fenwick_steps=0,proxy_direct=4*count,proxy_sweep=cost)
        ev=defaultdict(list);ask=defaultdict(list)
        for p,a,b,x in P:
            w=u(p);ev[a].append((x,w,-w*V[a-1]))
            if b+1<=maxT:ev[b+1].append((x,-w,w*V[b]))
        for i,s,T,parts,num in valid:ask[T].append((i,s))
        A=[0]*(N+1);B=A.copy()
        def add(x,u,v):
            while x<=N:A[x]+=u;B[x]+=v;x+=x&-x
        def pref(x):
            a=b=0
            while x:a+=A[x];b+=B[x];x-=x&-x
            return a,b
        for T in range(maxT+1):
            for x,u,c in ev.get(T,()):add(x,u,c)
            for i,s in ask.get(T,()):
                a,b=pref(I.tout[s]);c,e=pref(I.tin[s]);ans[i]=V[T]*(a-c)+(b-e)
        return ans,dict(mode='sweep',reference_endpoint_visits=count,selected_endpoint_visits=len(P),fenwick_steps=2*E+reads,proxy_direct=4*count,proxy_sweep=cost)
    def batch(self,requests):
        I=self.I;C=len(self.C);K=[self.key(x)for x,r,t,c in requests];T=sorted(set((s,t)for s,(_,_,t,_)in zip(K,requests)));idx={v:i for i,v in enumerate(T)};mass=[F(0)]*len(T);stats=Counter()
        def sweep(d,qs,j):
            z,c=self.batch_sweep(d,qs,j);stats[c['mode']]+=1
            for k in ('reference_endpoint_visits','selected_endpoint_visits','fenwick_steps'):stats[k]+=c[k]
            return z
        for j in range(len(self.factors)):
            z=sweep(0,[(s,t-C)for s,t in T],j)
            for i,v in enumerate(z):mass[i]+=v
        D=[mass[idx[s,t]]for s,(_,_,t,c)in zip(K,requests)];N=[F(0)]*len(requests);groups=defaultdict(list)
        for i,(s,(x,r,t,c))in enumerate(zip(K,requests)):
            if not D[i]:continue
            if not r:N[i]=F(0)if c else D[i];continue
            groups[len(r),c].append((i,s,r,t))
        for (d,c),L in groups.items():
            if c:
                qs=[(I.walk(r+self.C,s),d+C+1,t,d+C)for i,s,r,t in L]
                for u,v in self.factors:
                    z,meta=exactbatch(I,qs,lambda p:u(p)*v(p+d)if self.lo[p]<=p+d<=self.hi[p]else 0)
                    stats['complete_weight_calls']+=meta['selected_weight_calls'];stats['complete_reference_visits']+=meta['all_reference_occurrence_count']
                    for (i,s,r,t),w in zip(L,z):N[i]+=w
            else:
                qs=[(I.walk(r,s),t-C)for i,s,r,t in L]
                for j in range(len(self.factors)):
                    z=sweep(d,qs,j)
                    for (i,s,r,t),w in zip(L,z):N[i]+=w
        assert all(0<=a<=b for a,b in zip(N,D));return [a/b if b else None for a,b in zip(N,D)],dict(**stats,requests=len(requests),unique_denominators=len(T))
    def class_values(self,s,t):
        """Class aggregation with interval constraints; exact endpoint enumeration fallback, not the faster two-cutoff sweep."""
        tot=self.mass(s,t);M=defaultdict(F);work=0
        if not tot:return {},0
        T=t-len(self.C)
        for c in self.cc[:bisect_right(self.cc,T)]:
            for y,l,h in self.I.suffix_classes(c):
                lo=max(1,c-h);hi=c-l
                if lo>hi:continue
                q=sum((v(c)*self.weight(s,lo,hi,lambda p:u(p)if self.lo[p]<=c<=self.hi[p]else 0)for u,v in self.factors),F(0));assert q>=0
                if q:M[y]+=q
                work+=1
        assert sum(M.values())==tot;return {y:w/tot for y,w in M.items()},work
def first_close_bounds(raw,C):
    cc=list(starts(raw,C));n=len(raw)
    def f(p):
        k=bisect_right(cc,p)
        return (cc[k],cc[k])if k<len(cc)else(n+1,n)
    return f
def brute_interval(A,x,t):
    raw=A.h;k=A.A+x+A.B;out=Counter()
    for p in range(len(k),t):
        if raw[p-len(k):p]!=k:continue
        for c in A.cc:
            if max(A.lo[p],p+1)<=c<=min(A.hi[p],t-len(A.C)):
                w=sum((u(p)*v(c)for u,v in A.factors),F(0))
                assert w>=0;out[raw[p:c]]+=w
    z=sum(out.values());return {y:v/z for y,v in out.items()if v}if z else None
def query_classes(I,D,E,t,w):
    """All latent captures X of D X E ending exactly at observed t; proper prior normalized over available D starts.
    D may be empty at every prior raw boundary including BOS; E nonempty.
    """
    assert E
    if t<len(E)or I.h[t-len(E):t]!=E:return {}
    p=t-len(E);M={};s0=I.walk(D)if D else 0
    for s,l,h in I.suffix_classes(p):
        a=max(0,p-h);b=p-l
        if D:z=I.weighted(s0,max(1,a),b,w,0)
        else:z=sum((w(e)for e in range(a,b+1)),F(0))
        assert z>=0
        if z:M[s]=z
    z=sum(M.values());return {s:w/z for s,w in M.items()}if z else{}
def query_read(A,D,E,t,w,r,complete=False):
    """Query prefix D X E then read X→Y with A.A empty. Missing/address-unavailable mass reported separately."""
    dist=query_classes(A.I,D,E,t,w)
    if not dist:return None
    assert not A.A
    z=f=F(0)
    for s,a in dist.items():
        p=A.law_state(A.key_from_class(s),r,t,complete)
        if p is None:f+=a
        else:z+=a*p
    return z,f
def checks2():
    start=perf_counter();cnt=Counter();g=random.Random(0)
    for raw in [b'ab|c!c|d!ab|e!e|f!',b'aaaaaaabaaaaab',b'abbababcabbbac',b'abaabababa',bytes(g.randrange(97,100)for _ in range(20))]:
        I=Archive(raw,0);b=b'|'if b'|'in raw else b'b';c=b'!'if b'!'in raw else b'a';F1=[(lambda p:p+1,lambda c:1+c%3)]
        for bounds in [first_close_bounds(raw,c),lambda p:(p+1,len(raw)-1),lambda p:(p+2,p+5)]:
            A=IntervalRelation(I,b'',b,c,F1,bounds);allx=sorted({raw[i:j]for i in range(len(raw))for j in range(i+1,len(raw)+1)if raw[i:j]+b in raw})+[b'absent'];req=[];want=[]
            for t in range(1,len(raw)+1):
                for x in allx:
                    p=brute_interval(A,x,t);outs=sorted({b'',b'impossible'}|{y[:i]for y in (p or{})for i in range(1,len(y)+1)})
                    if p:
                        z,_=A.class_values(A.key(x),t);v=Counter()
                        for y,u in p.items():v[I.walk(y)]+=u
                        assert z==dict(v);cnt['interval_class']+=1
                    for r in outs:
                        for co in (False,True):
                            z=eval_brute(p,r,co);assert A.law(x,r,t,co)==z;req.append((x,r,t,co));want.append(z)
            p,z=A.batch(req);assert p==want;cnt['interval_raw_mass_batch']+=len(req)
            for t in range(1,len(raw)+1):
                for D in (b'',b'a',b'c'):
                    E=raw[t-1:t];p=t-len(E);W=Counter();v=Counter();w=lambda e:1+e%3
                    for e in range(p):
                        if D and(e<len(D)or raw[e-len(D):e]!=D):continue
                        x=raw[e:p];W[x]+=w(e);v[I.walk(x)]+=w(e)
                    Z=sum(W.values());C=query_classes(I,D,E,t,w)
                    assert C==({s:F(u,Z)for s,u in v.items()}if Z else{});cnt['query_class']+=1
                    if not Z:continue
                    z=f=F(0);out=b'a'
                    for x,u in W.items():
                        law=brute_interval(A,x,t)
                        if law is None:f+=F(u,Z)
                        else:z+=F(u,Z)*eval_brute(law,out,False)
                    assert query_read(A,D,E,t,w,out)==(z,f);cnt['query_read']+=1
    return dict(counts=cnt,wall_s=perf_counter()-start)
def bench2():
    raw=b'aaab'*(4096//4);I=Archive(raw,0);A=IntervalRelation(I,b'',b'a',b'b',[(lambda p:1+raw[p-1],lambda c:1+c%3)],first_close_bounds(raw,b'b'))
    Q=[(b'a',b'a',t,False)for t in range(1,len(raw)+1)]+[(b'a',b'aa',t,True)for t in range(1,len(raw)+1)]
    s=perf_counter();p,z=A.batch(Q);bw=perf_counter()-s;s=perf_counter();v=[A.law(x,r,t,co)for x,r,t,co in Q];rw=perf_counter()-s;assert p==v
    return dict(**z,batch_s=bw,direct_ref_s=rw,scope='synthetic first-close causal capture compiler, repeated snapshots, exact.')
if __name__=='__main__':print(json.dumps(dict(controls=checks2(),bench=bench2()),sort_keys=True))
