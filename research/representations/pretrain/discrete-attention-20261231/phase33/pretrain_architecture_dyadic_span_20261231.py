"""Exact dyadic score of variable-width observed raw captures.
Local feature counts incl relative periodic phase; exact endpoint factors, raw prefix/complete moments and tied coordinate EM.
"""
from fractions import Fraction as F
from math import lcm
from collections import defaultdict,Counter,deque
from bisect import bisect_right
from time import perf_counter
import json,random
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_span_compiler_batch_20261231 import exactbatch
from pretrain_architecture_relational_interval_20261231 import IntervalRelation,first_close_bounds,brute_interval
from pretrain_architecture_relational_compile_20261231 import starts
def exactint(v):
    q=F(v);assert q.denominator==1, 'dyadic score exponent must be an exact integer';return q.numerator
def pow2(x):x=exactint(x);return F(1<<x)if x>=0 else F(1,1<<(-x))
class Feature:
    def __init__(self,raw,pattern,period=1,phase=0):
        assert pattern and 0<=phase<period
        self.pattern=pattern;self.l=len(pattern);self.m=period;self.phase=phase;N=len(raw);self.S=[[0]*(N+1)for _ in range(period)]
        for i in starts(raw,pattern):self.S[i%period][i+self.l]+=1
        for c in self.S:
            for i in range(1,N+1):c[i]+=c[i-1]
    def absphase(self,p):return (p+self.phase)%self.m
    def inside(self,p,c):
        if c-p<self.l:return 0
        S=self.S[self.absphase(p)];return S[c]-S[p+self.l-1]
    def brute(self,raw,p,c):
        return sum(raw[i:i+self.l]==self.pattern and (i-p)%self.m==self.phase for i in range(p,c-self.l+1))
def factor_potentials(edges):
    """Exact rank-one compatibility on declared sparse positive support of integer exponents."""
    G=defaultdict(list)
    for p,c,w in edges:
        x=('P',p);y=('C',c);G[x].append((y,w));G[y].append((x,w))
    a={}
    for x in G:
        if x in a:continue
        a[x]=0;Q=deque([x])
        while Q:
            y=Q.popleft()
            for z,w in G[y]:
                s=w-a[y]
                if z in a:
                    if a[z]!=s:return None
                else:a[z]=s;Q.append(z)
    return ({p:v for (b,p),v in a.items()if b=='P'},{p:v for (b,p),v in a.items()if b=='C'})
def raw_batch(A,requests):
    """Same exact interval compiler, but returns unnormalized D,N for combining different regimes/phase groups."""
    I=A.I;k=len(A.C);K=[A.key(x)for x,r,t,c in requests];T=sorted(set((s,t)for s,(_,_,t,_)in zip(K,requests)));idx={v:i for i,v in enumerate(T)};M=[F(0)]*len(T);C=Counter()
    def sweep(d,Q,j):
        a,z=A.batch_sweep(d,Q,j);C[z['mode']]+=1;C['weight_visits']+=z['selected_endpoint_visits'];C['reference_visits']+=z['reference_endpoint_visits'];C['fenwick_steps']+=z['fenwick_steps'];return a
    for j in range(len(A.factors)):
        a=sweep(0,[(s,t-k)for s,t in T],j)
        for i,v in enumerate(a):M[i]+=v
    D=[M[idx[s,t]]for s,(_,_,t,_)in zip(K,requests)];N=[F(0)]*len(requests);by=defaultdict(list)
    for i,(s,(x,r,t,c))in enumerate(zip(K,requests)):
        if not D[i]:continue
        if not r:N[i]=0 if c else D[i];continue
        by[len(r),c].append((i,s,r,t))
    for (d,c),R in by.items():
        if c:
            Q=[(I.walk(r+A.C,s),d+k+1,t,d+k)for i,s,r,t in R]
            for u,v in A.factors:
                a,z=exactbatch(I,Q,lambda p:u(p)*v(p+d)if A.lo[p]<=p+d<=A.hi[p]else 0);C['weight_visits']+=z['selected_weight_calls'];C['reference_visits']+=z['all_reference_occurrence_count']
                for (i,s,r,t),w in zip(R,a):N[i]+=w
        else:
            for j in range(len(A.factors)):
                a=sweep(d,[(I.walk(r,s),t-k)for i,s,r,t in R],j)
                for (i,s,r,t),w in zip(R,a):N[i]+=w
    assert all(0<=a<=b for a,b in zip(N,D));return D,N,C
class Model:
    def __init__(self,I,A,B,C,features,bounds,base_u=lambda p:1,base_v=lambda c:1):
        self.I=I;self.h=I.h;self.n=len(I.h);self.A=A;self.B=B;self.C=C;self.features=features;self.bounds=bounds;self.base_u=base_u;self.base_v=base_v
        self.U=IntervalRelation(I,A,B,C,[(lambda p:1,lambda c:1)],bounds);self.cc=self.U.cc
    def groups(self,coeff,mom):
        use={i for i,a in enumerate(coeff)if a}|set(mom);W=sorted({1,self.n+1}|{self.features[i].l for i in use if self.features[i].l<=self.n})
        G=[]
        for a,b in zip(W,W[1:]):
            Q=sorted(i for i in use if self.features[i].l<=a);J=defaultdict(list)
            for p in range(1,self.n-a+1):
                lo,hi=self.bounds(p)
                if max(lo,p+a)<=min(hi,p+b-1,self.n):J[tuple(p%self.features[i].m for i in Q)].append(p)
            for sig,pos in J.items():G.append((a,b-1,Q,sig,set(pos)))
        return G
    def compile(self,coeff,gamma,mom=(),start=lambda p:0,end=lambda c:0):
        coeff=list(map(exactint,coeff));gamma=exactint(gamma);G=self.groups(coeff,mom);C=[];maxspan=0
        for a,b,Q,sig,pos in G:
            # Fix actual start phase and active widths, then endpoint exponents exact integer.
            S={i:self.features[i].S[(r+self.features[i].phase)%self.features[i].m]for i,r in zip(Q,sig)}
            pu={p:exactint(start(p)-gamma*p-sum(coeff[i]*S[i][p+self.features[i].l-1]for i in Q))for p in pos}
            pv={c:exactint(end(c)+gamma*c+sum(coeff[i]*S[i][c]for i in Q))for c in self.cc}
            # Integer powers exact; compute actual spread upper diagnostic. Local inverse gauge preserves products.
            if pv:
                k=-min(pu.values());du={p:pow2(v+k)*self.base_u(p)for p,v in pu.items()};dv={c:pow2(v-k)*self.base_v(c)for c,v in pv.items()}
                maxspan=max(maxspan,max(pu.values())-min(pu.values())+max(pv.values())-min(pv.values()))
            else:du={};dv={}
            u=lambda p,d=du:d.get(p,0);v=lambda c,d=dv:d.get(c,0)
            bounds=lambda p,a=a,b=b,s=self.bounds:(max(s(p)[0],p+a),min(s(p)[1],p+b))
            A=IntervalRelation(self.I,self.A,self.B,self.C,[(u,v)],bounds);M={}
            for i in mom:
                if i not in S:continue
                s0=S[i];ell=self.features[i].l
                uu=lambda p,u=u,S=s0,ell=ell:u(p)*S[p+ell-1]if u(p)else 0
                vv=lambda c,v=v,S=s0:v(c)*S[c]
                M[i]=(IntervalRelation(self.I,self.A,self.B,self.C,[(uu,v)],bounds),IntervalRelation(self.I,self.A,self.B,self.C,[(u,vv)],bounds))
            C.append((A,M))
        return C,dict(components=len(C),active_query_weight_spread_bits=maxspan,phase_length_groups=len(G),stored_factor_coordinates=sum(len(pos)+len(self.cc)for a,b,Q,sig,pos in G))
    def compiled(self,req,coeff,gamma,mom=(),start=lambda p:0,end=lambda c:0):
        t=perf_counter();C,meta=self.compile(coeff,gamma,mom,start,end);prep=perf_counter()-t;D=[F(0)]*len(req);N=D.copy();M={i:D.copy()for i in mom};cost=Counter();t=perf_counter()
        for A,mm in C:
            d,n,c=raw_batch(A,req);cost.update(c)
            for j in range(len(req)):D[j]+=d[j];N[j]+=n[j]
            for i,(a,b) in mm.items():
                _,p,c=raw_batch(a,req);_,v,e=raw_batch(b,req);cost.update(c);cost.update(e)
                for j in range(len(req)):M[i][j]+=v[j]-p[j]
        assert all(d>=n>=0 for d,n in zip(D,N))and all(v>=0 for m in M.values()for v in m)
        return D,N,M,dict(**meta,**cost,prep_s=prep,query_s=perf_counter()-t,mode='endpoint')
    def direct(self,req,coeff,gamma,mom=(),start=lambda p:0,end=lambda c:0,brute=False):
        coeff=list(map(exactint,coeff));gamma=exactint(gamma);s=perf_counter();G=defaultdict(list)
        for i,(x,r,t,c)in enumerate(req):G[x,t].append((i,r,c))
        D=[F(0)]*len(req);N=D.copy();M={i:D.copy()for i in mom};count=0
        for (x,t),L in G.items():
            k=self.U.key(x);T=t-len(self.C);d=F(0)
            for z,i,j in self.I.windows(k,1,T-1):
                for p in self.I.A[z][i:j]:
                    lo=max(p+1,self.U.lo[p]);hi=min(self.U.hi[p],T)
                    for c in self.cc[__import__('bisect').bisect_left(self.cc,lo):bisect_right(self.cc,hi)]:
                        K=[f.brute(self.h,p,c)if brute else f.inside(p,c)for f in self.features]
                        a=exactint(start(p)+end(c)+gamma*(c-p)+sum(q*v for q,v in zip(coeff,K)));w=pow2(a)*self.base_u(p)*self.base_v(c);count+=1;d+=w
                        for index,r,co in L:
                            hit=(c-p==len(r)and self.h[p:c]==r)if co else(c-p>=len(r)and self.h[p:p+len(r)]==r)
                            if hit:
                                N[index]+=w
                                for j in mom:M[j][index]+=w*K[j]
            for i,r,c in L:D[i]=d
        return D,N,M,dict(actual_pairs=count,query_s=perf_counter()-s,mode='direct')
    def adaptive(self,req,coeff,gamma,mom=(),start=lambda p:0,end=lambda c:0):
        # Exact support shape for all current requests; arithmetic cost proxy only, compile full cost still charged.
        st=perf_counter();d,n,c=raw_batch(self.U,req);unique={};checks=0
        for i,(x,r,t,b)in enumerate(req):unique[x,t]=int(d[i]);checks+=int(d[i])
        pairs=sum(unique.values());G=self.groups(coeff,mom);M=len(G);f=len(self.features)
        direct_work=pairs*(3*f+2)+checks*(2+len(mom))
        # Each additional moment needs two endpoint count factors. Include repeated query shape and prefix arrays.
        ep_work=M*(self.n*(f+2)+len(req)*max(1,self.n.bit_length()**2))*(1+2*len(mom))
        prep=perf_counter()-st
        if direct_work<=ep_work:z=self.direct(req,coeff,gamma,mom,start,end)
        else:z=self.compiled(req,coeff,gamma,mom,start,end)
        z[-1].update(shape_prep_s=prep,actual_eligible_pairs=pairs,direct_work_proxy=direct_work,endpoint_work_proxy=ep_work,shape_count_work=dict(c));return z
def sign_delta(T,weights,lo,hi):
    """Exact rational comparison of adjacent coefficient EM objective with fixed rational posterior.
    Full rational power cost can be enormous; do not infer cheap universal implementation.
    """
    T=F(T);weights=list(map(F,weights));k=lcm(T.denominator,*[x.denominator for x in weights]);z=pow2(int(k*T))
    for w,x,y in zip(weights,lo,hi):
        if w:z*=F(x,y)**int(k*w)
    return (z>1)-(z<1)
def tied_fit(model,req,curr,low,high,query_multipliers):
    # Native-only auxiliary learning control: actual latent span selected from conditional raw likelihood, no gold capture.
    mom=0;T=F(0);old=[];weights=[]
    for r,q in zip(req,query_multipliers):
        D,N,M,_=model.compiled([r],[curr*q],0,[mom]);assert D[0] and N[0]
        T+=q*M[mom][0]/N[0];old.append(N[0]/D[0]);weights.append(F(1))
    cache={}
    def vals(a):
        if a not in cache:
            d=[];n=[]
            for r,q in zip(req,query_multipliers):
                x,y,_,_=model.compiled([r],[a*q],0,());d.append(x[0]);n.append(y[0])
            cache[a]=(d,n)
        return cache[a]
    L,R=low,high
    while L<R:
        m=(L+R)//2
        if sign_delta(T,weights,vals(m)[0],vals(m+1)[0])>0:L=m+1
        else:R=m
    opt=L;from math import prod
    oldp=prod(old,start=F(1));newp=prod((n/d for n,d in zip(vals(opt)[1],vals(opt)[0])),start=F(1));assert newp>=oldp
    # Exact brute adjacent shape check across entire declared interval.
    signs=[sign_delta(T,weights,vals(a)[0],vals(a+1)[0])for a in range(low,high)];assert signs==sorted(signs,reverse=True)
    return dict(old_coefficient=curr,new_coefficient=opt,expected_tied_feature=str(T),old_true_product=str(oldp),new_true_product=str(newp),adjacent_signs=signs,scope='tiny exact latent capture learning correctness; not natural quality')
def controls():
    t=perf_counter();cnt=0
    for raw in [b'ab|aba!ab|bba!ab|ac!',b'aaabaaabaaaab',b'cabcabccabc',b'\x00\x01\x00\x02\x00\x01\x00\x02']:
        I=Archive(raw,0);B=b'|'if b'|'in raw else raw[:1];C=b'!'if b'!'in raw else raw[-1:];F0=[Feature(raw,raw[:1]),Feature(raw,raw[:2],2,1),Feature(raw,raw[-2:],3,0)];X=Model(I,b'',B,C,F0,lambda p:(p+1,len(raw)-1),lambda p:1+p%3,lambda c:1+c%3)
        keys=sorted({raw[i:j]for i in range(len(raw))for j in range(i+1,len(raw)+1)if raw[i:j]+B in raw})+[b'unknown'];R=[]
        for j,k in enumerate(keys):
            for d in range(1,len(raw)+1,2):
                R.append((k,b'',d,False));R.append((k,raw[j%len(raw):j%len(raw)+2],d,False));R.append((k,raw[j%len(raw):j%len(raw)+1],d,True))
        for coeff in ([1,-1,0],[-1,2,1],[0,0,0]):
            D,N,M,a=X.direct(R,coeff,-1,(0,2),brute=True);e=X.compiled(R,coeff,-1,(0,2));assert (D,N,M)==e[:3];cnt+=len(R)*4
    assert factor_potentials([(1,1,2),(1,2,3),(2,1,5),(2,2,6)])is not None
    assert factor_potentials([(1,1,2),(1,2,3),(2,1,5),(2,2,7)])is None
    s=b'ab|a!ab|ba!ab|aa!ab|b!';I=Archive(s,0);X=Model(I,b'',b'|',b'!',[Feature(s,b'a')],first_close_bounds(s,b'!'))
    req=[(b'ab',b'a',len(s),True),(b'ab',b'ba',len(s),True),(b'ab',b'a',len(s),False)]
    fit=tied_fit(X,req,0,-3,3,[1,-1,1]);shifted=tied_fit(X,req,-3,-3,3,[1,-1,1]);assert shifted['new_coefficient']!=shifted['old_coefficient']
    return dict(rational_mass_and_moment_controls=cnt,cycle_factor_checks=2,tied=fit,displaced_initial=shifted,wall_s=perf_counter()-t)
def benchmark():
    # Actual support-size dependent selector verified against the other route, on declared synthetic archive only.
    raw=b'aaab'*(256//4);I=Archive(raw,0);X=Model(I,b'',b'a',b'b',[Feature(raw,b'a'),Feature(raw,b'aa',2,0)],lambda p:(p+1,len(raw)-1));R=[]
    for t in range(16,len(raw)+1,8):R.append((b'a',b'a',t,False));R.append((b'a',b'aa',t,True))
    dense=X.adaptive(R,[1,-1],0,(0,));other=X.direct(R,[1,-1],0,(0,))if dense[-1]['mode']=='endpoint' else X.compiled(R,[1,-1],0,(0,));assert dense[:3]==other[:3]
    rare=[(b'not-in-source',b'a',len(raw),False)];sparse=X.adaptive(rare,[1,-1],0,());other2=X.compiled(rare,[1,-1],0,());assert sparse[:3]==other2[:3]
    return dict(dense_selected=dense[-1],dense_other=other[-1],rare_selected=sparse[-1],scope='synthetic exact compiler cost, not natural quality')
if __name__=='__main__':print(json.dumps(dict(controls=controls(),bench=benchmark()),sort_keys=True))
