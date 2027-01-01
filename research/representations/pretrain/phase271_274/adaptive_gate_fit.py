"""Decision-first source-adaptive gate learning on actual tuple counts.

No repeated Fraction source scans per axis/term proposal. If actual
small learned-state tuple geometry fits the supplied named resources,
acquire its complete exact N/H chart ONCE (neutral whole donor plus
one-hot typed tuple blocks). General offered factored shapes use same
count interface. Shared channel simplex gives ratio of positive affine
forms; numeric MM-FW/pairwise step proposes a sparse proper bank from
exact neutral old law. Exact full source score and actual JCT2 CP for
survivors. No global numerical optimum or hidden label claim.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import prod,ceil,floor,isfinite
from itertools import product
from time import perf_counter
from latent_rule_provenance import Arena
from causal_join_emitter import mul,add
from context_compatibility import Axis,ONE,factor_rows,term_counts,detached_counts,Term as WTerm
from context_compatibility_fit import tensor_frame_upper
from context_adaptive_gate import Bank,Term,Channels,Model
from predictive_state_operations import ticks,Refused as WorkRefused
from joint_latent_parse import Refused
from joint_key_head import REFUSALS
from weak_answer_witness import Replay,checked_interval
from types import SimpleNamespace


def state_upper(C,*,fee_floor=0,required=0):
    """ALL arbitrary nonnegative tuple channel weights/readouts at this
    actual learned state. No shared outer gate (per-event convex max
    over old and dynamic perfect answer), still optimistic because
    actual physical channel bank tied across all contexts. Full code
    lower supplied by owner. No term acquisition needed.
    """
    P=C.P;u0=0;stats=Counter()
    for i,f in enumerate(P.frames):
        l,h,complete=tensor_frame_upper(f,P.L,P.W);stats['exact_frames']+=int(complete);stats['resource_relaxed']+=int(not complete)
        r=max(F(1),f.old[1]/f.current[0])if any(not D for D in f.roles)else max(F(1),h/(f.current[0]*C.By[i][0]));u0+=f.count*ticks(r,P.bits)[1]
    return dict(upper=u0,paid_upper=u0-fee_floor,excluded=u0-fee_floor<=required,**stats)


class TupleChart:
    """Actual immutable source weighted count geometry. Full Cartesian
    STATE cells only if actual resource admission; never raw witness
    Cartesian. Source-empty tuple shapes may be omitted from proposals
    (explicit unseen law). General factored shape offer alternative.
    """
    def __init__(self,C,shapes=None):
        self.C=C;self.P=C.P;self.L=C.P.L;self.W=C.P.W;self.A=Arena(self.L);self.arity=C.arity;self.neutral=(ONE,)*self.arity;self.stats=Counter();self.N=[];self.H=[];self.axes=();self.I={};self.empty=None
        P=self.P;L=self.L;W=self.W
        try:
            if shapes is None:
                D=tuple(tuple(sorted(T))for T in C.domains);m=prod(map(len,D));work=sum(f.k for f in P.frames)*(m+1)*self.arity
                # Actual state geometry/resource bound, not a fixed
                # rank/arity cutoff. Caller may offer general sparse
                # product shapes if complete tuple chart unavailable.
                if 2*(m+1)*len(P.frames)+(m+1)*self.arity>L.cells-L.live or work>W.cap-W.n:raise Refused('actual complete state tuple count chart resources')
                L.charge(m*self.arity);self.A.add((m+1)*self.arity);T=tuple(product(*D));A=(self.neutral,)+tuple(tuple(Axis.table(0,((w,1),))for w in v)for v in T);self.stats['complete_state_tuples']=m
            else:
                S={self.neutral}
                for R in shapes:
                    if len(R)!=self.arity:raise ValueError('actual typed factored shape arity')
                    T0=tuple(a.primitive()for a in R)
                    if all(g for g,a in T0):S.add(tuple(a for g,a in T0))
                A=(self.neutral,)+tuple(sorted(S-{self.neutral},key=lambda R:tuple(a.wire()for a in R)));T=None;self.A.add(len(A)*self.arity)
            m=len(A);self.A.add(2*m*len(P.frames));seen=[False]*m
            for i,f in enumerate(P.frames):
                n=[];h=[];W.charge(f.k*m*self.arity,kind='actual one-pass typed tuple count chart')
                if T is not None:
                    V=tuple({c[1]:v for c,v in U.items()}for U in f.roles);R=[]
                    for D0 in V:
                        z=[0]*f.k
                        for q in D0.values():
                            for j,v in enumerate(q):z[j]=add(z[j],v,L)
                        R.append(tuple(z))
                    q,r=term_counts(tuple(R),f.k,L);n.append(q);h.append(r)
                    for x in T:
                        R=tuple(D0.get(w,(0,)*f.k)for D0,w in zip(V,x));q,r=term_counts(R,f.k,L);n.append(q);h.append(r)
                else:
                    for axes in A:
                        q,r=term_counts(factor_rows(f.roles,axes,C.shape,C.p,f.k,L),f.k,L);n.append(q);h.append(r)
                for j,q in enumerate(n):seen[j]|=bool(q)
                self.N.append(tuple(n));self.H.append(tuple(h))
            J=tuple(j for j in range(m)if j==0 or seen[j]);self.axes=tuple(A[j]for j in J);self.N=tuple(tuple(n[j]for j in J)for n in self.N);self.H=tuple(tuple(h[j]for j in J)for h in self.H);self.I={a:j for j,a in enumerate(self.axes)};self.empty=tuple(i for i,n in enumerate(self.N)if not n[0]);self.stats.update(source_frames=len(self.N),actual_shapes=len(J),source_empty_shapes=m-len(J),empty_frames=len(self.empty))
        except BaseException:self.close();raise
    def close(self):self.N=();self.H=();self.axes=();self.I.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def upper(self,fee_floor=0,required=0):
        P=self.P;u0=0
        for i,(f,n,h)in enumerate(zip(P.frames,self.N,self.H)):
            self.W.charge(len(n),kind='actual adaptive gate finite shape upper');q=max((F(v,u)for u,v in zip(n,h)if u),default=F(0));r=max(F(1),q/(f.current[0]*self.C.By[i][0]) if n[0]else f.old[1]/f.current[0]);u0+=f.count*ticks(r,P.bits)[1]
        return dict(upper=u0,paid_upper=u0-fee_floor,excluded=u0-fee_floor<=required,**self.stats)
    def rows(self,bank,empty_rate=F(0)):
        P=self.P;C=self.C;e=F(empty_rate);I=tuple((self.I[t.axes],t.channels)for t in bank.terms)
        if not 0<=e<1:raise ValueError('actual proper empty fallback')
        for i,(f,n,h)in enumerate(zip(P.frames,self.N,self.H)):
            D=O=Q=0;lo=hi=F(0);by=C.By[i];p=f.current;y=C.Y[i];L=P.L
            for j,r in I:
                D=add(D,mul(r.total,n[j],L),L);O=add(O,mul(r.old,n[j],L),L);Q=add(Q,mul(r.dynamic,h[j],L),L);v=dict(r.extra).get(y,0);lo+=h[j]*(r.reserve+F(v,by[1]));hi+=h[j]*(r.reserve+F(v,by[0]))
            if not D:z=(1-e+e*f.old[0]/p[1],1-e+e*f.old[1]/p[0]);yield z,z,(F(1),F(1));continue
            a=(F(O,D)+lo/(D*p[1]),F(O,D)+hi/(D*p[0]));q=(F(O,D)+F(Q,D)/p[1],F(O,D)+F(Q,D)/p[0]);yield a,q,(a[0]/q[1],a[1]/q[0])
    def score(self,bank,empty_rate=F(0)):
        P=self.P;R=[[0,0]for _ in range(3)]
        for f,V in zip(P.frames,self.rows(bank,empty_rate)):
            self.W.charge(1+len(bank.terms),kind='actual adaptive gate point score')
            for j,(a,b)in enumerate(V):R[j][0]+=f.count*ticks(a,P.bits)[0];R[j][1]+=f.count*ticks(b,P.bits)[1]
        return dict(zip(('joint','query','answer'),map(tuple,R)))
    def detached(self,bank,empty_rate=F(0)):
        P=self.P;C=self.C;e=F(empty_rate);I=tuple((self.I[t.axes],t)for t in bank.terms);R=[];lo=hi=0
        for i,(f,n,h)in enumerate(zip(P.frames,self.N,self.H)):
            L=P.L;D=sum(n[j]*t.channels.total for j,t in I);O=sum(n[j]*t.channels.old for j,t in I);p=f.current
            if not D:z=(1-e+e*f.old[0]/p[1],1-e+e*f.old[1]/p[0])
            elif D==O:z=(F(1),F(1))
            else:
                T=[];A=[]
                for j,t in I:
                    v=t.channels.dynamic
                    if not v:continue
                    R=factor_rows(f.roles,t.axes,C.shape,C.p,f.k,L);T.append(WTerm(v,t.axes));A.append((mul(n[j],v,L),mul(h[j],v,L),R))
                d,q=detached_counts(SimpleNamespace(arity=bank.arity,terms=tuple(T)),tuple(A),f.k,L)
                if d!=D-O:raise AssertionError('actual dynamic branch marginal normalization')
                v=F(d,D)*q;z=(F(O,D)+v/p[1],F(O,D)+v/p[0])
            lo+=f.count*ticks(z[0],P.bits)[0];hi+=f.count*ticks(z[1],P.bits)[1]
        return lo,hi


@dataclass(frozen=True)
class Proposal:
    banks:tuple
    upper:dict
    stats:dict
    reason:object


def learn(T,*,fee_floor=0,required=0,seconds=None):
    """Actual vectorized global channel proposal from EXACT neutral
    old accepted law and deterministic actual source-born starts
    (no random initial prior). Each MM line updates
    full shared source likelihood ratio; pairwise variant may remove
    channel/term and reduce physical code. Exact source upper separate.
    """
    C=T.C;P=T.P;W=T.W;L=T.L;S=P.S;J=len(T.axes);K=len(C.answers);N=C.N;B0=Bank.neutral(T.arity);U=T.upper(fee_floor,required)
    if U['excluded']:return Proposal((),U,dict(route='certified finite channel upper'),None)
    A=Arena(L);stats=Counter();reason=None;best={};end=W.end if seconds is None else min(W.end,perf_counter()+seconds)
    if seconds is not None and (not isfinite(seconds)or seconds<=0):raise ValueError('actual local proposal time')
    try:
        import numpy as np
        I=tuple(i for i,n in enumerate(T.N)if n[0]);m=len(I)
        if not m:return Proposal((B0,),U,dict(route='actual empty raw donor source'),None)
        A.add(5*m*J+10*m+8*J*(K+2));N0=np.empty((m,J));H=np.empty((m,J));e=np.empty(m);v=np.empty(m);y=np.empty(m,dtype=np.int64);count=np.empty(m)
        for z,i in enumerate(I):
            n,h=T.N[i],T.H[i];s=max(n);f=P.frames[i];p=sum(f.current,F(0))/2;q=sum(C.By[i],F(0))/2
            W.charge(J+1,kind='actual adaptive normalized count numeric geometry');N0[z,:]=[float(F(x,s))for x in n];H[z,:]=[float(F(x,s))for x in h];e[z]=float(1/p);v[z]=float(1/(p*q));y[z]=C.Y[i];count[z]=f.count
        if not all(np.isfinite(x).all()for x in(N0,H,e,v,count)):raise Refused('actual finite numeric proposal range')
        u=np.zeros((J,K+2));u[0,0]=1.;mask=[np.flatnonzero(y==j)for j in range(K)];seen=set();cost=7*m*J+7*J*(K+2)+5*m
        def value(u):
            t=u.sum(axis=1);d=N0@t;a=N0@u[:,0]+e*(H@u[:,1])+v*np.sum(H*u[:,y+2].T,axis=1)
            if np.any(d<=0)or np.any(a<=0)or not np.isfinite(a).all()or not np.isfinite(d).all():raise Refused('numeric proper old reserve unresolved')
            return t,d,a,float(np.dot(count,np.log(a/d)))
        def column(j,k):
            if k==0:return N0[:,j]
            if k==1:return e*H[:,j]
            return v*H[:,j]*(y==k-2)
        # Decision-relevant whole-source starts: exact neutral, actual
        # unit new channel ticket, and aggregate source per-event oracle
        # channel exposure. The latter is a proposal, never a prior or
        # a model with event-specific hidden parameters.
        seed_work=(K+1)*J*m*6+cost
        if W.n+seed_work<=W.cap and perf_counter()<end:
            W.charge(seed_work,kind='actual source-adaptive channel birth starts');d=N0[:,0];best0=0.;seed=u.copy();mx=np.ones(m);slot_j=np.zeros(m,dtype=np.int64);slot_k=np.zeros(m,dtype=np.int64)
            for j in range(J):
                for k in range(1,K+2):
                    a0=column(j,k);q=float(np.dot(count,np.log((d+a0)/(d+N0[:,j]))))
                    if isfinite(q)and q>best0:
                        best0=q;seed=np.zeros_like(u);seed[0,0]=.5;seed[j,k]+=.5
                    r=np.divide(a0,N0[:,j],out=np.zeros_like(a0),where=N0[:,j]>0);z=r>mx;mx[z]=r[z];slot_j[z]=j;slot_k[z]=k
            V=np.zeros_like(u);np.add.at(V,(slot_j,slot_k),count);V[0,0]+=1.;V/=V.sum()
            _,_,_,z=value(V)
            if isfinite(z)and z>best0:seed=V;best0=z
            if best0>0.:u=seed;stats['source_born_initial_bank']=1
        while perf_counter()<end and W.n+cost<=W.cap:
            W.charge(cost,kind='actual vectorized adaptive gate MM proposal');t,d,a,z=value(u)
            if not isfinite(z):raise Refused('numeric adaptive true ratio unresolved')
            key=(int(np.count_nonzero(t)),int(np.count_nonzero(u)));old=best.get(key)
            if old is None or z>old[0]:
                if old is None:A.add(1+J*(K+2))
                best[key]=(z,u.copy())
            h=count/a;c=N0.T@(count/d);G=np.repeat((-c)[:,None],K+2,axis=1);G[:,0]+=N0.T@h;G[:,1]+=H.T@(h*e)
            for k,I0 in enumerate(mask):
                if len(I0):G[:,k+2]+=H[I0].T@(h[I0]*v[I0])
            j,b=np.unravel_index(int(np.argmax(G)),G.shape);gap=float(G[j,b]-np.sum(u*G));stats['numeric_MM_tangent_gap_bits']=max(0.,1.5*gap)
            if 1.5*gap<=8.:break
            scale=1+3*N*(K+2)//16;fp=tuple(int(round(x*scale))for x in u.flat)
            if fp in seen:break
            A.add(1+len(fp));seen.add(fp)
            # Standard vertex line and one actual positive away channel
            # line; choose larger actual midpoint concave surrogate gain.
            dest=np.zeros_like(u);dest[j,b]=1.;directions=[(dest-u,column(j,b)-a,float(c[j]-np.dot(t,c)),1.)]
            I1=np.argwhere(u>0)
            if len(I1):
                k,l=min((tuple(z)for z in I1),key=lambda z:G[z]);mx=float(u[k,l]);D=np.zeros_like(u);D[j,b]+=1.;D[k,l]-=1.
                if (k,l)==(0,0):mx=float(np.nextafter(mx,0.))
                if mx>0 and (k,l)!=(j,b):directions.append((D,column(j,b)-column(k,l),float(c[j]-c[k]),mx))
            choice=None
            for D,delta,pen,mx in directions:
                lo=0.;hi=mx;t0=mx/2.
                if mx<1.:
                    q=a+mx*delta
                    if np.all(q>0)and float(np.dot(count,delta/q)-pen)>=0:t0=mx;lo=hi=mx
                while lo<hi and perf_counter()<end:
                    W.charge(m,kind='actual adaptive numeric concave MM line');q=a+t0*delta
                    if np.any(q<=0):hi=t0
                    else:
                        g=float(np.dot(count,delta/q)-pen)
                        if 1.5*max(0.,g*(hi-t0),-g*(t0-lo))<=8.:break
                        if g>0:lo=t0
                        else:hi=t0
                    z0=(lo+hi)/2.
                    if not lo<z0<hi:break
                    t0=z0
                w=u+t0*D;q=a+t0*delta
                if np.any(w<0)or w[0,0]<=0 or np.any(q<=0):continue
                z=float(np.dot(count,np.log(q/a))-t0*pen)
                if isfinite(z)and(z>0 and(choice is None or z>choice[0])):choice=z,w
            if choice is None or np.array_equal(choice[1],u):break
            u=choice[1];stats['numeric_iterations']+=1
    except (Refused,WorkRefused,MemoryError,OverflowError,ValueError,FloatingPointError,ImportError)as e0:reason=str(e0)
    finally:A.close()
    # Actual source sparsity vs midpoint gain Pareto, no arbitrary top-k.
    V=[]
    for k,(z,w)in best.items():
        if not any(l[0]<=k[0]and l[1]<=k[1]and x>=z and(l!=k or x>z)for l,(x,v0)in best.items()):V.append(w)
    out={B0.terms:B0}
    for w in V:
        Q=tuple(tuple(F(float(x))for x in r)for r in w);m=min(sum(r,F(0))for r in Q if any(r));D=1+floor(F(3*N*(K+2),16)/m);R={max(1,D)};k=127
        while k<D:R.add(k);k=128*(k+1)-1
        for n in sorted(R):
            A=[]
            for j,r in enumerate(Q):
                if not any(r):continue
                z=[ceil(n*x)for x in r]
                if j==0:z[0]=max(1,z[0])
                A.append(Term(T.axes[j],Channels(z[0],z[1],tuple((i,v)for i,v in enumerate(z[2:])if v))))
            B=Bank(T.arity,A);out[B.terms]=B
    stats.update(numeric_pareto=len(V),physical_banks=len(out));return Proposal(tuple(out.values()),U,dict(stats),reason)


@dataclass(frozen=True)
class Priced:
    model:object
    cp:bytes
    score:dict
    paid:tuple


def price(T,banks,base,*,empty_rate=F(0),physical=None,required=0,verify=None,death=True):
    """Exact full-source survivors, actual JCT2 full code, matched
    strongest same-input and detached mode. A finite channel proposal
    search only; independent strict decoded gain required to accept.
    """
    P=T.P;C=T.C;R=[];seen=set();A=Arena(P.L);reason=None;verified=None;controls={}
    def put(B):
        if B.terms in seen:return
        seen.add(B.terms);M=Model(base,C.K,C.R,B,empty_rate);cp=M.wire()
        if physical is not None and len(cp)>physical:return
        z=T.score(B,empty_rate);fee=8*(len(cp)-len(base))*P.S;v=z['joint'];A.add(1+len(cp));R.append(Priced(M,cp,z,(v[0]-fee,v[1]-fee)))
    try:
        for B in banks:put(B)
        if death and R:
            while True:
                Z=max(R,key=lambda q:q.paid[0]);old=Z.paid[0];B=Z.model.B
                for j,t in enumerate(B.terms):
                    if t.axes==T.neutral:continue
                    put(Bank(B.arity,B.terms[:j]+B.terms[j+1:]))
                if max(r.paid[0]for r in R)<=old:break
        R.sort(key=lambda r:(-r.paid[0],len(r.cp),r.cp))
        if R:
            Z=R[0];M=Z.model
            if verify is not None and Z.paid[0]>required:
                R0=verify(Z.cp)
                if not isinstance(R0,Replay)or not R0.complete or R0.cp!=Z.cp or R0.source_token!=P.source_token or R0.old_token!=P.old_token or R0.bits!=P.bits or R0.frames!=C.N:raise Refused('actual independent decoded adaptive gate replay')
                l,h=checked_interval(R0.raw);a,b=Z.score['joint'];fee=8*(len(Z.cp)-len(base))*P.S
                if max(a,l)>min(b,h):raise ValueError('actual adaptive source count and decoded replay mismatch')
                if l-fee>required:verified=dict(cp=Z.cp,paid=(max(a,l)-fee,min(b,h)-fee))
            # Matched control refusal does not erase a verified raw CP
            # gain, but no structural interaction claim on that refusal.
            Q=M.without_head().wire();D=M.detached().wire();q=Z.score['query'];v=T.detached(M.B,empty_rate);f=8*(len(Q)-len(base))*P.S;g=8*(len(D)-len(base))*P.S
            controls=dict(same_input=(q[0]-f,q[1]-f),detached=(v[0]-g,v[1]-g),same_input_cp=Q,detached_cp=D)
    except REFUSALS as e:reason=str(e)
    finally:A.close()
    return dict(offers=tuple(R),verified=verified,controls=controls,reason=reason)
