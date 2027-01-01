"""Optional one-pass sufficient corrected-target ledger for actual
finite SQA trajectories and *all* offered proper readout edits.

No native observer duplicate. Group inverse old probability bounds by
(actual state, actual target byte), then any head/gate score factors
exactly before outward bucketing. Optional ledger cap failure does not
invalidate simultaneously streamed fixed-head profiles. Actual model
decoder/replay remains final acceptance authority.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from predictive_state_operations import Refused,ticks
from signed_sequence_fit import (Profile,dyadic_bound,corrected_stream,frames,Trajectory,
    weighted_counts,ticket_counts,winner,Candidate,charge)
from signed_sequence_model import FactorHead,TableHead,Model,Gate,Structure

class StateLedger:
    def __init__(self,T,precision,records):
        if type(precision)is not int or precision<1 or type(records)is not int or records<1:raise ValueError('actual state ledger offer')
        self.T=T;self.precision=precision;self.cap=records;self.G={};self.records=0;self.N=0;self.coarse=False
    def add(self,z,c,p):
        l,h=p
        if not 0<l<=h<=1:raise ValueError('actual old positive target')
        a,b=1/h,1/l;k=z,c;D=self.G.get(k)
        if D is None:
            if len(self.G)>=self.cap:raise Refused('state-target metadata cap')
            D=self.G[k]=Counter()
        if self.coarse and D:
            (x,y),n=next(iter(D.items()));D.clear();D[min(x,a),max(y,b)]=n+1
        else:
            key=(a,b)if self.coarse else(dyadic_bound(a,self.precision),dyadic_bound(b,self.precision,True))
            if key not in D:self.records+=1
            D[key]+=1
        self.N+=1
        while self.records>self.cap and self.precision>1 and not self.coarse:
            self.precision-=1;self.records=0
            for k,D in self.G.items():
                E=Counter()
                for (a,b),n in D.items():E[dyadic_bound(a,self.precision),dyadic_bound(b,self.precision,True)]+=n
                self.G[k]=E;self.records+=len(E)
        if self.records>self.cap:
            for k,D in self.G.items():
                self.G[k]=Counter({(min(a for a,b in D),max(b for a,b in D)):sum(D.values())})
            self.records=len(self.G);self.coarse=True
    def profile(self,H,precision,cap,W):
        if self.N!=self.T.N:raise ValueError('actual complete corrected trajectory required')
        R=tuple(H.distribution(x,W)for x in self.T.states);P=Profile(precision,cap)
        for (z,c),D in self.G.items():
            r=R[z]
            if r is not None:
                v=r.get(c,F(0))
                for (l,h),n in D.items():
                    P.add(v*l,v*h,n);charge(W,1,self.records+len(P.D),'actual all-use readout edit profile')
        return P
    def count_rows(self,relative=False,upper=False):
        """Actual count or directed relative support surrogate for
        proposal only. No future raw target in deployed state."""
        C=[Counter()for _ in self.T.states]
        for (z,c),D in self.G.items():
            C[z][c]=sum((n*((h if upper else l)if relative else 1)for (l,h),n in D.items()))
        return tuple(C)
    def categorical_upper(self,bits,W):
        """All-real arbitrary proper categorical rows on this complete
        trace, independent gate per state relaxation. Jensen over
        inverse-old p; exact rational tangent support upper at two
        feasible reference rows. Stronger than every SQA head.
        Raw lower/upper ticks; physical minimum fee caller separate."""
        if self.N!=self.T.N:raise ValueError('complete state ledger')
        D=defaultdict(dict)
        for (z,c),G in self.G.items():
            n=sum(G.values());m=sum(h*k for (l,h),k in G.items())/n;D[z][c]=(n,m)
        out=0;scale=1<<bits
        for z,A in D.items():
            N=sum(n for n,m in A.values())
            # Jensen ratio affine: a + m_c u_c, with a+sum u=1.
            # Tangent max over simplex = max baseline vertex and
            # each categorical vertex. z0 from pure baseline or
            # empirical semantic row, no invented rate.
            bounds=[]
            for mode in (0,1):
                R={c:F(1)if mode==0 else m*n/N for c,(n,m)in A.items()}
                b=sum(n/R[c]for c,(n,m)in A.items());v=max(b,max(n*m/R[c]for c,(n,m)in A.items()))
                # Feasible reference gives >=N; ln2>2/3.
                d=max(F(0),v-N)
                q=sum(n*ticks(R[c],bits)[1]for c,(n,m)in A.items())
                q+=-(-(d*scale*F(3,2)).numerator//(d*scale*F(3,2)).denominator)
                bounds.append(max(0,q));charge(W,len(A),self.records,'actual categorical readout tangent')
            out+=min(bounds)
        return out

def collect(old,raw,O,traces,lib,W,*,precision,records,memory,physical_limit,
            stream_bytes,cache_bytes=0,fixed_candidates=(),profile_records=None):
    """One actual corrected stream. Optional state-ledger refusal
    releases that ledger, keeps fixed candidate profile route alive
    if caller admitted both. Global physical/time refusal partial.
    All trace and profile bytes cost caller's real headroom."""
    T=tuple(dict.fromkeys(traces));A=tuple(fixed_candidates)
    if any(t.raw is not raw or t.O!=tuple(O)for t in T)or any(x.model.old!=old or x.trace.raw is not raw or x.trace.O!=tuple(O)or x.model.S!=x.trace.S for x in A):raise ValueError('actual source/CP identity')
    L={id(t):StateLedger(t,precision,records)for t in T}
    C={id(t):t.cursor()for t in T}
    for x in A:
        if id(x.trace)not in C:C[id(x.trace)]=x.trace.cursor()
    P=[Profile(precision,profile_records if profile_records is not None else records)for x in A]
    R=[tuple(x.model.H.distribution(s,W)for s in x.trace.states)for x in A];refusals=[]
    def consume(t,y,p):
        Z={k:v.at(t)for k,v in C.items()}
        for k,L0 in tuple(L.items()):
            try:L0.add(Z[k],y,p)
            except Refused as e:del L[k];refusals.append((k,str(e)))
            charge(W,1,0,'actual shared corrected state ledger')
        for j,x in enumerate(A):
            r=R[j][Z[id(x.trace)]]
            if r is not None:
                z=r.get(y,F(0));P[j].add(z/p[1],z/p[0])
            charge(W,1,0,'actual shared fixed readout fallback')
    receipt=corrected_stream(old,raw,O,lib,W,consume,memory=memory,physical_limit=physical_limit,stream_bytes=stream_bytes,cache_bytes=cache_bytes)
    receipt.update(state_ledgers=tuple((k,v.records,v.precision,v.coarse)for k,v in L.items()),retention_refusals=tuple(refusals))
    return L,tuple(P),receipt

def relative_candidates(old,L,ticket_extents,rotation_denominators,proposal_bits,W,
                        *,precision,profile_records,cp_cap=None,incumbent=0,bits=35,static=False):
    """Actual relative per-lane source proposals and stronger same
    state arbitrary-row control. Reuse one corrected ledger; no
    per-head old DGR pass. Source-only finite menu. All-real safe
    categorical upper can eliminate entire offered fixed structure.
    """
    from causal_native_package import u
    T=L.T;S=T.S;Z=S.wire();scale=1<<bits
    # Complete SQA factor/table head must have at least tag+count;
    # blob framing >=1, positive primitive gate >=2 actual bytes.
    minimum=4+len(u(len(old)))+len(old)+len(u(len(Z)))+len(Z)+1+2+2
    U=L.categorical_upper(bits,W)-8*scale*(minimum-len(old))
    C=L.count_rows(relative=True,upper=False);seen=set()
    A=tuple(ticket_extents);B=tuple(rotation_denominators)
    if static:
        D=Counter()
        for x in C:D.update(x)
        S0=Structure.build(1,(1,),());T0=Trajectory(T.raw,T.O,S0,W,run_cap=max(1,len(T.O)),state_cap=1)
        class Constant:
            def __init__(self,r):self.r={c:F(v,r.Z)for c,v in r.A}
            def distribution(self,x,W=None):return self.r
        for e in ('winner',)+A:
            r=winner(D)if e=='winner'else ticket_counts(D,e)
            if r is None:continue
            H=FactorHead.build(((1,),),(r,));M=Model(old,S0,H,Gate(1,1));f=M.prefix_size()+2
            if H.wire()in seen or cp_cap is not None and f>cp_cap:continue
            seen.add(H.wire());P=L.profile(Constant(r),precision,profile_records,W)
            if P.ceiling(bits,W)-8*scale*(f-len(old))>incumbent:yield Candidate(M,T0,'corrected relative static mixture control'),P
        seen.clear()
    if U<=incumbent or cp_cap is not None and minimum>cp_cap:return
    def offer(H,tag):
        M=Model(old,S,H,Gate(1,1));k=H.wire();f=M.prefix_size()+2
        if k in seen or cp_cap is not None and f>cp_cap:return None
        seen.add(k);P=L.profile(H,precision,profile_records,W)
        if P.ceiling(bits,W)-8*scale*(f-len(old))<=incumbent:return None
        return Candidate(M,T,tag),P
    for frame in frames(T,C,B,proposal_bits,W):
        D=weighted_counts(T,C,frame,W)
        for e in ('winner',)+A:
            R=tuple(winner(x)if e=='winner'else ticket_counts(x,e)for x in D);V=tuple((v,r)for v,r in zip(frame,R)if r is not None)
            if V:
                q=offer(FactorHead.build((v for v,r in V),(r for v,r in V)),'corrected relative signed decoder')
                if q is not None:yield q
    for e in ('winner',)+A:
        R=[]
        for x,D in zip(T.states,C):
            r=winner(D)if e=='winner'else ticket_counts(D,e)
            if r is not None:R.append((x,r))
        if R:
            q=offer(TableHead(S.n,tuple(sorted(R))),'corrected relative same-state categorical control')
            if q is not None:yield q
