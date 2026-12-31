"""Scalable exact one/two-key PAC1 joint action/readout birth.

All three nonidentity two-state operations per raw feature, shared
across latent paths and no one-edge labels. Exact paid exclusion by
signed endpoint tangent and weighted posting-prefix join. This is a
declared <=2-key birth, not an unrestricted full action-map optimum.
"""
from path_action_controller import *
from interaction_birth import Join # audited weighted prefix join
from bisect import bisect_right
from itertools import combinations

class Ledger:
    def __init__(self,D,B):
        self.D=D;self.B=B;n=len(D.paths);m=len(D.keys);self.mass=[F(0)]*n;self.positive=[defaultdict(F)for _ in range(n)]
        for b,y,I,count in D.obs:
            for p,w in I:
                B.take();x=count*w;self.mass[p]+=x;self.positive[p][y]+=x/b[y]
        self.W=[]
        for s,A in zip(self.mass,self.positive):
            mx=max(A.values(),default=F(0))-s;mn=(min(A.values())if len(A)==D.C else F(0))-s;self.W.append(max(F(0),mx,-2*mn))
        self.present=[0]*m;self.odd=[0]*m;self.P={k:tuple(sorted(D.last[i]))for i,k in enumerate(D.keys)};self.repeat=[{}for _ in D.keys]
        for p,path in enumerate(D.paths):
            Q=defaultdict(list);v=1<<p
            for j,k in enumerate(path):Q[k].append(j);B.take()
            for k,I in Q.items():
                self.present[k]|=v
                if len(I)&1:self.odd[k]|=v
                if len(I)>1:self.repeat[k][p]=tuple(I)
        self.prep_records=n+sum(len(x)for x in self.positive)+sum(map(len,self.P.values()))+sum(len(I)for R in self.repeat for I in R.values())+2*m
        B.rec(self.prep_records);self.single=[(0,self.odd[i],0,self.present[i])for i in range(m)]
        self.G={};self.u={}
        for i,k in enumerate(D.keys):
            G0=self.gain(self.odd[i]);G1=self.gain(self.present[i]);self.G[k,1]=G0;self.G[k,2]=(F(0),)*D.C;self.G[k,3]=G1;self.u[k]=max(F(0),max(G0),max(G1))
    def gain(self,S):
        G=[F(0)]*self.D.C;a=F(0)
        while S:
            v=S&-S;p=v.bit_length()-1;S^=v;self.B.take(1+len(self.positive[p]));a+=self.mass[p]
            for y,w in self.positive[p].items():G[y]+=w
        return tuple(x-a for x in G)
    def after(self,k,p,l):
        I=self.repeat[k].get(p)
        return int(self.D.last[k][p]>l)if I is None else(len(I)-bisect_right(I,l))&1
    def pair(self,i,j,I):
        A=self.single[i];B=self.single[j];both=self.present[i]&self.present[j];S={(a,b):(A[a]|B[b])&~both for a,b in product((1,2,3),repeat=2)}
        for p in I:
            self.B.take(11);v=1<<p;fi=self.D.last[i][p];gj=self.D.last[j][p];x=self.after(i,p,gj);y=self.after(j,p,fi);of=int(bool(self.odd[i]&v));og=int(bool(self.odd[j]&v))
            for a,b in S:
                if a==b==1:z=of^og
                elif a>=2 and b>=2:z=(a-2)if fi>gj else(b-2)
                elif a>=2:z=(a-2)^y
                else:z=(b-2)^x
                if z:S[a,b]|=v
        return S

def pair_join(D,base,L):
    """For each path, pair interaction differs from sum of single
    endpoint states only where both keys occur, delta in [-2,1].
    G_pair_y <= u_f+u_g+sum shared W_p. Since ln2>2/3,
    raw log2 gain <= 3/2 max G; physical lower fee determines
    exact necessary weighted intersection threshold.
    """
    if not D.keys:return None
    row=min(len(rowwire(1,tuple(int(i==j)for i in range(D.C))))for j in range(D.C));fixed=4+len(field(base))+ul(D.C)+ul(2)+1+row-len(base);keymin=min(len(field(k))for k in D.keys);u=max(L.u.values(),default=F(0))
    T={k:F(16,3)*(fixed+len(field(k))+keymin)-L.u[k]-u for k in D.keys}
    return Join(L.P,L.W,T)

def pair_bank(D,base,B,*,pair_cap=None,method='join'):
    bank={};pairs=maps=zero=fee_pruned=single_maps=0;complete=True;reason=None;meta={};t=perf_counter()
    def offer(S,A,G=None):
        nonlocal maps,zero,fee_pruned
        maps+=1
        if not S:zero+=1;return
        G=L.gain(S)if G is None else G;u=max(G)
        if u<=0:zero+=1;return
        if F(3,2)*u<=8*min_fee(base,D.C,A):fee_pruned+=1;return
        B.take(D.weight_records);e=D.occupancy(S);w=actionwire(A);old=bank.get(e)
        if old is None or(len(w),w)<(len(old[0]),old[0]):bank[e]=(w,A)
        B.rec(L.prep_records+len(bank)*max(1,len(D.obs)))
    try:
        L=Ledger(D,B);J=pair_join(D,base,L);meta=dict(prep_records=L.prep_records,join=None if J is None else J.metadata())
        if J is None:return bank,dict(complete=True,method=method,occupancy_classes=0,**meta)
        B.rec(L.prep_records+sum(map(len,J.prefix.values())))
        index={k:i for i,k in enumerate(D.keys)}
        for i,k in enumerate(D.keys):
            for a in(1,2,3):offer(L.single[i][a],{k:a},L.G[k,a]);single_maps+=1
        if method=='join':P=J.pairs()
        elif method=='direct':P=combinations(D.keys,2)
        else:raise ValueError('declared pair generation method')
        for f,g in P:
            if perf_counter()>=B.deadline or(pair_cap is not None and pairs>=pair_cap):complete=False;reason='pair frontier cap/deadline';break
            B.take();pairs+=1;I=J.intersect(f,g)
            if method=='join'and not J.possible(f,g,I):continue
            for(a,b),S in L.pair(index[f],index[g],I).items():offer(S,{f:a,g:b})
    except Refuse as e:complete=False;reason=str(e)
    return bank,dict(complete=complete,reason=reason,method=method,occupancy_classes=len(bank),pairs_generated=pairs,combined_action_maps=maps,single_maps=single_maps,zero_credit_maps=zero,fee_pruned_maps=fee_pruned,seconds=perf_counter()-t,scope='complete paid optimum value only for <=2 distinct offered lexical keys if complete; excluded maps certified no strict paid gain',**meta)

def learn_pair(D,base,bits,*,method='join',work_cap=None,action_work_cap=None,record_cap=None,bit_cap=None,pair_cap=None,deadline=float('inf')):
    t=perf_counter();cap=work_cap if action_work_cap is None else action_work_cap if work_cap is None else min(work_cap,action_work_cap)
    A=Budget(cap,record_cap,deadline,bit_cap);bank,J=pair_bank(D,base,A,pair_cap=pair_cap,method=method);B=Budget(work_cap,record_cap,deadline,bit_cap);B.work=A.work;B.peak=A.peak
    X,s,H=fit_bank(D,base,bits,bank,J,B);H.update(total_seconds=perf_counter()-t,action_work=A.work,selector=method,scope='declared <=2 lexical keys, all four deterministic two-state actions and actual finite canonical dyadic widths; exact paid optimum value if complete; full architecture unresolved')
    return X,s,H

