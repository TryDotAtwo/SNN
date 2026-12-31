"""Counterfactual all-entry scores for a fixed deterministic native LM. No target-side parser."""
import time,numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import depth_first_order
def prep(x,F,L,initial=0):
    T=len(x);A,m=F.shape;v=np.zeros((T+1,m),float);state=np.empty(T,np.int64);k=initial
    for i,a in enumerate(x):state[i]=k;k=F[a,k]
    for i in range(T-1,-1,-1):v[i]=L[i]+v[i+1,F[x[i]]]
    first=np.full(A*m,T,int);np.minimum.at(first,x*m+state,np.arange(T))
    return v,state,first
class Ancestor:
 def __init__(self,x,F):
    T=len(x);m=F.shape[1];N=T*m;ar=np.arange(N);times=ar//m;s=ar%m
    par=(times+1)*m+F[x[times],s];par[times==T-1]=N
    adj=csr_matrix((np.ones(N,np.int8),(par,ar)),shape=(N+1,N+1));df=depth_first_order(adj,N,directed=True,return_predecessors=False);assert len(df)==N+1
    tin=np.empty(N+1,int);tin[df]=np.arange(N+1);sz=np.ones((T,m),int)
    for i in range(T-1):np.add.at(sz[i+1],F[x[i]],sz[i])
    dep=(T-times);entry=2*tin[:N]-dep;leave=2*(tin[:N]+sz.ravel())-dep-1
    self.scale=2*N+3;self.entry=entry.reshape(T,m)
    color=x[times]*m+s;ins=color*self.scale+entry;outs=color*self.scale+leave
    ev=np.r_[ins,outs];perm=np.argsort(ev);self.time=ev[perm];is_in=perm<N
    level=np.cumsum(np.where(is_in,1,-1));eid=np.arange(len(ev))
    group=(self.time//self.scale)*(T+1)+level;gorder=np.argsort(group,kind='stable')
    # Each positive (color,depth) group starts with an entry. The nearest active in a group is its latest entry at that depth.
    prev=np.maximum.accumulate(np.where(is_in[gorder],eid,-1));active=np.full(len(ev),-1,int);positive=level[gorder]>0
    active[gorder[positive]]=perm[gorder[prev[positive]]]//m;self.active=active
 def next(self,vertex_t,vertex_s,k):
    key=k*self.scale+self.entry[vertex_t,vertex_s];u=np.searchsorted(self.time,key,'right')-1
    good=(u>=0)&(self.time[u]//self.scale==k)
    return np.where(good,self.active[u],-1)
def indexed(x,F,L):
    start=time.perf_counter();x=np.asarray(x,int);T=len(x);A,m=F.shape
    v,state,first=prep(x,F,L);idx=Ancestor(x,F);built=time.perf_counter();sc=np.zeros((A*m,m));old=F.ravel()
    r,u=np.where((first[:,None]<T)&(old[:,None]!=np.arange(m)));p=first[r];queries=0;rounds=0
    while len(p):
        # Every live (r,u) has its OWN genuine next trigger, not every mark of the raw input symbol.
        sc[r,u]+=v[p+1,u]-v[p+1,old[r]];queries+=len(p);rounds+=1;ok=p+1<T
        p=idx.next(p[ok]+1,u[ok],r[ok]);q=p>=0;p=p[q];r=r[ok][q];u=u[ok][q]
    return sc.reshape(A,m,m),dict(prepare=built-start,evaluate=time.perf_counter()-built,triggers=queries,rounds=rounds,index_bytes=idx.entry.nbytes+idx.time.nbytes+idx.active.nbytes,common_value_bytes=v.nbytes)
def gapmaps(x,F):
    T=len(x);A,m=F.shape;raw_next=np.full(A,T);nxt=np.empty(T,int)
    for i in range(T-1,-1,-1):nxt[i]=raw_next[x[i]];raw_next[x[i]]=i
    # Only the next observed occurrence of the raw symbol matters. No q*T*logT storage: rotate one doubling block table.
    i=np.arange(T);pos=i+1;gap=nxt-pos;G=np.tile(np.arange(m),(T,1));Fpow=F[x].copy();p=1
    while p<=gap.max(initial=0):
        w=(gap&p)>0
        if w.any():G[w]=Fpow[pos[w,None],G[w]];pos[w]+=p
        if 2*p<=gap.max(initial=0):
            new=Fpow.copy()
            if p<T:new[:-p]=Fpow[np.arange(p,T)[:,None],Fpow[:-p]]
            Fpow=new
        p*=2
    return G
def exogenous(x,F,L):
    start=time.perf_counter();x=np.asarray(x,int);T=len(x);A,m=F.shape
    v,base,first=prep(x,F,L);G=gapmaps(x,F);built=time.perf_counter();sc=np.zeros((A,m,m));lanes=hits=0
    for a in np.unique(x):
        ii=np.where(x==a)[0];states=np.nonzero(first[a*m:(a+1)*m]<T)[0];r,u=np.where(F[a,states][:,None]!=np.arange(m)[None,:]);r=states[r];cur=np.full(len(r),base[ii[0]])
        temp=np.zeros(len(r));lanes+=len(r)*len(ii)
        for j in ii:
            fire=cur==r;hits+=int(fire.sum());nexts=F[a,cur]
            if fire.any():
                temp[fire]+=v[j+1,u[fire]]-v[j+1,nexts[fire]];nexts[fire]=u[fire]
            cur=G[j,nexts]
        sc[a,r,u]=temp
    return sc,dict(prepare=built-start,evaluate=time.perf_counter()-built,exogenous_lanes=lanes,triggers=hits,gapmap_bytes=G.nbytes,common_value_bytes=v.nbytes)
def replay(x,F,L,a,s,v):
 k=0.;st=0
 for i,b in enumerate(x):
    k+=L[i,st];st=v if (b==a and st==s) else F[b,st]
 return k
