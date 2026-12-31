"""Full-score agglomeration of a learned softmax similarity hierarchy. Group/score proposals never see eval."""
import numpy as np,math,time
from pretrain_architecture_categorical_partition_codec_20261231 import labels,var,unpack_part
from pretrain_architecture_categorical_hierarchy_codec_20261231 import packtree
def mat(e,nodes):
    S=np.eye(257,dtype=np.int16)*e;cs=[{i} for i in range(257)]
    for a,b,v in nodes:
        A=list(cs[a]);B=list(cs[b]);S[np.ix_(A,B)]=v;S[np.ix_(B,A)]=v;cs.append(cs[a]|cs[b])
    return S
def basepred(z,V,e,nodes):
    mp={y:i for i,g in enumerate(V) for y in g};ys=np.array([mp[y] for y in z.y]);W=np.exp2(mat(e,nodes).astype(float))
    a=len(V);N=np.empty(z.n);D=np.empty(z.n)
    for t,(k,y) in enumerate(zip(z.q,ys)):
        if t%z.page==0:H=np.zeros((257,a));den=np.zeros(257)
        N[t]=H[k,y];D[t]=den[k];H[:,y]+=W[:,k];den+=W[:,k]
    return N,D
def candidate(a,b,c,d,base,z): # N0,N1,D0,D1, base=source group mass, z=mixture ticket probability
    pool={}
    def rows(e):
        if e not in pool:
            u=2.**e;dn=c+u*d;att=np.divide(a+u*b,dn,out=base.copy(),where=dn>0)
            pool[e]=np.log1p(z*(att/base-1))
        return pool[e]
    best=(float(rows(0).sum()),0);old=best[0];calls=0;todo=[(-128,0),(0,127)]
    for l,r in todo:
        for h in (l,r):
            w=float(rows(h).sum())
            if w>best[0]:best=w,h
    while todo:
        l,r=todo.pop()
        if r<=l+1:continue
        if np.maximum(rows(l),rows(r)).sum()<=best[0]+1e-10:continue
        e=(r+l)//2;w=float(rows(e).sum());calls+=1
        if w>best[0]+1e-10 or (abs(w-best[0])<=1e-10 and abs(e)<abs(best[1])):best=w,e
        todo.extend(((l,e),(e,r)))
    return best[0]-old,best[1],calls
def treefit(z,initial,cap):
    T=time.perf_counter();t,e,_,val=unpack_part(initial)
    V=list(val);seen=set().union(*V) if V else set();V+= [{int(q)} for q in np.unique(z.y) if q not in seen]
    roots=[(int(next(iter(a))),a) for a in z.K0];nodes=[];log=[];probes=0;uppers=0
    while True:
        P=[g for j,g in roots];d=z.gather(P,V,0,'K');N,D=basepred(z,V,e,nodes);bc=d['bc'];g=t/256
        oldrat=np.divide(N,D,out=bc.copy(),where=D>0)/bc;old=np.log1p(g*(oldrat-1));m=len(P)
        low=np.zeros((m,m));high=np.zeros_like(low);by=[np.where(d['q']==i)[0] for i in range(m)]
        for i,ix in enumerate(by):
            if not len(ix):continue
            h=d['h'][ix].astype(float);k=d['d'][ix].astype(float);base=bc[ix,None]
            a=np.maximum(0,N[ix,None]-h);c=np.maximum(0,D[ix,None]-k)
            for co,G in ((2.**-128,low),(2.**127,high)):
                dn=c+co*k;att=np.divide(a+co*h,dn,out=np.broadcast_to(base,dn.shape).copy(),where=dn>0)
                # rows in diagonal i itself are not evaluated as cross-group edits
                vl=np.log1p(g*(att/base-1));G[i]=np.maximum(old[ix,None],vl).sum(axis=0)-old[ix].sum()
        bound=np.maximum(low+low.T,high+high.T)
        current=packtree(t,e,nodes,V);ops=[];best=(0,None)
        for i in range(m):
            for j in range(i):
                a,b=roots[j][0],roots[i][0];cost=len(var(a))+len(var(b))+1+len(var(len(nodes)+1))-len(var(len(nodes)))
                if len(current)+cost>cap:continue
                net=bound[j,i]-cost*8*math.log(2);uppers+=1
                if net>1e-8:ops.append((net,i,j,cost))
        ops.sort(reverse=True)
        for ub,i,j,cost in ops:
            if ub<=best[0]+1e-8:break
            h=np.r_[by[i],by[j]];other=np.r_[np.full(len(by[i]),j),np.full(len(by[j]),i)]
            b=d['h'][h,other].astype(float);dd=d['d'][h,other].astype(float)
            gg,ex,calls=candidate(np.maximum(0,N[h]-b),b,np.maximum(0,D[h]-dd),dd,bc[h],g);net=gg-cost*8*math.log(2);probes+=1
            if net>best[0]+1e-8:best=(net,(i,j,gg,ex,cost))
        if best[1] is None:break
        i,j,gg,ex,cost=best[1];u,A=roots[i];v,B=roots[j];nodes.append((u,v,ex))
        roots=[a for jj,a in enumerate(roots) if jj not in (i,j)]+[(256+len(nodes),A|B)]
        log.append(dict(gain=gg,net=best[0],cost=cost,score=ex))
        # Refit existing mixture rate using the true new normalized head.
        N,D=basepred(z,V,e,nodes);t,_=z.rates(np.divide(N,D,out=bc.copy(),where=D>0)/bc)
    ret=packtree(t,e,nodes,V);gg=float(np.log1p(t/256*(oldrat-1)).sum())
    return dict(wire=ret.hex(),bytes=len(ret),gain=gg,priced=gg-8*math.log(2)*len(ret),nodes=nodes,steps=log,
                candidates_bound=uppers,candidates_explicit=probes,rate=t,diagonal=e,seconds=time.perf_counter()-T)
