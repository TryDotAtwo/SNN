"""Mixed causal archive and genuinely generated native variable tapes.
Derive exact safe finite output-length bounds from rational factor progress.
The finite compiler uses implicit archive lag and explicit unresolved fresh lag.
"""
from fractions import Fraction as F
from dataclasses import dataclass
from collections import defaultdict,deque
from itertools import product
from math import prod
from pretrain_architecture_variable_binding_20261231 import Bindings,Source,add,mul,scale,combine_restrictions
from pretrain_architecture_async_factor_20261231 import FactorCompiler,Relation,concatfactor,prefixfactor,source_map,compare_laws

def live_edges(f):
    E=[(a,b,L)for a,ls in f.E.items()for b,L,w,m in ls if w]
    G=defaultdict(set);R=defaultdict(set)
    for a,b,L in E:G[a].add(b);R[b].add(a)
    def reach(seeds,A):
        S=set(seeds);todo=list(S)
        while todo:
            for j in A[todo.pop()]:
                if j not in S:S.add(j);todo.append(j)
        return S
    S=reach([q for q,w in f.initial.items()if w],G)&reach([q for q,w in f.final.items()if w],R)
    return S,[(a,b,L)for a,b,L in E if a in S and b in S]

def progress_bound(f,j,known):
    assert j in f.vars
    S,E=live_edges(f)
    ix=f.vars.index(j);B=[i for i,x in enumerate(f.vars)if x in known and x!=j]
    P=sum(known[f.vars[i]]for i in B)
    G={a:set()for a in S};R={a:set()for a in S};edges=[];prog=0
    for a,b,L in E:
        w=int(L[ix] is not None)
        if any(L[i] is not None for i in B):prog=max(prog,w);continue
        G[a].add(b);R[b].add(a);edges.append((a,b,w))
    order=[];seen=set()
    for a in S:
        if a in seen:continue
        # Iterative DFS with actual exit frames, no recursion depth cap.
        todo=[(a,False)]
        while todo:
            u,exit=todo.pop()
            if exit:order.append(u);continue
            if u in seen:continue
            seen.add(u);todo.append((u,True))
            for v in G[u]:
                if v not in seen:todo.append((v,False))
    cid={};n=0
    for a in reversed(order):
        if a in cid:continue
        todo=[a];cid[a]=n
        while todo:
            for v in R[todo.pop()]:
                if v not in cid:cid[v]=n;todo.append(v)
        n+=1
    D=[{}for _ in range(n)];deg=[0]*n
    for a,b,w in edges:
        u,v=cid[a],cid[b]
        if u==v:
            if w:return None # no structural bound from this particular B
        else:
            if v not in D[u]:deg[v]+=1
            D[u][v]=max(w,D[u].get(v,0))
    Q=deque(i for i in range(n)if deg[i]==0);d=[0]*n
    while Q:
        u=Q.popleft()
        for v,w in D[u].items():
            d[v]=max(d[v],d[u]+w);deg[v]-=1
            if deg[v]==0:Q.append(v)
    C=max(d,default=0)
    return {'bound':P*prog+(P+1)*C,'progress':P,'between_progress':C,'target_per_progress':prog,'bounded_vars':tuple(f.vars[i]for i in B),'live_states':len(S)}

def derive_bounds(relations,archive_bounds,free,declared=None):
    K=dict(archive_bounds);Fset=set(free);D=dict(declared or {})
    assert not set(K)&Fset and set(D)<=Fset
    assert all(isinstance(v,int)and v>=0 for v in (*K.values(),*D.values()))
    K.update(D);proof={j:{'external_restricted_bound':D[j]}for j in D}
    while True:
        add={}
        for j in Fset-set(K):
            C=[]
            for i,f in enumerate(relations):
                if j not in f.vars:continue
                x=progress_bound(f,j,K)
                if x is not None:C.append((x['bound'],i,x))
            if C:
                b,i,x=min(C,key=lambda a:(a[0],a[1]));add[j]=b;proof[j]={**x,'factor':i}
        if not add:break
        K.update(add)
    return {j:K[j]for j in Fset if j in K},proof,sorted(Fset-set(K))

class MixedFactorCompiler(FactorCompiler):
    def __init__(self,C,relations,free,bounds,restrict=None,schedule='lag'):
        super().__init__(C,relations,restrict,schedule,'implicit')
        self.free=set(free);self.bounds=dict(bounds)
        assert set(bounds)==self.free and all(v>=0 and isinstance(v,int)for v in bounds.values())
        assert all(0<=j<C.n and C.src[j].cut==0 for j in self.free)
    def initial(self):
        return {(cs,tuple(t[:2]+(b'',)+t[3:]if j in self.free else t for j,t in enumerate(ts))):w for (cs,ts),w in super().initial().items()}
    def unread(self,t,slot):
        return t[3][slot] if t[2] is None else len(t[2])-t[3][slot]
    def metrics(self,st):
        cs,ts=st
        level=sum(t[0] if j in self.free else self.C.A.l[t[0]]for j,t in enumerate(ts))
        lag=sum(self.unread(t,g)for t in ts for g in range(len(t[3])))
        logical=sum(max(self.unread(t,g)for g in range(len(t[3])))for t in ts)
        physical=sum(len(ts[j][2])for j in self.free)
        self.stats['peak_buffer_bytes']=max(self.stats['peak_buffer_bytes'],physical)
        self.stats['peak_logical_buffer']=max(self.stats['peak_logical_buffer'],logical)
        self.stats['peak_total_lag']=max(self.stats['peak_total_lag'],lag)
        return level,-lag,sum(c is None for c in cs)
    def take(self,j,i,t,x):
        if j not in self.free:return super().take(j,i,t,x)
        if x is None:return [(t,self.one,None)]
        a,q,b,off,cl,z=t;slot=self.slot[j,i];p=off[slot];u=list(off);u[slot]+=1
        if p<len(b):
            if b[p]!=x:return []
            return [(self.trim(a,q,b,u,cl,z),self.one,None)]
        assert p==len(b)
        if cl or a>=self.bounds[j]:return []
        if j in self.fix:
            r,e=self.fix[j]
            if z==len(r):
                if e:return []
            else:
                if r[z]!=x:return []
                z+=1
        return [(self.trim(a+1,q2,b+bytes([x]),u,cl,z),w,x)for q2,w in self.C.edge.get((j,x,False),{}).get(q,())]
    def end(self,st):
        cs,ts=st
        if any(c is not None for c in cs):return self.zero
        acc=F(1)
        for j,(a,q,b,off,cl,z)in enumerate(ts):
            if not a or j in self.fix and z<len(self.fix[j][0]):return self.zero
            s=self.C.src[j];acc*=F(s.u[q])
            if j not in self.free:acc*=F(self.C.count[s.cut][a])
        return scale(self.one,acc)
    def output(self,j,prefix=b''):
        if self.graph is not None:return super().output(j,prefix)
        def event(r,e):
            rr=combine_restrictions([self.fix[j],(r,e)]if j in self.fix else [(r,e)])
            if rr is None:return self.zero
            C=MixedFactorCompiler(self.C,self.R,self.free,self.bounds,{**self.fix,j:rr},self.schedule)
            v=C.stream()
            for k in ('successor_edges','stream_paths'):self.stats[k]+=C.stats[k]
            return v
        d=event(prefix,False)[0]
        if not d:return None
        if j in self.free:A=self.C.src[j].M.E
        else:
            a=self.C.A.walk(prefix);assert a>=0;A=self.C.A.to[a]
        z={None:event(prefix,True)[0]/d}
        for x in A:
            m=event(prefix+bytes([x]),False)[0]
            if m:z[x]=m/d
        assert sum(z.values())==1
        return z

def equality_factor(A,k,i,j):
    E={0:[(0,(x,x),F(1),(0,)*k)for x in A]}
    return Relation((i,j),{0:1},{0:1},E)
def eval_string(s,y):
    M,N=s.M.product(y)
    a=sum(s.v[i]*M[i][j]*s.u[j]for i in range(s.M.n)for j in range(s.M.n))
    return (a,)+tuple(sum(s.v[i]*B[i][j]*s.u[j]for i in range(s.M.n)for j in range(s.M.n))for B in N)
def mixedtest():
    import random,json
    from pretrain_architecture_allspan_snapshot_20261231 import Weighted
    R=random.Random(20261231);ncheck=0;novel=[]
    for case in range(8):
        raw=bytes(R.randrange(3)for _ in range(6));A=sorted(set(raw));k=1
        def source(cut,free=False):
            E={x:[(s,(s+x)%2,F(1+R.randrange(2)),(x,))for s in range(2)]for x in (sorted(set(A)|{3,4})if free else A)}
            return Source(Weighted(E,2,[0]),(F(1),F(0)),(F(1),F(1)),cut)
        # First two archive variables, third genuinely generated.
        src=[source(6),source(5),source(0,True)];B=Bindings(raw,src);rs=[concatfactor(A,k)]
        b,prof,unknown=derive_bounds(rs,{0:6,1:5},{2});assert b=={2:11}and not unknown
        W=[source_map(raw,s)for s in src];H=[((x,y,x+y),mul(mul(u,v),eval_string(src[2],x+y)))for x,u in W[0].items()for y,v in W[1].items()]
        for fix in [{},{2:(bytes([A[0]]),False)},{0:(raw[:2],True),2:(raw[:1],False)},{2:(b'\xff',True)}]:
            C=MixedFactorCompiler(B,rs,{2},b,fix);C.build();V=[(y,w)for y,w in H if all(y[j]==r if e else y[j].startswith(r)for j,(r,e)in fix.items())]
            z=B.zero
            for y,w in V:z=add(z,w)
            assert C.mass()==z;ncheck+=1
            for j in range(3):
                for r in [b'',raw[:1],b'\xff']:
                    compare_laws(C,V,j,r);ncheck+=1
        tot=sum(w[0]for y,w in H);new=sum(w[0]for y,w in H if y[2]not in raw)
        assert new>0;novel.append(str(new/tot))
        # Two genuinely generated variables; learnable relational constraint
        # graph gives second bound only after first equality transfer.
        src=[source(4),source(0,True),source(0,True)];B=Bindings(raw,src)
        rs=[concatfactor(A,k),equality_factor(A,k,0,1)]
        b,pr,unknown=derive_bounds(rs,{0:4},{1,2});assert b=={1:4,2:8}and not unknown
        W=source_map(raw,src[0]);V=[((x,x,x+x),mul(mul(w,eval_string(src[1],x)),eval_string(src[2],x+x)))for x,w in W.items()]
        z=B.zero
        for y,w in V:z=add(z,w)
        for schedule in ['lag','serial']:
            C=MixedFactorCompiler(B,rs,{1,2},b,schedule=schedule);C.build();assert C.mass()==z;ncheck+=1
            for j in range(3):
                compare_laws(C,V,j,b'');ncheck+=1
        if case==0:
            C=MixedFactorCompiler(B,rs,{1,2},b);assert not C.build(max_states=0);assert C.mass()==z;ncheck+=1
            compare_laws(C,V,2,b'');ncheck+=1
    # Raw free insertion transducer derives output bound from actual
    # no-progress SCC path; arbitrary raw labels, no semantic dataset.
    raw=bytes([0,1,0,1]);A=[0,1];M=Weighted({x:[(0,0,F(1),(x,))]for x in range(5)},1,[0])
    src=[Source(M,(F(1),),(F(1),),4),Source(M,(F(1),),(F(1),),0)];B=Bindings(raw,src)
    rs=[Relation((0,1),{0:1},{2:1},{0:[(1,(None,3),1,(0,))],1:[(2,(None,4),1,(0,))],2:[(0,(x,x),1,(1,))for x in A]})]
    b,p,u=derive_bounds(rs,{0:4},{1});assert b=={1:14}and p[1]['between_progress']==2
    H=[]
    for x,w in source_map(raw,src[0]).items():
        y=bytes([3,4])+b''.join(bytes([v,3,4])for v in x);v=mul(w,eval_string(src[1],y))
        v=(v[0],v[1]+v[0]*len(x));H.append(((x,y),v))
    C=MixedFactorCompiler(B,rs,{1},b);C.build()
    z=B.zero
    for y,w in H:z=add(z,w)
    assert C.mass()==z;ncheck+=1
    for r in [b'',bytes([3]),bytes([3,4]),bytes([3,4,0])]:compare_laws(C,H,1,r);ncheck+=1
    assert derive_bounds([Relation((0,),{0:1},{0:1},{0:[(0,(0,),1,())]})],{}, {0})[2]==[0];ncheck+=1
    return {'exact_checks':ncheck,'novel_output_mass_fraction':novel,'insertion_bound':p[1],'insertion_graph':C.stats}
if __name__=='__main__':
    import json
    print(json.dumps(mixedtest(),sort_keys=True))
