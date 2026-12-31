"""CGM grouped incidence forest: exact binary interface, cutset conditioning.
Uses the same true variable-wire priced objective as cgm_groups. No hard cap here.
"""
from fractions import Fraction as F
from collections import Counter
from math import prod
from heapq import heappush,heappop
from cgm_groups import cost,factor,prefer

def best(A):
    z=None
    for a in A:
        if a is not None:z=a if z is None else prefer(z,a)
    return z
def weights(z):return tuple(None if r is None else r[0]for r in z)
def forced(z):return (F(1),None) if z==0 else (None,F(1))

def head(P,h,W,log):
    """Exact single-head suffix tree with arbitrary binary edge weights.
    Each weight already includes the incoming factor-tree child subtree.
    None is impossible; a zero likelihood remains a feasible witness.
    """
    Q=P.sizes[h];V=[None]*P.N;M=[None]*P.N
    for v in range(P.N-1,-1,-1):
        U=P.U[v].get(h)
        A=[]
        for q in range(Q):
            z=F(1)if U is None else U[q]
            for u in P.ch[v]:
                if M[u][q] is None:z=None;break
                z*=M[u][q][0]
            A.append(z)
        V[v]=A;log['head_label_cells']+=Q
        if v:
            t=[]
            for q,z in enumerate(A):
                if z is None:continue
                t.append((z,q));t.sort(key=lambda r:(-r[0],r[1]))
                if len(t)>2:t.pop()
            w0,w1=W[v];T=[]
            for q in range(Q):
                a=None if w0 is None or A[q] is None else (w0*A[q],q)
                b=None
                if w1 is not None:
                    for z,r in t:
                        if r!=q:b=(w1*z,r);break
                T.append(best((a,b)))
            M[v]=T;log['head_message_cells']+=Q
    z=best((p,q)for q,p in enumerate(V[0])if p is not None)
    if z is None:return None
    w,q=z;Y=[q]
    for v in range(1,P.N):
        a=M[v][Y[P.parents[v]]];assert a is not None;Y.append(a[1])
    return w,tuple(Y)

def group(C,incoming,k0,log):
    """Exact cardinality factor message. Sorted positive odds, robust zero DP."""
    children=sorted(incoming)
    if any(all(x is None for x in incoming[h])for h in children):return None
    if all(all(x is None or x>0 for x in incoming[h])for h in children):
        mass=F(1);Y={};K=k0;R=[]
        for h in children:
            a,b=incoming[h]
            if a is None:mass*=b;Y[h]=1;K+=1
            elif b is None:mass*=a;Y[h]=0
            else:mass*=a;Y[h]=0;R.append((b/a,h))
        R.sort(key=lambda r:(-r[0],r[1]));log['sorted_group_options']+=len(R)+1
        # Need only winning cutoff, not materialize a new full assignment at
        # every count. A fixed equal-ratio order and cutoff tie give deterministic witnesses;
        # exact objective value does not depend on that tie.
        scores=[mass*factor(cost(C,K))];p=mass
        for j,(r,h) in enumerate(R,1):
            p*=r;scores.append(p*factor(cost(C,K+j)))
        take=max(range(len(scores)),key=lambda i:(scores[i],-i))
        for _,h in R[:take]:Y[h]=1
        return scores[take],tuple((h,Y[h])for h in children)
    A={k0:(F(1),())}
    for h in children:
        B={}
        for k,(p,Y)in A.items():
            for z,q in enumerate(incoming[h]):
                if q is None:continue
                a=(p*q,Y+((h,z),));j=k+z
                B[j]=prefer(B[j],a)if j in B else a;log['zero_group_count_cells']+=1
        A=B
    return best((p*factor(cost(C,k)),Y)for k,(p,Y)in A.items())

class Incidence:
    def __init__(self,P):
        self.P=P;self.var=[tuple(h for h in sorted(a)if P.sizes[h]>1)for a in P.A]
        self.nodes=[('H',h)for h in P.active]+[('C',v)for v in range(1,P.N)if len(self.var[v])>=2]
        self.adj={u:[]for u in self.nodes};par={u:u for u in self.nodes}
        def root(u):
            while par[u]!=u:par[u]=par[par[u]];u=par[u]
            return u
        self.cut=[];E=0
        for n in self.nodes:
            if n[0]!='C':continue
            v=n[1]
            for h in self.var[v]:
                u=('H',h);a,b=root(u),root(n);E+=1
                if a==b:self.cut.append((h,v))
                else:
                    par[a]=b;self.adj[u].append(n);self.adj[n].append(u)
        self.cut=tuple(self.cut);self.cutset=set(self.cut);self.order=[];self.parent={};self.roots=[]
        for r in self.nodes:
            if r in self.parent:continue
            self.parent[r]=None;self.roots.append(r);todo=[r]
            for u in todo:
                for x in self.adj[u]:
                    if x==self.parent[u]:continue
                    assert x not in self.parent
                    self.parent[x]=u;todo.append(x)
            self.order.extend(todo)
        assert len(self.cut)==E-len(self.nodes)+len(self.roots)
    def local(self,n,incoming,out,z,fixed,log):
        P=self.P
        if n[0]=='H':
            h=n[1];W={}
            for v in range(1,P.N):
                if h not in self.var[v]:W[v]=(F(1),None)
                elif len(self.var[v])==1:W[v]=(F(1),factor(cost(P.C[v],1)))
                elif (h,v)in self.cutset:
                    W[v]=forced(fixed[h,v]) if (h,v)in fixed else (F(1),F(1))
                elif out==('C',v):W[v]=forced(z)
                else:W[v]=weights(incoming['C',v])
            return head(P,h,W,log)
        v=n[1]
        k=sum(fixed.get((h,v),0)for h in self.var[v] if (h,v)in self.cutset)
        if out is not None:k+=z
        I={h:weights(r)for (typ,h),r in incoming.items()}
        return group(P.C[v],I,k,log)
    def relaxed(self,fixed):
        assert set(fixed)<=self.cutset and all(v in (0,1)for v in fixed.values())
        P=self.P;L=Counter();M={};R={}
        for n in reversed(self.order):
            out=self.parent[n];I={v:M[v]for v in self.adj[n]if v!=out}
            if out is None:R[n]=self.local(n,I,None,None,fixed,L)
            else:M[n]=tuple(self.local(n,I,out,z,fixed,L)for z in (0,1))
            L['binary_interfaces']+=int(out is not None)
        if any(r is None for r in R.values()):return F(0),None,None,None,{},L
        upper=prod(r[0]for r in R.values());Y=[[0]*P.H for _ in range(P.N)]
        G={};todo=list(R.items())
        for n,w in todo:
            val,payload=w;out=self.parent[n]
            if n[0]=='H':
                h=n[1]
                for v,q in enumerate(payload):Y[v][h]=q
                for m in self.adj[n]:
                    if m==out:continue
                    v=m[1];z=int(payload[v]!=payload[P.parents[v]])
                    r=M[m][z];assert r is not None
                    G[h,v]=z;todo.append((m,r))
            else:
                v=n[1];Z=dict(payload)
                for m in self.adj[n]:
                    if m==out:continue
                    h=m[1];z=Z[h];r=M[m][z];assert r is not None
                    G[h,v]=z;todo.append((m,r))
        Y=tuple(map(tuple,Y))
        def change(h,v):return int(Y[v][h]!=Y[P.parents[v]][h])
        assert all(change(h,v)==z for (h,v),z in G.items()) and all(change(h,v)==z for (h,v),z in fixed.items())
        def rc(v,a,b):
            # Unfixed cut has independent context-side z=0 (optimal since cost monotone).
            return cost(P.C[v],sum(x!=y for x,y in zip(a,b))-sum(
                change(h,v)for h in self.var[v]if (h,v)in self.cutset and (h,v)not in fixed))
        assert P.evaluate(Y,rc)[0]==upper
        T,wire=P.evaluate(Y);mismatch={e:1 for e in self.cut if e not in fixed and change(*e)}
        return upper,T,Y,wire,mismatch,L
    def solve(self,max_relaxations):
        assert isinstance(max_relaxations,int)and max_relaxations>=1
        P=self.P;Y=tuple((0,)*P.H for _ in P.parents);L=Counter()
        inc,bits=P.evaluate(Y);ans=Y;todo=[];calls=serial=0
        def attempt(fixed):
            nonlocal inc,ans,bits,calls,serial
            U,T,Y,wire,R,log=self.relaxed(fixed);calls+=1;L.update(log)
            if T is not None and T>inc:inc,ans,bits=T,Y,wire
            if U>inc:
                assert R
                heappush(todo,(-U,serial,fixed,R));serial+=1;L['peak_open']=max(L['peak_open'],len(todo))
        attempt({})
        while todo and -todo[0][0]>inc:
            neg,i,F0,R=heappop(todo)
            if calls+2>max_relaxations:
                heappush(todo,(neg,i,F0,R));break
            e=min(R,key=lambda e:(-P.C[e[1]],e))
            for z in (0,1):
                f=F0.copy();f[e]=z;attempt(f)
            L['branched']+=1
        U=max(inc,-todo[0][0])if todo else inc
        assert P.evaluate(ans)==(inc,bits)
        L.update(relaxations=calls,cycle_rank=len(self.cut),incidence_nodes=len(self.nodes))
        return dict(lower=inc,upper=U,certified=U==inc,labels=ans,wire_bits=bits,ledger=dict(L))
