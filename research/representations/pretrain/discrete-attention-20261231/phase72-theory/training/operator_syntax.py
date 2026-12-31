"""OPG1 finite executable opaque operator grammar and exact syntax quotient.

No arithmetic semantics, external corpus, or supplied parse trees. Arbitrary
binary lookup tables, learned raw byte atoms/operators, optional opaque grouping
tokens. Conditional output bank is finite; invalid input uses proper base.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from itertools import product
from time import perf_counter
from math import gcd
from heapq import heappush,heappop

class Refuse(RuntimeError):pass

def put(x):
    if type(x)is not int or x<0:raise ValueError('ULEB')
    z=bytearray()
    while x>=128:z.append((x&127)|128);x>>=7
    z.append(x);return bytes(z)
def get(z,p):
    a=p;n=s=0
    while p<len(z):
        x=z[p];p+=1;n|=(x&127)<<s
        if x<128:
            if z[a:p]!=put(n):raise ValueError('noncanonical ULEB')
            return n,p
        s+=7
    raise ValueError('truncated ULEB')
def field(x):return put(len(x))+x
def readfield(z,p):
    n,p=get(z,p)
    if p+n>len(z):raise ValueError('field extent')
    return z[p:p+n],p+n

def pack(V,w):
    n=0
    for i,v in enumerate(V):
        if not 0<=v<(1<<w):raise ValueError('packed value')
        n|=v<<(i*w)
    return n.to_bytes((len(V)*w+7)//8,'little')
def unpack(z,p,n,w):
    k=(n*w+7)//8
    if p+k>len(z):raise ValueError('packed extent')
    x=int.from_bytes(z[p:p+k],'little')
    if x>>(n*w):raise ValueError('nonzero padding')
    return tuple((x>>(i*w))&((1<<w)-1)for i in range(n)),p+k

@dataclass(frozen=True)
class Priority:
    rank:tuple # low first: weaker operator
    assoc:tuple # 1 left reduce, 0 right shift, one per rank level
    def __post_init__(self):
        K=len(self.rank);L=len(self.assoc)
        if K<1 or tuple(sorted(set(self.rank)))!=tuple(range(L))or any(a not in(0,1)for a in self.assoc):raise ValueError('contiguous weak precedence levels')
    def reduce(self,a,b):
        x=self.rank[a];y=self.rank[b]
        return x>y or(x==y and self.assoc[x]==1)
    def bits(self,K=None):
        K=len(self.rank)if K is None else K
        return {(a,b):int(self.reduce(a,b))for a in range(K)for b in range(K)}
    def rankwire(self):
        L=len(self.assoc);w=(L-1).bit_length()
        return put(L)+pack(self.rank,w)+pack(self.assoc,1)

def rankread(z,p,K):
    L,p=get(z,p)
    if not 1<=L<=K:raise ValueError('precedence level count')
    R,p=unpack(z,p,K,(L-1).bit_length());A,p=unpack(z,p,L,1)
    return Priority(R,A),p

def constraint_graph(K,R):
    """Exact weak order feasibility of a partial ordered comparison map.
    R[a,b]=1 means earlier a must reduce vs incoming b (equality left).
    Every edge u→v means p_u<=p_v, with specified equality assoc.
    """
    if K<1:raise ValueError('operator count')
    E=[];A=[[]for _ in range(K)];B=[[]for _ in range(K)]
    for (a,b),r in R.items():
        if not 0<=a<K or not 0<=b<K or r not in(0,1):raise ValueError('partial ordered precedence')
        u,v=(b,a)if r else(a,b);E.append((u,v,int(r)));A[u].append(v);B[v].append(u)
    seen=set();order=[]
    for i in range(K):
        if i in seen:continue
        seen.add(i);Q=[(i,0)]
        while Q:
            x,j=Q[-1]
            if j==len(A[x]):order.append(x);Q.pop();continue
            y=A[x][j];Q[-1]=(x,j+1)
            if y not in seen:seen.add(y);Q.append((y,0))
    comp=[-1]*K;members=[]
    for i in reversed(order):
        if comp[i]>=0:continue
        c=len(members);V=[];Q=[i];comp[i]=c
        while Q:
            x=Q.pop();V.append(x)
            for y in B[x]:
                if comp[y]<0:comp[y]=c;Q.append(y)
        members.append(tuple(sorted(V)))
    n=len(members);pred=[defaultdict(set)for _ in range(n)];force=[None]*n;out=[set()for _ in range(n)]
    for u,v,r in E:
        c,d=comp[u],comp[v]
        if c==d:
            if force[c] is not None and force[c]!=r:return None
            force[c]=r
        else:pred[d][c].add(r);out[c].add(d)
    degree=[len(x)for x in pred];H=[]
    for c,d in enumerate(degree):
        if not d:heappush(H,(members[c],c))
    topo=[]
    while H:
        _,c=heappop(H);topo.append(c)
        for d in out[c]:
            degree[d]-=1
            if not degree[d]:heappush(H,(members[d],d))
    if len(topo)!=n:raise AssertionError('SCC DAG')
    return comp,members,pred,force,topo

def canonical_priority(K,R):
    V=constraint_graph(K,R)
    if V is None:return None
    comp,members,pred,force,topo=V;rank={c:i for i,c in enumerate(topo)}
    P=Priority(tuple(rank[c]for c in comp),tuple(0 if force[c]is None else force[c]for c in topo))
    if any(int(P.reduce(a,b))!=r for(a,b),r in R.items()):raise AssertionError('canonical precedence constraints')
    return P

def minimum_priority(K,R,*,state_cap=None,deadline=float('inf')):
    """Exact minimum number of levels (hence min packed rank byte size)
    if BFS complete. For a fixed assoc sequence maximal admissible
    downset layer is componentwise earliest feasible schedule.
    """
    V=constraint_graph(K,R)
    if V is None:return None,dict(complete=True,feasible=False)
    comp,members,pred,force,topo=V;n=len(members);full=(1<<n)-1;H={0:None};Q=deque([0]);depth={0:0};ntrans=0;fallback=canonical_priority(K,R)
    best_lower=1;complete=True
    if state_cap is not None and state_cap<1:return fallback,dict(complete=False,feasible=True,states=0,transitions=0,levels=len(fallback.assoc),lower_levels=1)
    while Q:
        if perf_counter()>=deadline:complete=False;break
        m=Q.popleft();best_lower=depth[m]+1
        for a in (0,1):
            z=0
            for c in topo:
                if m>>c&1 or(force[c] is not None and force[c]!=a):continue
                if all(m>>u&1 or(z>>u&1 and L=={a})for u,L in pred[c].items()):z|=1<<c
            if not z:continue
            u=m|z;ntrans+=1
            if u in H:continue
            if state_cap is not None and len(H)>=state_cap:complete=False;break
            H[u]=(m,z,a);depth[u]=depth[m]+1;Q.append(u)
            if u==full:
                A=[];W=[];q=u
                while q:
                    q,z,a=H[q];A.append(a);W.append(z)
                A.reverse();W.reverse();rank=[None]*n
                for i,z in enumerate(W):
                    for c in range(n):
                        if z>>c&1:rank[c]=i
                P=Priority(tuple(rank[c]for c in comp),tuple(A))
                if any(int(P.reduce(a,b))!=r for(a,b),r in R.items()):raise AssertionError('minimum level constraints')
                return P,dict(complete=True,feasible=True,states=len(H),transitions=ntrans,levels=len(A),lower_levels=len(A))
        if not complete:break
    return fallback,dict(complete=False,feasible=True,states=len(H),transitions=ntrans,levels=len(fallback.assoc),lower_levels=min(best_lower,len(fallback.assoc)))

def apply(T,C,a,b):return T[a*C+b]

def conflicts(T,C):
    """Ordered mixed rotations, exact finite all-carrier witnesses.
    If all states writable by atoms (or explicit groups), iff criterion.
    """
    W={}
    for a,A in enumerate(T):
        for b,B in enumerate(T):
            for x,y,z in product(range(C),repeat=3):
                L=apply(B,C,apply(A,C,x,y),z);R=apply(A,C,x,apply(B,C,y,z))
                if L!=R:W[a,b]=(x,y,z,L,R);break
    return W

def observable(T,C,P):
    W=conflicts(T,C);return {k:int(P.reduce(*k))for k in sorted(W)}

def equivalent(T,C,P,Q):return all(P.reduce(*k)==Q.reduce(*k)for k in conflicts(T,C))
def shortest_witness(T,C,P,Q):
    for k,v in conflicts(T,C).items():
        if P.reduce(*k)!=Q.reduce(*k):return k,v
    return None

def tablewire(T,C):
    if len(T)!=C*C or any(type(x)is not int or not 0<=x<C for x in T):raise ValueError('finite operator table')
    W=(C-1).bit_length();A=[b'\0'+pack(T,W)]
    for d in set(T):
        R=[(i,y)for i,y in enumerate(T)if y!=d];A.append(b'\1'+put(d)+put(len(R))+b''.join(put(i)+put(y)for i,y in R))
    return min(A,key=lambda z:(len(z),z))
def tableread(z,p,C):
    a=p;m=z[p];p+=1
    if m==0:T,p=unpack(z,p,C*C,(C-1).bit_length())
    elif m==1:
        d,p=get(z,p);n,p=get(z,p);T=[d]*(C*C);j=-1
        for _ in range(n):
            i,p=get(z,p);y,p=get(z,p)
            if not j<i<C*C or y==d:raise ValueError('sparse table')
            T[i]=y;j=i
        T=tuple(T)
    else:raise ValueError('table codec')
    if tablewire(T,C)!=z[a:p]:raise ValueError('canonical table bytes')
    return T,p

def syntaxwire(T,C,P):
    W=observable(T,C,P);K=len(T);Q=canonical_priority(K,W)
    if Q is None:raise AssertionError('actual ranks imply feasible comparisons')
    # Include canonical SCC representation too so signature decode can
    # reserialize identically. Encoded ranks may be another equivalent
    # compact representative; no global minimal code unless min_levels run.
    A=[b'\0'+P.rankwire(),b'\0'+Q.rankwire(),b'\1'+pack(tuple(W.values()),1)]
    return min(A,key=lambda z:(len(z),z))

def syntaxread(z,p,T,C):
    a=p;m=z[p];p+=1;K=len(T)
    if m==0:P,p=rankread(z,p,K)
    elif m==1:
        W=tuple(sorted(conflicts(T,C)));bits,p=unpack(z,p,len(W),1);P=canonical_priority(K,dict(zip(W,bits)))
        if P is None:raise ValueError('observable comparison conflict')
    else:raise ValueError('syntax representation')
    if syntaxwire(T,C,P)!=z[a:p]:raise ValueError('canonical syntax bytes')
    return P,p

@dataclass(frozen=True)
class Base:
    outputs:tuple # sorted opaque answer spellings, all finite
    tickets:tuple # positive primitive integer masses
    def __post_init__(self):
        if len(self.outputs)<2 or tuple(sorted(set(self.outputs)))!=self.outputs or any(not isinstance(x,bytes)or not x for x in self.outputs):raise ValueError('opaque output bank')
        if len(self.tickets)!=len(self.outputs)or any(type(x)is not int or x<=0 for x in self.tickets)or gcd(*self.tickets)!=1:raise ValueError('positive primitive base tickets')
    @property
    def C(self):return len(self.outputs)
    def wire(self):return b'OPB1'+put(self.C)+b''.join(field(x)+put(t)for x,t in zip(self.outputs,self.tickets))
    def law(self):return tuple(F(t,sum(self.tickets))for t in self.tickets)
    @classmethod
    def read(cls,z):
        if z[:4]!=b'OPB1':raise ValueError('base magic')
        C,p=get(z,4);A=[];T=[]
        for _ in range(C):
            x,p=readfield(z,p);t,p=get(z,p);A.append(x);T.append(t)
        M=cls(tuple(A),tuple(T))
        if p!=len(z)or M.wire()!=z:raise ValueError('base code')
        return M

@dataclass(frozen=True)
class Program:
    base:Base
    atoms:tuple # sorted (raw spelling,value)
    ops:tuple # sorted (raw spelling,table)
    priority:Priority
    group:tuple=() # arbitrary unique lexical open/close strings if present
    gate:tuple=(1,1) # fallback/native odds
    def __post_init__(self):
        C=self.base.C
        if not self.atoms or self.atoms!=tuple(sorted(self.atoms))or len({k for k,v in self.atoms})!=len(self.atoms)or any(not isinstance(k,bytes)or not k or type(v)is not int or not 0<=v<C for k,v in self.atoms):raise ValueError('raw atom lexicon')
        if not self.ops or self.ops!=tuple(sorted(self.ops))or len({k for k,v in self.ops})!=len(self.ops)or any(not isinstance(k,bytes)or not k for k,v in self.ops)or len(self.priority.rank)!=len(self.ops):raise ValueError('raw operator lexicon')
        for k,T in self.ops:tablewire(T,C)
        if self.group and(len(self.group)!=2 or any(not isinstance(x,bytes)or not x for x in self.group)):raise ValueError('group spelling')
        a,b=self.gate
        if type(a)is not int or type(b)is not int or min(a,b)<0 or a+b<=0 or gcd(a,b)!=1:raise ValueError('primitive gate')
    @property
    def C(self):return self.base.C
    @property
    def tables(self):return tuple(T for k,T in self.ops)
    def wire(self):
        z=bytearray(b'OPG1'+field(self.base.wire())+put(len(self.atoms)))
        for x,v in self.atoms:z+=field(x)+put(v)
        z+=put(len(self.ops))
        for x,T in self.ops:z+=field(x)+tablewire(T,self.C)
        z+=bytes([int(bool(self.group))])
        if self.group:z+=field(self.group[0])+field(self.group[1])
        z+=put(self.gate[0])+put(self.gate[1])+syntaxwire(self.tables,self.C,self.priority)
        return bytes(z)
    @classmethod
    def read(cls,z):
        if z[:4]!=b'OPG1':raise ValueError('grammar magic')
        B,p=readfield(z,4);B=Base.read(B);n,p=get(z,p);A=[];O=[]
        for _ in range(n):
            x,p=readfield(z,p);v,p=get(z,p);A.append((x,v))
        n,p=get(z,p)
        for _ in range(n):
            x,p=readfield(z,p);T,p=tableread(z,p,B.C);O.append((x,T))
        h=z[p];p+=1
        if h==1:a,p=readfield(z,p);b,p=readfield(z,p);G=(a,b)
        elif h==0:G=()
        else:raise ValueError('group flag')
        a,p=get(z,p);b,p=get(z,p);P,p=syntaxread(z,p,tuple(T for k,T in O),B.C)
        M=cls(B,tuple(A),tuple(O),P,G,(a,b))
        if p!=len(z)or M.wire()!=z:raise ValueError('actual grammar code')
        return M
    def token_trie(self):
        X={}
        def add(k,t):
            q=X
            for b in k:q=q.setdefault(b,{})
            q.setdefault(None,[]).append(t)
        for k,v in self.atoms:add(k,('a',v))
        for j,(k,T)in enumerate(self.ops):add(k,('o',j))
        if self.group:add(self.group[0],('(',0));add(self.group[1],(')',0))
        return X
    def lex(self,raw,record_cap=None,deadline=float('inf')):
        X=self.token_trie();n=len(raw);L=[[]for _ in range(n+1)];records=0
        for i in range(n):
            if perf_counter()>=deadline:raise Refuse('lexical arc deadline')
            q=X
            for j in range(i,n):
                if raw[j]not in q:break
                q=q[raw[j]]
                for t in q.get(None,()):
                    records+=1
                    if record_cap is not None and records>record_cap:raise Refuse('lexical arc records')
                    L[i].append((j+1,t))
        return L
    def unique(self,L):
        n=len(L)-1;N=[0]*(n+1);N[n]=1
        for i in range(n-1,-1,-1):N[i]=min(2,sum(N[j]for j,t in L[i]))
        if N[0]!=1:return N[0],None
        T=[];i=0
        while i<n:
            j,t=next((j,t)for j,t in L[i]if N[j]);T.append(t);i=j
        return 1,T
    def eval_tokens(self,T):
        V=[];S=[];expect=True
        def reduce():
            if len(V)<2:raise ValueError('operand')
            b=V.pop();a=V.pop();o=S.pop();V.append(apply(self.ops[o][1],self.C,a,b))
        try:
            for typ,t in T:
                if typ=='a' and expect:V.append(t);expect=False
                elif typ=='(' and expect:S.append(None)
                elif typ==')' and not expect:
                    while S and S[-1]is not None:reduce()
                    if not S:return None
                    S.pop()
                elif typ=='o' and not expect:
                    while S and S[-1]is not None and self.priority.reduce(S[-1],t):reduce()
                    S.append(t);expect=True
                else:return None
            if expect:return None
            while S:
                if S[-1]is None:return None
                reduce()
            return V[0]if len(V)==1 else None
        except ValueError:return None
    def counts(self,raw,*,record_cap=None,work_cap=None,deadline=float('inf'),force_chart=False):
        """Exact number of valid lexical+role tokenizations by result.
        Chart uses the unambiguous weak-level grammar per tokenization.
        Unique actual lexical path selects shunting-yard exact fallback.
        """
        C=self.C;L=self.lex(raw,record_cap,deadline);n=len(raw);records=sum(map(len,L));u,T=self.unique(L)
        if record_cap is not None and records>record_cap:raise Refuse('lexical arc records')
        if not force_chart and u<=1:
            y=self.eval_tokens(T)if T is not None else None;return tuple(int(y==i)for i in range(C)),dict(method='unique'if u else'no lexical path',lexical_records=records,chart_records=0,work=0)
        H=len(self.priority.assoc);E={};ops=[[]for _ in range(H)];opens=defaultdict(set);closes=defaultdict(set);atoms=defaultdict(Counter)
        for i,X in enumerate(L):
            for j,(typ,t)in X:
                if typ=='a':atoms[i,j][t]+=1
                elif typ=='o':ops[self.priority.rank[t]].append((i,j,t))
                elif typ=='(':opens[i].add(j)
                else:closes[j].add(i)
        work=0;stored=0
        def add(A,B):
            for y,m in B.items():A[y]+=m
        def store(k,A):
            nonlocal stored
            if A:
                stored+=len(A)
                if record_cap is not None and stored+records>record_cap:raise Refuse('chart nonzero records')
                E[k]=A
        for s in range(1,n+1):
            if perf_counter()>=deadline:raise Refuse('chart deadline')
            for i in range(n-s+1):
                j=i+s;A=atoms.get((i,j),Counter()).copy()
                for p in opens.get(i,()):
                    for q in closes.get(j,()):
                        work+=1
                        if work_cap is not None and work>work_cap:raise Refuse('chart group work')
                        if p<q:add(A,E.get((0,p,q),{}))
                store((H,i,j),A)
                for h in range(H-1,-1,-1):
                    A=E.get((h+1,i,j),Counter()).copy();a=self.priority.assoc[h]
                    for p,q,t in ops[h]:
                        work+=1
                        if work_cap is not None and work>work_cap:raise Refuse('chart arc scan work')
                        if not i<p<q<j:continue
                        X=E.get((h if a else h+1,i,p),{});Y=E.get((h+1 if a else h,q,j),{});work+=len(X)*len(Y)
                        if work_cap is not None and work>work_cap:raise Refuse('chart pair work')
                        U=self.ops[t][1]
                        for x,m in X.items():
                            for y,v in Y.items():A[apply(U,C,x,y)]+=m*v
                    store((h,i,j),A)
        V=E.get((0,0,n),{});return tuple(V.get(i,0)for i in range(C)),dict(method='chart',lexical_records=records,chart_records=stored,work=work)
    def law(self,raw,**kw):
        V,meta=self.counts(raw,**kw);B=self.base.law();a,b=self.gate;s=sum(V)
        if not s:return B,meta
        return tuple((a*p+b*F(v,s))/(a+b)for p,v in zip(B,V)),meta
    def answer(self,raw,y,**kw):
        if y not in self.base.outputs:return F(0)
        V,_=self.law(raw,**kw);return V[self.base.outputs.index(y)]

def recover_atomic_pairs(base,atom_keys,op_keys,examples,*,group=(),gate=(1,1)):
    """Exact hard-observation recovery when byte lexicon roles are
    uniquely known for these shallow rows; no parse annotations.
    Uses only one-atom and single-op observations to establish cells.
    Returns incomplete cells explicitly, not fabricated defaults.
    """
    C=base.C;A=tuple(sorted(atom_keys));O=tuple(sorted(op_keys));T={};M={};unknown=[]
    # Check UNIQUE full lexical-role path, not merely a shallow split.
    L=Program(base,tuple((x,0)for x in A),tuple((x,(0,)*(C*C))for x in O),Priority((0,)*len(O),(1,)),group,gate)
    shallow={}
    examples=tuple(examples)
    for x,y in examples:
        u,V=L.unique(L.lex(x))
        if u==1:shallow[x]=tuple(t for t,v in V)
    for x,y in examples:
        if y not in base.outputs:raise ValueError('answer outside declared bank')
        j=base.outputs.index(y)
        if shallow.get(x)==('a',)and x in A:
            if x in M and M[x]!=j:raise ValueError('inconsistent atom')
            M[x]=j
    for x,y in examples:
        if shallow.get(x)!=('a','o','a'):continue
        j=base.outputs.index(y);V=[]
        for a in M:
            if not x.startswith(a):continue
            for o in O:
                if not x[len(a):].startswith(o):continue
                b=x[len(a)+len(o):]
                if b in M:V.append((O.index(o),M[a],M[b]))
        if len(V)!=1 or x in A:continue
        k=V[0]
        if k in T and T[k]!=j:raise ValueError('inconsistent shallow cell')
        T[k]=j
    for j in range(len(O)):
        for a,b in product(range(C),repeat=2):
            if(j,a,b)not in T:unknown.append((j,a,b))
    return M,T,dict(unobserved_atoms=tuple(x for x in A if x not in M),unobserved_cells=tuple(unknown))

