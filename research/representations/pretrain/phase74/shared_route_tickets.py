"""Shared nonnegative integer route tickets over arbitrary causal availability.

SRT1 portable extension: all active operator blobs, one shared gate, a
canonical dictionary of primitive ticket rows and causal-context references.
Availability is computed by the chosen operators; empty -> old branch,
nonempty but zero ticket mass -> uniform on available operators.

Training chart contract: each supplied arm's arcs are its exact whole
observed-prefix relative-to-common-base masses, including terminal censor
exactly once. Arm None means unavailable, distinct from available/no-match
(empty arcs). The graph is a finite forward DAG in raw time (hidden causal
state duplication is allowed). Chart compilation and independent causal raw
replay are caller responsibilities, not inferred from observed labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from math import gcd,lcm
from itertools import product
from time import perf_counter
from operator_syntax import put,get,field,readfield,pack,unpack

class Refuse(RuntimeError):pass

def ul(x):return len(put(x))
def primitive(V,active):
    A=tuple(x if i in active else 0 for i,x in enumerate(V))
    if any(type(x)is not int or x<0 for x in A):raise ValueError('integer tickets')
    if not active or len({A[j]for j in active})==1:return (0,)*len(A)
    d=gcd(*A);return tuple(x//d for x in A)

def law(t,A):
    A=tuple(A);d=sum(t[j]for j in A)
    return tuple(F(t[j],d)for j in A)if d else tuple(F(1,len(A))for j in A)if A else ()

def row_wire(t):
    K=len(t);I=[(j,x)for j,x in enumerate(t)if x];w=max(t,default=0).bit_length()
    return min((b'\0'+b''.join(map(put,t)),b'\1'+put(len(I))+b''.join(put(j)+put(x)for j,x in I),b'\2'+put(w)+pack(t,w)),key=lambda z:(len(z),z))

def row_read(z,K):
    p=1
    if z[0]==0:
        A=[]
        for _ in range(K):x,p=get(z,p);A.append(x)
    elif z[0]==1:
        n,p=get(z,p);A=[0]*K;last=-1
        for _ in range(n):
            j,p=get(z,p);v,p=get(z,p)
            if not last<j<K or v<=0:raise ValueError('ticket sparse index')
            A[j]=v;last=j
    elif z[0]==2:
        w,p=get(z,p);A,p=unpack(z,p,K,w)
    else:raise ValueError('ticket row mode')
    A=tuple(A)
    if p!=len(z)or row_wire(A)!=z:raise ValueError('noncanonical ticket row')
    return A

def refs_wire(ref):
    # Dictionary IDs fixed bit/byte widths; physical reference cost is
    # invariant under ID renaming. This matters for exact row-coordinate
    # price tiers, where sorted dictionary indices may move.
    w=max(ref,default=0).bit_length();k=(w+7)//8
    O=[b'\0'+pack(ref,w)]
    for j in sorted(set(ref)):
        E=[(i,v)for i,v in enumerate(ref)if v!=j]
        O.append(b'\1'+j.to_bytes(k,'little')+put(len(E))+b''.join(put(i)+v.to_bytes(k,'little')for i,v in E))
    return min(O,key=lambda z:(len(z),z))

@dataclass(frozen=True)
class Model:
    base:bytes
    ops:tuple # empty bytes OFF; active payloads have actual decoder ABI
    rows:tuple # tuple indexed by causal context, each K nonnegative tickets
    gate:tuple=(1,0) # old:native; old>0
    @classmethod
    def make(cls,base,ops,rows,gate):
        ops=tuple(ops);rows=tuple(map(tuple,rows));K=len(ops);R=len(rows)
        if K<1 or R<1 or any(not isinstance(x,bytes)for x in ops)or any(len(t)!=K or any(type(x)is not int or x<0 for x in t)for t in rows):raise ValueError('shared route ABI')
        a,b=gate
        if type(a)is not int or type(b)is not int or a<1 or b<0:raise ValueError('gate odds')
        A={j for j,x in enumerate(ops)if x}
        if not A or b==0:return cls(base,(b'',)*K,((0,)*K,)*R,(1,0))
        d=gcd(a,b);return cls(base,ops,tuple(primitive(t,A)for t in rows),(a//d,b//d))
    def wire(self):
        if self!=Model.make(self.base,self.ops,self.rows,self.gate):raise ValueError('canonical model required')
        if not any(self.ops):return self.base
        A=[(j,x)for j,x in enumerate(self.ops)if x];V=sorted(set(self.rows));I={r:i for i,r in enumerate(V)}
        return b'SRT1'+field(self.base)+put(len(self.ops))+put(len(self.rows))+put(len(A))+b''.join(put(j)+field(x)for j,x in A)+b''.join(map(put,self.gate))+put(len(V))+b''.join(field(row_wire(r))for r in V)+refs_wire(tuple(I[r]for r in self.rows))
    @classmethod
    def read(cls,z,base,K,R):
        if z==base:return cls.make(base,(b'',)*K,((0,)*K,)*R,(1,0))
        if z[:4]!=b'SRT1':raise ValueError('route magic')
        B,p=readfield(z,4);k,p=get(z,p);r,p=get(z,p);n,p=get(z,p)
        if (B,k,r)!=(base,K,R):raise ValueError('route ABI')
        O=[b'']*K;last=-1
        for _ in range(n):
            j,p=get(z,p);x,p=readfield(z,p)
            if not last<j<K or not x:raise ValueError('operator entry')
            O[j]=x;last=j
        a,p=get(z,p);b,p=get(z,p);n,p=get(z,p);V=[]
        for _ in range(n):x,p=readfield(z,p);V.append(row_read(x,K))
        mode=z[p];p+=1
        if not V:raise ValueError('route row bank')
        w=(len(V)-1).bit_length();k=(w+7)//8
        def readid(p):
            if p+k>len(z):raise ValueError('reference extent')
            return int.from_bytes(z[p:p+k],'little'),p+k
        if mode==0:I,p=unpack(z,p,R,w)
        elif mode==1:
            x,p=readid(p);n,p=get(z,p);I=[x]*R;last=-1
            for _ in range(n):
                j,p=get(z,p);x,p=readid(p)
                if not last<j<R:raise ValueError('context index')
                I[j]=x;last=j
        else:raise ValueError('ref mode')
        if any(not 0<=j<len(V)for j in I):raise ValueError('row reference')
        X=cls.make(base,O,[V[j]for j in I],(a,b))
        if p!=len(z)or X.wire()!=z:raise ValueError('noncanonical route model')
        return X
    @property
    def g(self):return F(self.gate[1],sum(self.gate))

def inverse_tickets(K,profiles):
    """For ALL given availability laws (not merely observed labels),
    coordinatewise minimal integer ticket vector or None if impossible.
    Uniform includes all-zero fallback. Free components choose zero.
    """
    E=[[]for _ in range(K)];pos=set();zero=set();P=[]
    for A,q in profiles:
        A=tuple(A);q=tuple(map(F,q))
        if not A or len(A)!=len(q)or len(set(A))!=len(A)or any(not 0<=j<K for j in A)or any(x<0 for x in q)or sum(q)!=1:raise ValueError('proper availability profile')
        P.append((A,q));J=tuple(j for j,v in zip(A,q)if v>0)
        if len(set(q))>1:pos.update(J);zero.update(set(A)-set(J))
        v=dict(zip(A,q));j=J[0]
        for k in J[1:]:
            E[j].append((k,v[k]/v[j]));E[k].append((j,v[j]/v[k]))
    x=[None]*K;t=[0]*K
    for j in range(K):
        if x[j]is not None:continue
        x[j]=F(1);Q=[j];C=[];ok=True
        while Q:
            u=Q.pop();C.append(u)
            for v,r in E[u]:
                y=x[u]*r
                if x[v]is None:x[v]=y;Q.append(v)
                elif x[v]!=y:ok=False
        if not pos.intersection(C):continue
        if not ok or zero.intersection(C):return None
        d=lcm(*(x[u].denominator for u in C));V=[int(d*x[u])for u in C];g=gcd(*V)
        for u,v in zip(C,V):t[u]=v//g
    t=tuple(t)
    if any(law(t,A)!=q for A,q in P):raise AssertionError('inverse ticket law')
    return t

@dataclass(frozen=True)
class Node:
    context:int
    old:tuple # ((later-node or -1 terminal, relative mass),...)
    offers:tuple # one dict {variant bytes: arcs tuple or None} per operator

def payoff(A,V):
    return sum((p*(1 if j==-1 else V[j])for j,p in A),F(0))

def extremum(old,offers,B):
    """Exact local maximum weighted mean over independently offered arm
    variants and integer ticket rectangles, incl zero denominator uniform.
    Returns maximizing ticket vector and actual operator variant witnesses.
    """
    K=len(B);avail=[];absent=[];vals=[];L=[];H=[]
    for O,(l,h)in zip(offers,B):
        A=[(v,z)for v,z in O.items()if z is not None];N=[v for v,z in O.items()if z is None]
        p,a=max(((z,v)for v,z in A),default=(F(0),None))
        avail.append(a);absent.append(N[0]if N else None);vals.append(p);L.append(l if not N else 0);H.append(h if A else 0)
    # positive denominator: one pivot in sorted value order; at all other
    # coordinates high/low endpoints maximize the fractional objective.
    W=L.copy();num=sum(v*w for v,w in zip(vals,W));den=sum(W);best=None
    def positive():
        nonlocal best
        if not den:return
        z=num/den
        if best is not None and z<=best[0]:return
        t=[];A=[]
        for j,w in enumerate(W):
            l,h=B[j]
            if w or l==0 and avail[j]is not None:t.append(w);A.append(avail[j])
            else:t.append(l);A.append(absent[j])
        best=(z,tuple(t),tuple(A))
    positive()
    for j in sorted(range(K),key=lambda j:vals[j],reverse=True):
        d=H[j]-W[j];W[j]=H[j];den+=d;num+=d*vals[j];positive()
    # zero denominator: all mandatory available rows require zero lower
    # tickets. Optional available rows can participate iff zero is admitted.
    mandatory=[j for j in range(K)if absent[j]is None]
    if all(B[j][0]==0 for j in mandatory):
        A=mandatory.copy();num=sum((vals[j]for j in A),F(0));den=len(A)
        def zero():
            nonlocal best
            z=num/den if den else old
            if best is not None and z<=best[0]:return
            S=set(A);best=(z,tuple(0 if j in S else B[j][0]for j in range(K)),tuple(avail[j]if j in S else absent[j]for j in range(K)))
        zero()
        for j in sorted((j for j in range(K)if j not in mandatory and avail[j]is not None and B[j][0]==0),key=lambda j:vals[j],reverse=True):
            A.append(j);num+=vals[j];den+=1;zero()
    if best is None or any(v is None for v in best[2]):raise AssertionError('empty route rectangle')
    return best

class Chart:
    def __init__(self,nodes,root,op_domains,R,base_mass):
        self.nodes=tuple(nodes);self.root=root;self.O=tuple(tuple(sorted(set(D)))for D in op_domains);self.K=len(self.O);self.R=R;self.base_mass=F(base_mass)
        if not 0<self.base_mass<=1 or not 0<=root<len(self.nodes):raise ValueError('observed prefix reference')
        for i,X in enumerate(self.nodes):
            if not 0<=X.context<R or len(X.offers)!=self.K:raise ValueError('chart node ABI')
            for j,O in enumerate(X.offers):
                if set(O)!=set(self.O[j])or (b'' in O and O[b'']is not None):raise ValueError('complete union operator offers')
            for A in (X.old,)+tuple(A for O in X.offers for A in O.values()if A is not None):
                if any(not (j==-1 or i<j<len(self.nodes))or not isinstance(z,(int,F))or z<0 for j,z in A):raise ValueError('positive forward chart')
        V=[F(0)]*len(self.nodes)
        for i in reversed(range(len(V))):V[i]=payoff(self.nodes[i].old,V)
        if V[root]!=1:raise ValueError('old law must equal declared common reference')
    def value(self,M,posterior=False):
        V=[F(0)]*len(self.nodes);Q=[None]*len(V);g=M.g
        for i in reversed(range(len(V))):
            X=self.nodes[i];s=payoff(X.old,V);A=[j for j,o in enumerate(M.ops)if o and X.offers[j][o]is not None];w=law(M.rows[X.context],A)
            Q[i]=A,w,s,tuple(payoff(X.offers[j][M.ops[j]],V)for j in A)
            V[i]=(1-g)*s+g*sum((p*z for p,z in zip(w,Q[i][3])),F(0))if A else s
        if not posterior:return V[self.root]
        z=V[self.root]
        if z<=0:raise ValueError('zero observed evidence')
        alpha=[F(0)]*len(V);alpha[self.root]=F(1);counts=defaultdict(Counter);credits=defaultdict(F);oldcounts=F(0);zero_rows=0
        for i,X in enumerate(self.nodes):
            A,w,s,v=Q[i];h=alpha[i];t=M.rows[X.context];d=sum(t[j]for j in A);q=sum((p*u for p,u in zip(w,v)),F(0))
            if A:
                key=(X.context,tuple(A));oldcounts+=h*(1-g)*s/z
                for j,p,u in zip(A,w,v):
                    counts[key][j]+=h*g*p*u/z
                    # Birth-safe unweighted derivative even for t_j=0,
                    # provided current denominator is positive.
                    if d:credits[X.context,j]+=h*g*(u-q)/(z*d)
                    for y,r in X.offers[j][M.ops[j]]:
                        if y>=0:alpha[y]+=h*g*p*r
                if d==0:zero_rows+=1
            for y,r in X.old:
                if y>=0:alpha[y]+=h*(1-g if A else 1)*r
        return z,counts,credits,dict(zero_denominator_nodes=zero_rows,old_posterior=oldcounts)
    def upper(self,O,G,R,B,trace=False):
        V=[F(0)]*len(self.nodes);T=defaultdict(Counter)
        for i in reversed(range(len(V))):
            X=self.nodes[i];s=payoff(X.old,V);P=tuple({v:None if Q[v]is None else payoff(Q[v],V)for v in D}for Q,D in zip(X.offers,O))
            z=None
            for h in R[X.context]:
                q,t,A=extremum(s,P,B[h]);gate=max(G,key=gateprob)if q>=s else min(G,key=gateprob);g=gateprob(gate);u=s+g*(q-s)
                if z is None or u>z[0]:z=u,h,t,A,gate
            u,h,t,A,gate=z;V[i]=u
            if trace:
                T['r',X.context][h]+=1;T['g',0][gate]+=1
                for j,v in enumerate(A):T['o',j][v]+=1
                for j,v in enumerate(t):T['t',h,j][v]+=1
        return V[self.root],T

def gateprob(g):return F(g[1],sum(g))

def corpus_value(charts,M):
    z=F(1)
    for C,n in charts:z*=C.value(M)**n
    return z

def posterior(charts,M,bank_ids=None):
    """Exact route responsibilities and unweighted raw birth gradients,
    aggregated across every tied context and choice set.
    Uniform-zero case is explicitly NOT smooth in raw ticket coordinates.
    """
    R=len(M.rows);B=tuple(range(R))if bank_ids is None else tuple(bank_ids)
    if len(B)!=R or any(B[i]==B[j]and M.rows[i]!=M.rows[j]for i in range(R)for j in range(i)):raise ValueError('shared ticket bank')
    C=defaultdict(Counter);D=defaultdict(F);stats=Counter()
    for A,n in charts:
        _,c,d,s=A.value(M,True)
        for (i,S),V in c.items():C[B[i],S].update({j:v*n for j,v in V.items()})
        for (i,j),v in d.items():D[B[i],j]+=v*n
        stats['zero_denominator_nodes']+=s['zero_denominator_nodes']
    return C,D,dict(stats)

def aux_derivative(C,t,j,x):
    """Derivative dQ/dlog(t_j), exact rational, nonincreasing in x>0.
    C maps availability tuples -> exact nonnegative expected selected counts.
    Fixed other tickets; support preservation required for selected counts.
    """
    if x<=0:raise ValueError('positive coordinate')
    d=F(0)
    for S,V in C.items():
        if j not in S:continue
        if not any(t[k]for k in S):continue # fixed zero-support fallback, constant
        if any(V[k]>0 and t[k]==0 for k in S):raise ValueError('old support removed')
        d+=V[j]-sum(V.values())*F(x,x+sum(t[k]for k in S if k!=j))
    return d

def coordinate_bracket(C,t,j,l,h):
    """Exact adjacent integer bracket of continuous auxiliary maximum on
    positive raw ticket interval. Both neighbors suffice in a constant
    physical-fee tier; use same law exact whole-chart replay for acceptance.
    NOT a canonical gcd/width plateau claim.
    """
    if not 1<=l<=h:raise ValueError('positive interval')
    a,b=l,h
    while a<b:
        m=(a+b)//2
        if aux_derivative(C,t,j,m)>0:a=m+1
        else:b=m
    return tuple(sorted({l,h,a,max(l,a-1)}))

def row_lower(B,mandatory):
    """Lower row bytes for canonical leaf boxes. Noncanonical leaf
    representatives are excluded; all primitive vectors covered globally.
    """
    L=[l if j in mandatory else 0 for j,(l,h)in enumerate(B)];I=[(j,x)for j,x in enumerate(L)if x];w=max(L,default=0).bit_length()
    k=min(1+sum(map(ul,L)),1+ul(len(I))+sum(ul(j)+ul(x)for j,x in I),1+ul(w)+(len(L)*w+7)//8)
    return k+ul(k)

def fee_lower(base,O,G,R,B):
    mandatory={j for j,A in enumerate(O)if b'' not in A};possible=[(j,min(ul(j)+len(field(x))for x in A if x))for j,A in enumerate(O)if any(A)]
    if not possible or not any(g[1]for g in G):return None
    k_ops=max(1,len(mandatory));ops=sum(n for j,n in possible if j in mandatory)if mandatory else min(n for j,n in possible)
    # Distinct mandatory row handles with disjoint canonical-coordinate
    # intervals must have distinct dictionary entries. Any clique is safe.
    H=sorted({D[0]for D in R if len(D)==1});clique=[]
    for h in sorted(H,key=lambda h:row_lower(B[h],mandatory),reverse=True):
        if all(any(j in mandatory and (B[h][j][1]<B[g][j][0]or B[g][j][1]<B[h][j][0])for j in range(len(O)))for g in clique):clique.append(h)
    if not clique:rows=min(row_lower(B[h],mandatory)for D in R for h in D);m=1
    else:rows=sum(row_lower(B[h],mandatory)for h in clique);m=len(clique)
    gate=min(sum(map(ul,g))for g in G if g[1])
    w=(m-1).bit_length();k=(w+7)//8;ref=min(1+(len(R)*w+7)//8,2+k+(1+k)*(m-1))
    return 4+len(field(base))-len(base)+ul(len(O))+ul(len(R))+ul(k_ops)+ops+gate+ul(m)+rows+ref

def exact_product(V,cap):
    z=F(1)
    for v,n in V:
        if cap is not None and z.numerator.bit_length()+z.denominator.bit_length()+n*(v.numerator.bit_length()+v.denominator.bit_length())>cap:raise Refuse('rational product operands')
        z*=v**n
    return z

def search(base,charts,op_domains,gate_menu,H,T,*,context_domains=None,incumbent=None,replay=None,node_cap=None,frontier_cap=None,deadline=float('inf'),bit_cap=None):
    """Exact finite joint operator/ticket-bank/context-assignment/gate search.
    Global offered integer cube 0..T, primitive canonical leaves only.
    Cross-state ties relaxed by exact local fraction extrema; all-use strict
    CP replay at accepted candidates. Named caps, not hard RAM/wall bounds.
    """
    t0=perf_counter();O=tuple(tuple(sorted(set(D)))for D in op_domains);K=len(O);G=tuple(sorted(set(gate_menu)));R0=charts[0][0].R
    R=tuple(tuple(range(H))for _ in range(R0))if context_domains is None else tuple(tuple(sorted(set(x)))for x in context_domains)
    if any(not D or any(not isinstance(x,bytes)for x in D)for D in O)or not G or any(type(a)is not int or type(b)is not int or a<1 or b<0 or gcd(a,b)!=1 for a,b in G)or H<1 or T<0 or len(R)!=R0 or any(not D or any(not 0<=h<H for h in D)for D in R):raise ValueError('finite route menu')
    if any(C.O!=O or C.R!=R0 or type(n)is not int or n<=0 for C,n in charts):raise ValueError('chart corpus ABI')
    B=tuple(tuple((0,T)for _ in range(K))for h in range(H));BM=Model.make(base,(b'',)*K,((0,)*K,)*R0,(1,0));best=F(1);S=Counter();reason=None;pending=[((O,G,R,B),None)]
    def valid(M):return all(x in D for x,D in zip(M.ops,O))and M.gate in G and all(max(t)<=T for t in M.rows)and len(set(M.rows))<=H
    def accept(M):
        nonlocal BM,best
        z=M.wire();q=exact_product(((C.value(M),n)for C,n in charts),bit_cap)/F(1<<(8*(len(z)-len(base))))
        S['candidate_scores']+=1
        if q<=best:return
        U=Model.read(z,base,K,R0);v=exact_product(((C.value(U),n)for C,n in charts),bit_cap)/F(1<<(8*(len(z)-len(base))))
        if q!=v:raise AssertionError('decoded route chart mismatch')
        if replay is not None and replay(U)!=v:raise AssertionError('independent causal raw replay mismatch')
        BM=U;best=q;S['accepted']+=1
    def bound(P):
        O,G,R,B=P;fee=fee_lower(base,O,G,R,B)
        if fee is None:return F(1),{}
        D=defaultdict(Counter);Q=[]
        for C,n in charts:
            u,V=C.upper(O,G,R,B,True);Q.append((u,n))
            for k,v in V.items():D[k].update({a:n*w for a,w in v.items()})
        return max(F(1),exact_product(Q,bit_cap)/F(1<<(8*fee))),D
    def propose(P,D):
        O,G,R,B=P
        def pick(k,V):return max(V,key=lambda a:D.get(k,{}).get(a,0))
        A=tuple(pick(('o',j),V)for j,V in enumerate(O));g=pick(('g',0),G);I=tuple(pick(('r',i),V)for i,V in enumerate(R));W=tuple(tuple(pick(('t',h,j),V) if V[0]==V[1]else max((v for v in D.get(('t',h,j),{})if V[0]<=v<=V[1]),key=lambda v:D['t',h,j][v],default=V[0])for j,V in enumerate(X))for h,X in enumerate(B))
        return Model.make(base,A,[W[h]for h in I],g),I,W
    def split(P,D):
        O,G,R,B=P;L=[]
        for j,V in enumerate(O):
            if len(V)>1:L.append((('o',j),V,len(V)))
        if len(G)>1:L.append((('g',0),G,len(G)))
        for i,V in enumerate(R):
            if len(V)>1:L.append((('r',i),V,len(V)))
        for h,W in enumerate(B):
            for j,(l,u)in enumerate(W):
                if l<u:L.append((('t',h,j),(l,u),u-l+1))
        if not L:return ()
        k,V,m=max(L,key=lambda x:(len(D.get(x[0],{})),sum(D.get(x[0],{}).values())-max(D.get(x[0],{}).values(),default=0),x[2]))
        if k[0]=='t':a,b=V;c=(a+b)//2;parts=((a,c),(c+1,b))
        else:c=len(V)//2;parts=(V[:c],V[c:])
        out=[]
        for v in parts:
            U=list(O);W=list(R);A=[list(x)for x in B];g=G
            if k[0]=='o':U[k[1]]=v
            elif k[0]=='g':g=v
            elif k[0]=='r':W[k[1]]=v
            else:A[k[1]][k[2]]=v
            out.append((tuple(U),g,tuple(W),tuple(map(tuple,A))))
        return tuple(out)
    if incumbent is not None:
        # Only caller-supplied feasible full context assignment can seed;
        # check bank-domain witness by exact finite assignment, no guess.
        M=incumbent
        if M.base!=base or not valid(M)or len(M.rows)!=R0:raise ValueError('incumbent outside ticket cube')
        V=sorted(set(M.rows))
        def fits(I):return all(any(I[h]==V.index(M.rows[i])for h in A)for i,A in enumerate(R))
        if not any(fits(I)for I in product(range(len(V)),repeat=H)):raise ValueError('incumbent context tying')
        accept(M)
    while pending:
        if perf_counter()>=deadline or node_cap is not None and S['nodes']>=node_cap:reason='deadline/node cap';break
        P,U0=pending.pop()
        try:
            U,D=bound(P);S['nodes']+=1
            if U<=best:S['pruned']+=1;continue
            X,I,W=propose(P,D)
            if any(X.ops):accept(X)
            if U<=best:S['consensus']+=1;continue
            A=split(P,D)
            if not A:
                # Noncanonical leaf represented by its canonical ticket
                # vector elsewhere in full cube; proposal evaluated exact.
                S['leaves']+=1;continue
            if frontier_cap is not None and len(pending)+len(A)>frontier_cap:pending.append((P,U));reason='frontier cap';break
            pending.extend((a,U)for a in A)
        except Refuse:
            pending.append((P,U0));reason='rational product cap';break
    # Pending branch may have no computed bound. Since each proper raw prefix
    # mass≤1, use its exact raw reference ceiling if operands affordable.
    upper=best
    if pending:
        if any(U is None for _,U in pending):
            try:upper=max(upper,exact_product(((1/C.base_mass,n)for C,n in charts),bit_cap))
            except Refuse:upper=None
        if upper is not None:upper=max([upper]+[U for _,U in pending if U is not None])
    return BM,best,dict(S,complete=not pending,reason=reason,upper=upper,pending=len(pending),seconds=perf_counter()-t0,independent_replay=replay is not None)
