"""Certified dyadic joint frontier of a sampled bound-handle DAG.
Correlations retained; actual positive integer accumulator; proper output and exact decision fallback.
"""
from fractions import Fraction as F
from itertools import product,combinations
from math import prod,lcm
from collections import defaultdict
import heapq,time
from bound_dag import DAG,BudgetExceeded
from semantic_algebra import Mixture,mode,uv,Reader

def TV(A,B):return sum((abs(A.get(k,F(0))-B.get(k,F(0)))for k in set(A)|set(B)),F(0))/2
def round_tickets(N,total,D):
    """Exact l1-optimal normalized integer tickets (largest remainders).
    Zero support never born; each nonzero ticket at least1 so |support|<=D."""
    assert total>0 and D>0 and all(isinstance(x,int)and x>=0 for x in N.values())and sum(N.values())==total
    A={};R=[]
    for k,n in N.items():
        if n:
            q,r=divmod(D*n,total);A[k]=q;R.append((r,k))
    m=D-sum(A.values());assert 0<=m<=len(R)
    for _,k in sorted(R,key=lambda x:(-x[0],x[1]))[:m]:A[k]+=1
    C={k:v for k,v in A.items()if v}
    err=F(sum(abs(total*A.get(k,0)-D*n)for k,n in N.items()),2*D*total)
    n=len(R);assert len(C)<=D and sum(C.values())==D
    assert err<=F(n*n//4,n*D)
    return C,err

def flat_index(key,dims):
    k=0
    for x,n in zip(key,dims):assert 0<=x<n;k=k*n+x
    return k
def unflat(k,dims):
    a=[]
    for n in reversed(dims):k,x=divmod(k,n);a.append(x)
    assert k==0;return tuple(reversed(a))
def pack_state(tickets,live,dims,bits):
    D=1<<bits;N=prod(dims);assert len(live)==len(dims)and sum(tickets.values())==D
    X=sorted((flat_index(k,dims),t)for k,t in tickets.items());assert all(t>0 for i,t in X)
    head=b'FR1'+uv(bits)+uv(len(live))+b''.join(uv(i)+uv(n)for i,n in zip(live,dims))
    if len(X)==1:return head+b'\0'+uv(X[0][0])
    sparse=head+b'\1'+uv(len(X));a=-1
    for i,t in X:sparse+=uv(i-a-1)+uv(t);a=i
    width=bits+1;nbytes=(width*(N-1)+7)//8
    if len(head)+1+nbytes>=len(sparse):return sparse
    z=sum(t<<(width*i)for i,t in X if i<N-1)
    return head+b'\2'+z.to_bytes(nbytes,'little')
def unpack_state(w):
    r=Reader(w);assert r.take(3)==b'FR1';b=r.u();L=[];D=[]
    for _ in range(r.u()):L.append(r.u());D.append(r.u())
    N=prod(D);den=1<<b;mode=r.take(1)[0];A={}
    if mode==0:A[unflat(r.u(),D)]=den
    elif mode==1:
        i=-1
        for _ in range(r.u()):
            i+=1+r.u();v=r.u();assert i<N and v>0;A[unflat(i,D)]=v
    else:
        assert mode==2;width=b+1;z=int.from_bytes(r.take((width*(N-1)+7)//8),'little')
        for i in range(N-1):
            k=z&((1<<width)-1);z>>=width
            if k:A[unflat(i,D)]=k
        assert z==0;k=den-sum(A.values());assert k>=0
        if k:A[unflat(N-1,D)]=k
    assert r.i==len(w)and sum(A.values())==den and pack_state(A,L,D,b)==w
    return A,tuple(L),tuple(D),b
def row(D,i,assign,t):
    n=D.N[i]
    if n.leaf:a=D.L0[n.sort,n.key];b=D.L1[n.sort,n.key]
    else:
        I=tuple(assign[p]for p in n.parents);a=D.T0[n.key,I];b=D.T1[n.key,I]
    return tuple((1-t)*x+t*y for x,y in zip(a,b))
def layout(D,outputs):
    U=D.ancestors(outputs);last={i:i for i in U}
    for i in U:
        for p in D.N[i].parents:last[p]=max(last[p],i)
    for i in outputs:last[i]=len(D.N)
    A=();R=[]
    for i in U:
        assert set(D.N[i].parents)<=set(A)
        B=tuple(j for j in (*A,i)if last[j]>i)
        R.append((i,A,B));A=B
    assert tuple(sorted(outputs))==A
    return R

def coefficient(D,i,A,B,t,pair_cap=None):
    """Exact Dobrushin max over full allowed frontier input tuples, if admitted.
    Retained variable with >=2 states makes worst-case1 without enumeration.
    Otherwise new state mixing coefficient from actual conditional rows.
    """
    old=set(A)&set(B)
    if any(D.dim[D.N[j].sort]>1 for j in old):return F(1),0,0
    if i not in B:return F(0),0,0 # retained old variables deterministic singleton
    P=tuple(sorted(set(D.N[i].parents)));N=prod(D.dim[D.N[j].sort]for j in P)
    if pair_cap is None or N*(N-1)//2>pair_cap:return F(1),0,0
    R=set(row(D,i,dict(zip(P,v)),t)for v in product(*(range(D.dim[D.N[j].sort])for j in P)))
    d=max((sum(abs(x-y)for x,y in zip(u,v))/2 for u,v in combinations(R,2)),default=F(0))
    return d,N,len(R)*(len(R)-1)//2

def frontier(D,outputs,t=F(0),bits=None,entry_cap=None,deadline=None,pair_cap=None):
    """Exact joint frontier or normalized ticket approximation of same bound semantics.
    Only output generation (no intermediate Bayes conditioning). Safe TV error.
    Entry cap is stored factor/frontier ledger, not process RSS."""
    t=F(t);assert 0<=t<=1 and outputs
    if bits is not None:assert isinstance(bits,int)and bits>=0
    den=None if bits is None else 1<<bits;P={():F(1)if den is None else den};err=F(0);stats=[]
    st=time.perf_counter()
    for i,A,B in layout(D,set(outputs)):
        if deadline is not None and time.perf_counter()>=deadline:raise BudgetExceeded('deadline')
        # Actual visited conditional rows and common denominator for integer update.
        R={};keys={};Q=1
        for u in P:
            a=dict(zip(A,u));n=D.N[i];k=tuple(a[p]for p in n.parents)
            if k not in R:
                z=row(D,i,a,t);R[k]=z
                if den is not None:Q=lcm(Q,*(v.denominator for v in z))
            keys[u]=k
        Z=defaultdict(int if den is not None else F);work=0
        for u,v in P.items():
            a=dict(zip(A,u));z=R[keys[u]]
            for j,p in enumerate(z):
                if p:
                    a[i]=j;w=tuple(a[k]for k in B);work+=1
                    if den is None:Z[w]+=v*p
                    else:Z[w]+=v*int(p*Q)
                    if entry_cap is not None and len(Z)>entry_cap:raise BudgetExceeded('frontier entries')
            if deadline is not None and time.perf_counter()>=deadline:raise BudgetExceeded('deadline')
        if den is None:
            assert sum(Z.values())==1;P=dict(Z);rec=dict(node=i,live=B,exact_support=len(P),transition_terms=work)
        else:
            assert sum(Z.values())==den*Q
            P,e=round_tickets(Z,den*Q,den)
            c,crows,cpairs=coefficient(D,i,A,B,t,pair_cap);err=min(F(1),c*err+e)
            dims=tuple(D.dim[D.N[k].sort]for k in B);wire=pack_state(P,B,dims,bits)
            rec=dict(node=i,live=B,pre_round_support=len(Z),ticket_support=len(P),physical_bytes=len(wire),
                     row_count=len(R),common_den_bits=Q.bit_length(),max_accum_bits=max(Z.values()).bit_length(),
                     transition_terms=work,round_tv=e,contraction=c,coefficient_row_work=crows,coefficient_pair_work=cpairs,error_bound=err)
        stats.append(rec)
    U=tuple(sorted(outputs));prob=P if den is None else{k:F(v,den)for k,v in P.items()}
    return prob,err,dict(nodes=len(stats),steps=stats,seconds=time.perf_counter()-st,
                         peak_support=max((max(x.get('ticket_support',0),x.get('pre_round_support',0),x.get('exact_support',0))for x in stats),default=1),
                         transition_terms=sum(x['transition_terms']for x in stats))
def source_from(P,emitters):
    return Mixture([(p,emitters[k[0]])for k,p in P.items()if p])
def top_competitors(S,q,cap=None,deadline=None,error=F(0)):
    """Approximate law is itself proper; exact positive top candidate and upper on all
    other complete strings, even if prefix traversal capped. Full raw byte alphabet."""
    H=[(-F(1),b'')];top=[];n=0
    while H:
        if top:
            u=max(-H[0][0],top[1][0]if len(top)>1 else F(0))
            if error and top[0][0]-u>2*error:break
            if not error and -H[0][0]<top[0][0]:break
            if len(top)>=2 and -H[0][0]<top[1][0]:break
        if cap is not None and n>=cap or deadline is not None and time.perf_counter()>=deadline:break
        a,h=heapq.heappop(H);n+=1;p=S.mass(q,h,True)
        if p:
            top.append((p,h));top=sorted(top,key=lambda z:(-z[0],z[1]))[:2]
        z=p
        for x in range(256):
            y=h+bytes([x]);v=S.mass(q,y,False);z+=v
            if v:heapq.heappush(H,(-v,y))
        assert z==-a
    if not top:return None,F(0),-H[0][0]if H else F(0),False,n
    p,w=top[0];u=max(top[1][0]if len(top)>1 else F(0),-H[0][0]if H else F(0))
    # Exact top tie certification: all unseen prefix bounds strictly below p,
    # or heap empty. Completed ties sorted lex.
    exact=not H or -H[0][0]<p
    return w,p,u,exact,n

def certified_map(D,output,emitters,q,bits_menu,t=F(0),entry_cap=None,exact_cap=None,deadline=None,prefix_cap=None,pair_cap=None):
    """Declared physical bitwidth options, prove actual exact MAP or fallback.
    No arbitrary confidence: strict observed competitor gap vs certified TV.
    All attempted passes and fallback work reported; no speed guarantee."""
    report=[]
    for b in sorted(set(bits_menu)):
        try:P,e,R=frontier(D,{output},t,b,entry_cap,deadline,pair_cap)
        except BudgetExceeded:report.append(dict(bits=b,status='resource cap'));continue
        S=source_from(P,emitters);w,p,u,ok,n=top_competitors(S,q,prefix_cap,deadline,e)
        R.update(bits=b,bound=e,observed_gap=p-u,prefix_nodes=n);report.append(R)
        if w is not None and ((e==0 and ok)or p-u>2*e):
            return dict(status='certified',answer=w,representation='tickets',bits=b,passes=report)
    try:P,e,R=frontier(D,{output},t,None,exact_cap,deadline)
    except BudgetExceeded:return dict(status='unresolved',passes=report)
    S=source_from(P,emitters);w,p,u,ok,n=top_competitors(S,q,prefix_cap,deadline,F(0))
    report.append(dict(exact=R,prefix_nodes=n))
    return dict(status='certified'if ok else'unresolved',answer=w if ok else None,representation='exact',passes=report)

def selftest():
    from semantic_algebra import Operator,Atom
    from bound_dag import Node
    import random
    rng=random.Random(591);O=(Operator(b'f',(0,0),0),Operator(b'g',(0,),0))
    L={(0,b'x'):(F(1,3),F(2,3))};T={}
    # Bound shared equality op and noisy unary. All arbitrary supplied fixture table.
    for a in product(range(2),repeat=2):T[0,a]=tuple(F(i==(a[0]==a[1]))for i in range(2))
    T[1,(0,)]=(F(3,5),F(2,5));T[1,(1,)]=(F(1,7),F(6,7))
    K=0
    for _ in range(40):
        N=[Node(0,(),b'x',True),Node(0,(),b'x',True)]
        for i in range(2,7):
            j=rng.randrange(2);N.append(Node(0,tuple(rng.randrange(i)for _ in O[j].args),j))
        D=DAG((2,),O,N,L,T)
        P,_,_=frontier(D,{6})
        for b in range(5):
            Q,e,Z=frontier(D,{6},bits=b,pair_cap=128);assert TV(P,Q)<=e;K+=1
    # Repeated shared node: final actual deterministic equality despite coarse leaf.
    N=(Node(0,(),b'x',True),Node(0,(0,0),0));D=DAG((2,),O,N,L,T)
    R=certified_map(D,1,(Atom(b'a'),Atom(b'b')),b'',(0,),pair_cap=4)
    assert R['status']=='certified'and R['answer']==b'b'and R['representation']=='tickets'
    # Exact physical packed state roundtrips; largest remainder optimal small rows.
    for _ in range(30):
        n=[rng.randrange(8)for i in range(3)]
        if not sum(n):continue
        U={(i,):x for i,x in enumerate(n)};D=4;Q,e=round_tickets(U,sum(n),D)
        ref=min(TV({(i,):F(a,sum(n))for i,a in enumerate(n)},{(0,):F(x,D),(1,):F(y,D),(2,):F(D-x-y,D)})
                for x in range(D+1)for y in range(D-x+1))
        assert ref==e
        W=pack_state(Q,(0,),(3,),2);assert unpack_state(W)[0]==Q;K+=1
    # Live support blowup versus ticket total: independent leaves retained to joint consumer.
    O=(Operator(b'opaque',(0,)*5,0),);L={(0,b'x'):(F(1,3),F(1,3),F(1,3))}
    T={(0,I):(F(1),F(0),F(0))for I in product(range(3),repeat=5)}
    N=tuple(Node(0,(),b'x',True)for _ in range(5))+(Node(0,(0,1,2,3,4),0),)
    D=DAG((3,),O,N,L,T);P,_,A=frontier(D,{5});Q,e,B=frontier(D,{5},bits=2,pair_cap=40000)
    assert P==Q and e==0 and all(x['ticket_support']<=4 for x in B['steps'])
    return dict(exact_tv_and_grid_checks=K,shared_handle_cert=True,exact_peak=A['peak_support'],
                lowbit_peak_pre_round=B['peak_support'],lowbit_max_ticket=max(x['ticket_support']for x in B['steps']),
                exact_transition_terms=A['transition_terms'],lowbit_transition_terms=B['transition_terms'],
                final_mixing_reset=True,exact_seconds=A['seconds'],lowbit_seconds=B['seconds'],
                coefficient_rows=sum(x['coefficient_row_work']for x in B['steps']),coefficient_pairs=sum(x['coefficient_pair_work']for x in B['steps']))
if __name__=='__main__':print(selftest())
