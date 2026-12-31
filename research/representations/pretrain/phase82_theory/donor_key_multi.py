"""Joint unknown-number donor-key bank acquisition.
Positive row-local fractional upper: Minkowski sum of independent upper
convex hulls of feasible (denominator,numerator) contributions. No
Cartesian product of local head options. Optional actual ticket-byte
budget exact hull DP, invoked only if an unconstrained maximizing witness
does not fit. Actual complete decoded raw law and wire acceptance."""
from donor_key_learning import *

def hull(P,B=None):
    # Each retained point is an actual relaxed option, with ticket bytes
    # attached as a witness (not a third geometric axis).
    if B:B.charge('hull inputs',len(P))
    C={}
    for d,n,c in P:
        if d<0 or n<0 or c<0:raise ValueError('positive local points')
        q=C.get(d)
        if q is None or (n,-c)>(q[0],-q[1]):C[d]=n,c
    H=[]
    for d,(n,c) in sorted(C.items()):
        while len(H)>=2:
            a,x,_=H[-2];b,y,_=H[-1]
            if (y-x)*(d-b)>(n-y)*(b-a):break
            H.pop()
        H.append((d,n,c))
    return tuple(H)

def minkowski(H,B=None):
    if not H:return ((0,F(0),0),)
    d=sum(h[0][0]for h in H);n=sum(h[0][1]for h in H);c=sum(h[0][2]for h in H);E=[]
    for h in H:
        for (a,x,k),(b,y,l) in zip(h,h[1:]):
            E.append((F(y-x,b-a) if type(y-x)is int else (y-x)/(b-a),b-a,y-x,l-k))
    if B:B.charge('Minkowski edges',len(E)*(1+len(E).bit_length())+len(H))
    # Stable order preserves same-head consecutive equal-slope edges, even
    # if a caller supplies an uncompressed but concave hull.
    E.sort(key=lambda x:x[0],reverse=True);R=[(d,n,c)]
    for s,dd,dn,dc in E:
        d+=dd;n+=dn;c+=dc;R.append((d,n,c))
    return tuple(R)

def ratio_best(x,d,H):
    return max((F(x+n)/F(d+z),-c)for z,n,c in H)

def scenarios(P,q):
    C={};W=0
    for p,c in enumerate(P.labels):
        if c==-2:W|=1<<p
        elif c>=0:C[c]=C.get(c,0)|(1<<p)
    c=P.labels[q]
    if c==-1:return (0,),0,True
    if c>=0:return (C[c],),W,False
    return (1<<q,)+tuple(m|(1<<q)for m in C.values()),W,True

def shape_points(P,q,N,den,B,scenario=scenarios):
    """Ticket-independent relaxed (D,N) option points for one head.
    Includes a maximizer for N-lambda*D at every lambda>=0, hence
    maximizer of the final joint positive fractional ratio.
    """
    R,W,inactive=scenario(P,q)
    if not W and inactive and R==(0,):return ((0,F(0)),)
    O=[]
    for p,n in N.items():
        if (W>>p)&1:
            d=den(1<<p)
            if d:O.append((n/d,p,d,n))
    O.sort(reverse=True);B.charge('head optional sort',len(O)*(1+len(O).bit_length()))
    V={(0,F(0))}if inactive else set()
    for m in R:
        d=den(m);n=sum(v for p,v in N.items()if m>>p&1)
        V.add((d,n))
        for s,p,z,v in O:
            if m>>p&1:continue
            d+=z;n+=v;V.add((d,n))
        B.charge('head local profiles',len(O)+1)
    return tuple(V)

def scale_points(S,l,h,B):
    V=[(u*d,u*n,ul(u))for d,n in S for u in {l,h}]
    return hull(V,B)

def local_joint(x,d,heads,q,N,den,available,B,charged=True,stats=None,scenario=scenarios):
    S=[shape_points(p,q,N,den,B,scenario)for p in heads]
    H=[scale_points(s,p.lo,p.hi,B)for s,p in zip(S,heads)]
    R=minkowski(H,B);v,c=ratio_best(x,d,R)
    if stats is not None:stats['unpriced_rows']+=1
    if -c<=available or not charged:
        # Actual winning witness ticket widths fit -> this is also the
        # exact code-width-constrained local relaxed optimum.
        if stats is not None:stats['unpriced_feasible']+=int(-c<=available)
        return v
    # Only when the exact unpriced winner violates total ticket bytes do
    # we pay for a stronger coupled-width hull DP.
    M=sum(ul(p.lo)for p in heads)
    if M>available:raise ValueError('infeasible box')
    T={0:((0,F(0),0),)}
    for s,p in zip(S,heads):
        A={};mn=ul(p.lo);mx=min(ul(p.hi),available-M+mn)
        for b in range(mn,mx+1):
            B.charge('ticket width offers')
            l=max(p.lo,1<<(7*(b-1)) if b>1 else 1);h=min(p.hi,(1<<(7*b))-1)
            if l<=h:A[b]=scale_points(s,l,h,B)
        U=defaultdict(list)
        for i,V in T.items():
            for j,W in A.items():
                if i+j>available:continue
                U[i+j].extend(minkowski((V,W),B))
        T={k:hull(V,B)for k,V in U.items()};B.retain(sum(map(len,T.values())))
    if not T:raise ArithmeticError('missing feasible ticket tuple')
    if stats is not None:stats['charged_rows']+=1
    return max(ratio_best(x,d,V)[0]for V in T.values())

def multi_header_fee(L,n):
    return len(L.old.wire())+ul(len(L.old.heads)+n)-ul(len(L.old.heads))
def multi_fee(L,P):
    return multi_header_fee(L,len(P))+sum(ul(p.lo)+len(p.prefix)+len(p.pending)for p in P)
def multi_bound(L,P,cap,charged=True,stats=None,header=None,scenario=scenarios):
    header=multi_header_fee(L,len(P))if header is None else header
    fixed=header+sum(len(p.prefix)+len(p.pending)for p in P)
    R=Counter();available=cap-fixed
    for D in L.D:
        V=[F(0)]*(D.n+1);V[-1]=F(1);g=D.old.g
        for i in reversed(range(D.n)):
            L.B.charge('multi Bellman rows',len(D.rows[i])+1)
            if not i:V[i]=V[i+1];continue
            x=sum((v*V[j]for j,v in D.oldrows[i]),F(0));d=D.den[i];N=Counter()
            for a,p,w,j,v in D.rows[i]:N[p]+=v*V[j]
            C={}
            def den(m):
                if m not in C:
                    L.B.charge('multi denominator queries',m.bit_count())
                    C[m]=D.moments(i,m)
                return C[m]
            y=local_joint(x,d,P,D.pr[i],N,den,available,L.B,charged,stats,scenario)
            V[i]=(1-g)*V[i+1]+g*y
        atom(R,V[0],D.weight)
    return fee(R,fixed+sum(ul(p.lo)for p in P))

def multi_raw(L,Q,role=False):
    R=Counter()
    for D in L.D:
        V=[F(0)]*(D.n+1);V[-1]=F(1);g=D.old.g
        M=[]
        for u,Y in Q:
            if role:
                m=len(L.profiles);Y,Z=Y[:m],Y[m:]
            else:Z=Y
            M.append((u,Y,{c:D.label_mask(Z,c)for c in set(Z)if c>=0}))
        for i in reversed(range(D.n)):
            L.B.charge('multi exact replay',1+len(D.rows[i])*len(Q))
            if not i:V[i]=V[i+1];continue
            x=sum((v*V[j]for j,v in D.oldrows[i]),F(0));d=D.den[i]
            for u,Y,G in M:
                c=Y[D.pr[i]]
                if c<0:continue
                m=G.get(c,0);d+=u*D.moments(i,m)
                x+=u*sum(v*V[j]for a,p,w,j,v in D.rows[i]if m>>p&1)
            V[i]=(1-g)*V[i+1]+g*x/d
        atom(R,V[0],D.weight)
    return R

def sorted_heads(P):
    return tuple(sorted(P,key=lambda p:(p.state(),p.prefix)))

class EqualRep:
    def __init__(self,L):self.L=L;self.count=len(L.profiles);self.full=L.full;self.splitter=L
    def header(self,n):return multi_header_fee(self.L,n)
    def raw(self,Q):return multi_raw(self.L,Q)
    def bound(self,P,cap,charged,stats):return multi_bound(self.L,P,cap,charged,stats)
    def make(self,P):
        L=self.L;X=L.old
        for p in P:
            t,k=read_tree(p.prefix)
            assert k==len(p.prefix)and L.labels(t)==p.labels
            X=X.add(p.lo,t)
        return Model.read(X.wire(),L.old.base)
    def admitted(self,M):
        L=self.L;old=L.old
        if M.base!=old.base or M.K!=old.K or M.gate!=old.gate or M.heads[:len(old.heads)]!=old.heads:raise ValueError('incumbent ABI')
        def check(t):
            if type(t)is not int:
                if t[0]not in L.menu:raise ValueError('incumbent menu')
                check(t[1]);check(t[2])
        R=[]
        for u,t in M.heads[len(old.heads):]:
            check(t);R.append((u,L.labels(t)))
        return tuple(R)

def fit_multi(L,byte_cap=None,head_cap=None,ticket_max=None,boxes=None,incumbent=None,charged=True,representation=None):
    """Unknown n up to actual physical budget (or explicit admitted head
    cap), joint arbitrary aliased trees and integer tickets. A representation
    adapter defines the causal role/key semantics and exact physical price.
    Global bound covers unstarted counts, queued partial structures, all
    incomplete ticket intervals. No polynomial full search claim.
    """
    B=L.B;cap=L.cap(byte_cap);old=L.old;best=old;bestpaid=L.oldpaid
    R=representation or EqualRep(L)
    def lower(P):return R.header(len(P))+sum(ul(p.lo)+len(p.prefix)+len(p.pending)for p in P)
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    nmax=(cap-len(old.wire()))//2
    if head_cap is not None:nmax=min(nmax,head_cap)
    nmax=max(0,nmax)
    if ticket_max is not None and ticket_max<1:nmax=0
    if incumbent is not None and incumbent!=old:
        J=R.admitted(incumbent)
        if not 1<=len(J)<=nmax or len(incumbent.wire())>cap:raise ValueError('incumbent ABI')
        if ticket_max is not None and any(u>ticket_max for u,t in J):raise ValueError('incumbent ticket')
        z=fee(R.raw(J),len(incumbent.wire()))
        if cmp(z,bestpaid,B)>0:best,bestpaid=incumbent,z
    total=pop=pruned=boundn=reused=tested=0;pending=None;Q=[];seen={};stats=Counter();cache={};complete=True
    n=1;count_upper=None
    O=L.oracle()
    def push(P):
        nonlocal total,pruned,boundn,reused
        P=sorted_heads(P);f=lower(P)
        if f>cap:pruned+=1;return
        A=[]
        for p in P:
            w=cap-f+ul(p.lo)
            h=min(p.hi,(1<<(7*w))-1)
            if h<p.lo:pruned+=1;return
            A.append(Partial(p.labels,p.pending,p.prefix,p.next_label,p.lo,h))
        P=sorted_heads(A);q=tuple(p.state()for p in P);r=sum(len(p.prefix)for p in P)
        if q in seen and seen[q]<=r:reused+=1;return
        # Cheap all-class empirical fee upper before expensive native/local
        # normalized hull. Physical fee is monotone over every completion.
        U=fee(O,f)
        if cmp(U,bestpaid,B)<=0:seen[q]=r;pruned+=1;return
        V=R.bound(P,cap,charged,stats);boundn+=1
        Z=V if cmp(V,U,B)<0 else U
        seen[q]=r
        if cmp(Z,bestpaid,B)<=0:pruned+=1;return
        total+=1;heappush(Q,(-enclosure(Z)[1],total,P,Z));B.retain(len(Q)+len(seen)+len(cache))
    try:
        while n<=nmax:
            f=R.header(n)+2*n
            if f>cap:break
            count_upper=fee(O,f)
            # Future cardinalities have nondecreasing minimum physical fee.
            if cmp(count_upper,bestpaid,B)<=0:count_upper=None;break
            w=cap-f+1;h=(1<<(7*w))-1
            if ticket_max is not None:h=min(h,ticket_max)
            B.charge('head root admission',n)
            B.retain(n+R.count)
            p=Partial((-2,)*R.count,(R.full,),b'',0,1,h)
            push((p,)*n)
            while Q:
                if boxes is not None and pop>=boxes:raise Refuse('partition box cap')
                B.charge('multi boxes');_,_,P,Z=heappop(Q);pop+=1;pending=Z
                if cmp(Z,bestpaid,B)<=0:pending=None;pruned+=1;continue
                # First finish executable topology; then branch any unresolved
                # ticket coordinate. Permutation quotient is exact at every
                # partial state, not merely a final symmetry filter.
                j=next((i for i,p in enumerate(P)if p.pending),None)
                if j is None:j=next((i for i,p in enumerate(P)if p.lo<p.hi),None)
                if j is None:
                    X=R.make(P)
                    q=tuple(sorted((p.lo,p.labels)for p in P))
                    if q not in cache:cache[q]=R.raw(q);tested+=1
                    else:reused+=1
                    z=fee(cache[q],len(X.wire()))
                    assert len(X.wire())==lower(P)and cmp(z,Z,B)==0
                    if cmp(z,bestpaid,B)>0:best,bestpaid=X,z
                else:
                    for p in children(R.splitter,P[j]):push(P[:j]+(p,)+P[j+1:])
                pending=None
            n+=1;count_upper=None
    except (Refuse,RecursionError,MemoryError):complete=False
    upper=enclosure(bestpaid)[1]
    for _,_,P,Z in Q:upper=max(upper,enclosure(Z)[1])
    if pending is not None:upper=max(upper,enclosure(pending)[1])
    if not complete and n<=nmax:
        # May overcount exhausted current count, but safe for all untouched.
        U=fee(O,R.header(n)+2*n)
        upper=max(upper,enclosure(U)[1])
    return best,dict(complete=complete,heads_completed=(n-1),head_max=nmax,boxes=pop,bounds=boundn,pruned=pruned,reused=reused,raw_profiles=tested,paid_bits=tuple(map(str,enclosure(bestpaid))),upper_bits=str(upper),local=dict(stats),**B.report())
