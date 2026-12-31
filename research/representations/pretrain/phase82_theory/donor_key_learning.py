"""Exact low-bit feature-tree acquisition under causal donor normalization.

Unique-leaf partition tree: exact all-use posterior auxiliary by leaf and
byte-aware DP (fixed positive ticket). General aliased output tree + integer
ticket: exact raw Bellman branch and bound. All finite improvements use full
decoded proper likelihood. Named work/record/deadline refusals leave bounds;
no physical runtime/RSS certificate.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from heapq import heappush,heappop
from donor_key_structure import *

def best_auxiliary(L,u,byte_cap=None):
    """For one positive integer ticket optimize every nonredundant unique-
    leaf active/inactive partition tree in the actual predicate menu.
    Auxiliary is exact at the old complete-data posterior and all code
    bytes; true chart score always decides. No alias/global raw claim."""
    B=L.B;cap=L.cap(byte_cap);fee0=L.old.fixed_add_fee+ul(u)
    if cap<len(L.old.wire()):raise ValueError('cap excludes OFF')
    limit=cap-fee0
    if limit<1:return L.old,dict(complete=True,reason='fee')
    A={};memo={};root0=L.oldpaid
    def solve(m,h):
        k=(m,h)
        if k in memo:return memo[k]
        B.charge('auxiliary DP state')
        # Distinct active classes are implicit unique leaf labels; no aliases.
        if m not in A:A[m]=L.class_aux(m,u)
        z=fee(Counter(),1);v=fee(A[m],1);D={1:(v,0)if cmp(v,z,B)>0 else(z,-1)}
        for a,b,q in L.splits(m):
            c=1+len(q.wire())
            if h<c+2:continue
            X=solve(a,h-c-1);Y=solve(b,h-c-1)
            for i,(x,tx)in X.items():
                for j,(y,ty)in Y.items():
                    B.charge('auxiliary frontier join')
                    t=i+j+c
                    if t>h:continue
                    v=fee(bag_add(x,y),c)
                    if t not in D or cmp(v,D[t][0],B)>0:D[t]=v,(q,tx,ty)
        # Smaller or equal physical bytes and no smaller auxiliary dominates.
        E={};best=None
        for c,(v,t)in sorted(D.items()):
            if best is None or cmp(v,best,B)>0:E[c]=v,t;best=v
        memo[k]=E;B.retain(sum(len(x)for x in memo.values())+len(A))
        return E
    def name(t):
        n=0
        def walk(x):
            nonlocal n
            if type(x)is int:
                if x<0:return -1
                u=n;n+=1;return u
            return x[0],walk(x[1]),walk(x[2])
        return walk(t)
    try:
        Q=solve(L.full,limit);best=Counter();T=None;aux=None
        # Actual increase from old wire, including head-count/header and ticket.
        for c,(v,t)in Q.items():
            r=fee(v,fee0-len(L.old.wire()))
            if cmp(r,best,B)>0:best=r;T=t;aux=c
        if T is None:return L.old,dict(complete=True,states=len(memo),class_scores=len(A),accepted=False)
        M=Model.read(L.old.add(u,name(T)).wire(),L.old.base)
        assert len(M.wire())==fee0+aux<=cap
        p=fee(L.raw(L.labels(M.heads[-1][1]),u),len(M.wire()))
        # EM Jensen lower ensures any strict positive paid auxiliary improves
        # full raw score, but replay remains authority.
        if cmp(p,root0,B)<=0:raise ArithmeticError('auxiliary certificate/replay disagreement')
        return M,dict(complete=True,states=len(memo),class_scores=len(A),accepted=True,auxiliary_bits=tuple(map(str,enclosure(best))),whole_paid_gain_bits=tuple(map(str,enclosure(bag_add(p,minus(root0))))))
    except (Refuse,RecursionError,MemoryError):
        return L.old,dict(complete=False,states=len(memo),class_scores=len(A),reason='named cap or recursion')

@dataclass(frozen=True)
class Partial:
    # DFS ordered pending regions. labels -2 unresolved, -1 inactive, >=0
    # canonical first-appearance class. prefix = actual committed tree bytes.
    labels:tuple
    pending:tuple
    prefix:bytes
    next_label:int
    lo:int
    hi:int
    def fee_lower(self,L):return L.old.fixed_add_fee+ul(self.lo)+len(self.prefix)+len(self.pending)
    def state(self):return self.labels,self.pending,self.next_label,self.lo,self.hi

def upper_raw(L,P):
    """Exact local positive Bellman upper for partial tied feature map.
    Each launch may relax remaining shared labels independently, but one
    optional causal-profile atom is included/excluded as a whole across
    all its donor intervals. Fixed classes respected. Mean maximum over
    optional groups sorted once; ticket endpoints cover any interior u."""
    C={}
    W=0
    for p,c in enumerate(P.labels):
        if c==-2:W|=1<<p
        elif c>=0:C[c]=C.get(c,0)|(1<<p)
    R=Counter()
    for D in L.D:
        V=[F(0)]*(D.n+1);V[-1]=F(1);g=D.old.g
        for i in reversed(range(D.n)):
            L.B.charge('Bellman rows',1+len(D.rows[i]))
            if not i:V[i]=V[i+1];continue
            d=D.den[i];x=sum((v*V[j]for j,v in D.oldrows[i]),F(0));q=D.pr[i];c=P.labels[q]
            # No feature (unavailable) is always allowed only when unresolved.
            if c==-1:V[i]=(1-g)*V[i+1]+g*x/d;continue
            N=Counter()
            for a,p,w,j,v in D.rows[i]:N[p]+=v*V[j]
            Dcache={}
            def den(m):
                if m not in Dcache:
                    L.B.charge('denominator atom queries',m.bit_count())
                    Dcache[m]=D.moments(i,m)
                return Dcache[m]
            def num(m):return sum(v for p,v in N.items()if m>>p&1)
            # Optional zero-payoff groups cannot improve a ratio with
            # nonnegative numerator. Mandatory zero matches still charged.
            opts=[]
            for p,v in N.items():
                if W>>p&1:
                    z=den(1<<p)
                    if z:opts.append((v/z,p,z,v))
            opts.sort(reverse=True)
            L.B.charge('optional payoff ordering',len(opts)*(1+len(opts).bit_length()))
            def choice(required):
                a0=num(required);b0=den(required);best=F(0)
                for u in {P.lo,P.hi}:
                    a=x+u*a0;b=d+u*b0;y=a/b
                    for r,p,z,v in opts:
                        if required>>p&1:continue
                        if r<=y:break
                        a+=u*v;b+=u*z;y=a/b
                    best=max(best,y)
                return best
            if c>=0:y=choice(C[c])
            else:
                y=max(x/d,choice(1<<q)) # inactive or new unassigned class
                for m in C.values():
                    L.B.charge('existing label relaxation')
                    y=max(y,choice(m|(1<<q)))
            V[i]=(1-g)*V[i+1]+g*y
        atom(R,V[0],D.weight)
    return R

def raw_bound(L,P):return fee(upper_raw(L,P),P.fee_lower(L))

def _codec_header(L):
    M=L.old
    return b'DKT1'+field(M.base)+put(M.K)+b''.join(map(put,M.gate))+put(len(M.heads)+1)+b''.join(put(u)+tree_wire(t)for u,t in M.heads)

def _split_ticket(P):
    l,h=P.lo,P.hi
    if l==h:return ()
    a,b=ul(l),ul(h)
    if a<b:m=(1<<(7*((a+b)//2)))-1
    else:m=(l+h)//2
    assert l<=m<h
    return (Partial(P.labels,P.pending,P.prefix,P.next_label,l,m),Partial(P.labels,P.pending,P.prefix,P.next_label,m+1,h))

def children(L,P):
    if not P.pending:return _split_ticket(P)
    m,*other=P.pending;other=tuple(other);R=[]
    for c,q,n in [(-1,b'\0',P.next_label),(P.next_label,b'\1',P.next_label+1)]+[(j,b'\2'+put(j),P.next_label)for j in range(P.next_label)]:
        A=list(P.labels)
        for i in bits(m):A[i]=c
        R.append(Partial(tuple(A),other,P.prefix+q,n,P.lo,P.hi))
    for a,b,q in L.splits(m):
        R.append(Partial(P.labels,(a,b)+other,P.prefix+b'\3'+q.wire(),P.next_label,P.lo,P.hi))
    return R

def fit_joint(L,byte_cap=None,ticket_max=None,incumbent=None,boxes=None):
    """Complete if exhausted: all nonredundant split trees over declared
    observed causal primitive menu, arbitrary shared/inactive classes, all
    positive integer tickets fitting strict payable actual CP cap. Explicit
    ticket_max only narrows domain (caller can omit). Cap refusal keeps valid
    outer upper. Incumbent must belong to this family or old.
    """
    B=L.B;cap=L.cap(byte_cap);old=L.old;best=old;bestpaid=L.oldpaid
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    if incumbent is not None and incumbent!=old:
        if incumbent.base!=old.base or incumbent.K!=old.K or incumbent.gate!=old.gate or incumbent.heads[:-1]!=old.heads or len(incumbent.wire())>cap:raise ValueError('incumbent ABI')
        u,t=incumbent.heads[-1]
        def check(t):
            if type(t)is not int:
                if t[0] not in L.menu:raise ValueError('incumbent outside offered predicate quotient')
                check(t[1]);check(t[2])
        check(t)
        if ticket_max is not None and u>ticket_max:raise ValueError('incumbent ticket')
        z=fee(L.raw(L.labels(t),u),len(incumbent.wire()))
        if cmp(z,bestpaid,B)>0:best=incumbent;bestpaid=z
    # All possible physical widths under empirical strict payable cap.
    w=cap-old.fixed_add_fee-1
    fallback=fee(L.oracle(),len(old.wire()))
    if w<1:return best,dict(complete=True,boxes=0,upper_bits=tuple(map(str,enclosure(bestpaid))))
    hi=(1<<(7*w))-1
    if ticket_max is not None:hi=min(hi,ticket_max)
    if hi<1:return best,dict(complete=True,boxes=0,upper_bits=tuple(map(str,enclosure(bestpaid))))
    S=Partial((-2,)*len(L.profiles),(L.full,),b'',0,1,hi)
    Q=[];serial=0;seen={};rawcache={};pop=0;tested=0;bounds=0;pruned=0;reused=0
    unresolved=None;complete=True
    def push(P):
        nonlocal serial,bounds,pruned,reused
        # Physical lower fee also shrinks maximum possible ticket width.
        w=cap-old.fixed_add_fee-len(P.prefix)-len(P.pending)
        if w<1 or P.fee_lower(L)>cap:pruned+=1;return
        h=min(P.hi,(1<<(7*w))-1)
        if h<P.lo:pruned+=1;return
        if h!=P.hi:P=Partial(P.labels,P.pending,P.prefix,P.next_label,P.lo,h)
        k=P.state();v=seen.get(k)
        if v is not None and v<=len(P.prefix):reused+=1;return
        z=raw_bound(L,P);bounds+=1
        q=fee(L.oracle(),P.fee_lower(L))
        if cmp(q,z,B)<0:z=q
        if cmp(z,bestpaid,B)<=0:pruned+=1;seen[k]=len(P.prefix);return
        seen[k]=len(P.prefix)
        upper=enclosure(z)[1];serial+=1;heappush(Q,(-upper,serial,P,z));B.retain(len(Q)+len(seen)+len(rawcache))
    try:
        push(S)
        while Q:
            if boxes is not None and pop>=boxes:complete=False;break
            B.charge('partition boxes')
            _,_,P,z=heappop(Q);pop+=1;unresolved=z
            if cmp(z,bestpaid,B)<=0:pruned+=1;unresolved=None;continue
            if not P.pending and P.lo==P.hi:
                wire=_codec_header(L)+put(P.lo)+P.prefix
                X=Model.read(wire,old.base);u,t=X.heads[-1]
                Y=L.labels(t)
                assert Y==P.labels and len(wire)==P.fee_lower(L)<=cap
                k=Y,u
                if k not in rawcache:rawcache[k]=L.raw(Y,u);tested+=1
                else:reused+=1
                v=fee(rawcache[k],len(wire))
                assert cmp(v,z,B)==0
                if cmp(v,bestpaid,B)>0:best=X;bestpaid=v
            else:
                for child in children(L,P):push(child)
            unresolved=None
    except (Refuse,RecursionError,MemoryError):
        complete=False
        if unresolved is None and pop==0:unresolved=fallback
    # Pending parent is retained as a rigorous bound if a child expansion
    # refused. All still-queued boxes carry their own valid upper.
    upper=enclosure(bestpaid)[1]
    for _,_,P,z in Q:upper=max(upper,enclosure(z)[1])
    if unresolved is not None:upper=max(upper,enclosure(unresolved)[1])
    return best,dict(complete=complete and not Q and unresolved is None,boxes=pop,bounds=bounds,pruned=pruned,reused=reused,exact_raw_profiles=tested,paid_bits=tuple(map(str,enclosure(bestpaid))),upper_bits=str(upper),cap=cap,menu=len(L.menu),profiles=len(L.profiles),**B.report())
