"""Old-law corrected source representation acquisition, without new queries.

Given a complete known partition of the alphabet and actual directed old
group masses, arbitrary unqueried binary cuts split some groups. For any
fixed causal predictor h in [-1,1], the detached proper law is
  Q(y)/B(y) = 1+theta*h*m_A(y), |theta|<1,
  m_A(y) = (1_A(y)-B(A))/max(B(A),1-B(A)).
Exact source interval boxes are computed WITHOUT assuming independence or
inventing unqueried masses. A finite ternary pattern (whole/out/split per
old group) yields membership-wise per-byte contrast bounds. Optimize
literal Channel.fair mask cost by dense/sparse/complement/fixed layout,
not enumeration of subsets. Upper applies ONLY fixed detached h (or
static h=1), not a new common recurrent channel or full latent posterior.
No old observation is opened here; caller supplies verified packets.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import inf
from causal_native_package import u
from predictive_state_operations import Work,Refused,ticks
FULL=(1<<256)-1

def floor(x):return x.numerator//x.denominator
def ceil(x):return -floor(-x)
def members(m):return tuple(i for i in range(256)if (m>>i)&1)
def check_partition(G):
    G=tuple(G)
    if not G or any(type(m)is not int or not 0<m<=FULL for m in G)or sum(G)!=FULL or sum(m.bit_count()for m in G)!=256:raise ValueError('actual disjoint complete alphabet partition')
    return G
def group_labels(G):
    L=[None]*256
    for j,m in enumerate(check_partition(G)):
        for i in members(m):L[i]=j
    return tuple(L)
def patterns(G):
    """All possible cut-induced whole/out/split patterns. Budget caps
    deferred patterns; never claim structural exhaustion on refusal."""
    G=check_partition(G)
    for P in product(*((-1,1) if g.bit_count()==1 else (-1,0,1)for g in G)):
        if P not in ((-1,)*len(G),(1,)*len(G)):yield P
def check_pattern(G,P):
    P=tuple(P)
    if len(P)!=len(G)or any(z not in(-1,0,1)or (z==0 and g.bit_count()<2)for z,g in zip(P,G))or all(z==-1 for z in P)or all(z==1 for z in P):raise ValueError('actual nontrivial cut pattern')
    return P

def exact_mass_box(G,P,Q,y,p_lo,inside):
    """Single event reference. Q directed old group boxes, true sum=1,
    actual target p>=p_lo. Arbitrary candidate cut realizing P, and
    actual membership of y. Mixed groups relax internal unknown mass."""
    a=b=c=d=F(0);j=group_labels(G)[y];p=F(p_lo)
    for i,(z,box)in enumerate(zip(P,Q)):
        l,h=map(F,box)
        if not 0<=l<=h<=1 or p<0:raise ValueError('actual directed group mass')
        if i==j:l=max(l,p)
        if z==1:a+=l;b+=h
        elif z==-1:c+=l;d+=h
        else:
            b+=h;d+=h
            if i==j:
                if inside:a+=p;d-=p
                else:c+=p;b-=p
    L=max(a,1-d,F(0));H=min(b,1-c,F(1))
    if L>H:raise ValueError('actual inconsistent source mass box')
    return L,H

def contrast(inside,q):
    q=F(q)
    if not 0<=q<=1:raise ValueError('actual probability')
    if inside:return min(F(1),(1-q)/q)if q else F(1)
    return -min(F(1),q/(1-q))if q<1 else F(-1)

def product_box(a,b):
    z=tuple(x*y for x in a for y in b);return min(z),max(z)

def scalar_box(G,P,Q,y,p_lo,h,inside):
    q,r=exact_mass_box(G,P,Q,y,p_lo,inside)
    return product_box(tuple(map(F,h)),(contrast(inside,r),contrast(inside,q)))

# Packed R32 route. Exact floor/ceil of unsigned mantissa * 2**signed
# exponent. No float conversion, no arbitrary tolerance.
def grid_bits(N):
    if type(N)is not int or N<0:raise ValueError('actual source extent')
    # max fixed grid satisfying signed int64 pair products and
    # per-symbol/source integer sums, incl the outward rounding +S-1.
    return min(31,(((1<<63)-1)//max(N,256)).bit_length()-1)
def grid_r32(buf,start,stop,k,*,upper=False):
    import numpy as np
    if not 1<=k<=31:raise ValueError('safe fixed grid precision')
    S=1<<k;n=stop-start
    Z=np.frombuffer(buf,dtype=np.dtype([('lm','<u8'),('le','<i8'),('hm','<u8'),('he','<i8')]),count=n,offset=32*start)
    m=Z['hm' if upper else 'lm'];e=Z['he' if upper else 'le']
    # Exponents >=0 with nonzero mantissa saturate at probability1.
    # clamp before +k avoids signed overflow even unknown very tiny p.
    z=np.maximum(np.minimum(e,0),-128)+k
    a=np.minimum(np.maximum(-z,0),64).astype(np.uint64)
    r=np.right_shift(m,np.minimum(a,63));r=np.where(a==64,0,r).astype(np.uint64)
    if upper:r=r+(np.left_shift(r,np.minimum(a,63))!=m)
    b=np.maximum(z,0).astype(np.uint64)
    # Need saturation BEFORE shift; m*2**b may exceed uint64.
    cap=np.right_shift(np.uint64(S),b)
    v=np.left_shift(np.minimum(m,cap),b)
    out=np.where(z>=0,v,np.minimum(r,np.uint64(S)))
    return out.astype(np.int64,copy=False)

def mean_grid(inside,qlo,qhi,S):
    """Return exact outward grid mean boxes given grid q endpoints."""
    import numpy as np
    def positive(q,up):
        # q<=S/2 gives saturated +1, so denominator zero safe.
        n=S*(S-q);den=np.maximum(q,1)
        return np.where(q<=S//2,S,(n+(den-1 if up else 0))//den)
    qlo=np.asarray(qlo,dtype=np.int64);qhi=np.asarray(qhi,dtype=np.int64)
    return (positive(qhi,False),positive(qlo,True)) if inside else(-positive(S-qhi,True),-positive(S-qlo,False))

def times_grid(a,b,c,d,S):
    import numpy as np
    x=a*c;y=a*d;z=b*c;t=b*d
    lo=np.minimum(np.minimum(x,y),np.minimum(z,t));hi=np.maximum(np.maximum(x,y),np.maximum(z,t))
    return lo//S,-((-hi)//S)

def group_boxes(q,p,Y,P,L,S,inside):
    import numpy as np
    # q sequence of (lo,hi) grid arrays, p target lower, actual Y known.
    zero=np.zeros(len(Y),dtype=np.int64)
    A=zero.copy();B=zero.copy();C=zero.copy();D=zero.copy()
    J=L[Y]
    for j,(z,(l,h))in enumerate(zip(P,q)):
        hit=J==j;l=np.maximum(l,np.where(hit,p,0))
        if z==1:A+=l;B+=h
        elif z==-1:C+=l;D+=h
        else:
            B+=h;D+=h
            if inside:A+=np.where(hit,p,0);D-=np.where(hit,p,0)
            else:C+=np.where(hit,p,0);B-=np.where(hit,p,0)
    a=np.maximum(A,np.maximum(0,S-D));b=np.minimum(B,np.minimum(S,S-C))
    valid=np.array([z>=0 if inside else z<=0 for z in P],dtype=np.bool_)[J]
    # Inconsistent membership on whole/out groups not part of class.
    if np.any((a>b)&valid):raise ValueError('actual inconsistent grid old masses')
    return np.minimum(a,b),np.maximum(a,b),valid

@dataclass(frozen=True)
class Bounds:
    G:tuple
    P:tuple
    S:int
    # count per byte; D[inside][side][byte], integer signed sum/S.
    count:tuple
    D:tuple
    provenance:object=None
    def weights(self,side,sign,theta,bits):
        """Return membership-specific directed lower CHORD or upper
        Jensen score ticks. Lower valid for any actual masses in boxes;
        upper valid for any actual detached same h and fixed theta.
        theta None on upper gives independent per-byte |theta|≤1
        relaxed upper with a *common sign* (safe all-rate)."""
        if side not in ('lower','upper')or sign not in(-1,1):raise ValueError('actual objective side')
        if theta is not None:
            t=F(theta)
            if not 0<=t<1:raise ValueError('strict proper positive reserve')
        elif side!='upper':raise ValueError('finite lower proposal needs actual gate')
        out=[]
        for s in (0,1):
            A=[]
            for y,n in enumerate(self.count):
                if not n:A.append(0);continue
                d=F(self.D[s][int((side=='upper')==(sign==1))][y]*sign,self.S)
                if side=='lower':
                    a=ticks(1+t,bits)[0];b=ticks(1-t,bits)[0]
                    A.append(floor((n+d)*a/2+(n-d)*b/2))
                else:
                    v=max(F(0),d/n) if theta is None else t*d/n
                    A.append(n*ticks(1+v,bits)[1])
            out.append(tuple(A))
        return tuple(out)

def collect_packed(raw,O,groups,group_buffers,target_buffer,W,physical,chunk_events,*,source_token=None,choose=None,feature=None):
    """Shared packed source stream; one R32 buffer per known group or
    one None (exact complement). Caller verifies all buffers belong to
    actual immutable old CP, source and chronology. Native fixed-point
    bounds intentionally widen R32, not score authority.

    feature(start,stop,Y,q,S) -> directed h grid pair, causal prebyte and
    independent of candidate cut. Default actual prior observed balanced
    mean of first known group, reset at doc start. 'static' uses h=1.
    choose iterable patterns or None (complete finite pattern menu iff
    completed). Return tuple Bounds; cap/refusal no complete proof.
    """
    import numpy as np
    G=check_partition(groups);N=len(raw);O=tuple(O);buffers=tuple(group_buffers)
    if not O or O[0]!=0 or O[-1]!=N or any(a>b for a,b in zip(O,O[1:]))or len(buffers)!=len(G)or sum(x is None for x in buffers)>1 or any(x is not None and len(x)!=32*N for x in buffers)or len(target_buffer)!=32*N:raise ValueError('actual old packet extents')
    if type(chunk_events)is not int or chunk_events<1:raise ValueError('actual scratch resource')
    k=grid_bits(N)
    if k<1:raise Refused('signed integer source grid extent')
    S=1<<k;L=np.array(group_labels(G),dtype=np.intp);Y0=np.frombuffer(raw,dtype=np.uint8)
    P=[]
    for x in (patterns(G)if choose is None else choose):
        x=check_pattern(G,x);W.charge(1,(len(P)+1)*len(G)*1024,'actual partition pattern menu');P.append(x)
    if len(set(P))!=len(P):raise ValueError('distinct partition pattern menu')
    # Preflight actual simultaneous retained summary and chunk arrays.
    # Named estimate not allocator/physical guarantee; external AS.
    physical.admit(8*1024*len(P))
    D=[np.zeros((2,2,256),dtype=np.int64)for _ in P];C=np.zeros(256,dtype=np.int64)
    prev=(0,0);hkind='static' if feature=='static' else 'prior' if feature is None else 'custom'
    for a in range(0,N,chunk_events):
        b=min(N,a+chunk_events);n=b-a
        physical.admit(8*n*(2*len(G)+48))
        W.charge(n*(len(G)+len(P)*len(G)*2),len(P)*1024+n*(2*len(G)+48),'actual packed old residual cut statistics')
        Y=Y0[a:b];q=[None if B is None else(grid_r32(B,a,b,k),grid_r32(B,a,b,k,upper=True))for B in buffers]
        if any(z is None for z in q):
            j=next(i for i,z in enumerate(q)if z is None)
            q[j]=(np.maximum(0,S-sum(z[1]for z in q if z is not None)),np.minimum(S,S-sum(z[0]for z in q if z is not None)))
        p=grid_r32(target_buffer,a,b,k)
        if hkind=='static':h0=h1=np.full(n,S,dtype=np.int64)
        elif hkind=='custom':
            h0,h1=feature(a,b,Y,tuple(q),S);h0=np.asarray(h0,dtype=np.int64);h1=np.asarray(h1,dtype=np.int64)
        else:
            M=L[Y]==0;u,v=mean_grid(True,*q[0],S);w,x=mean_grid(False,*q[0],S)
            z0=np.where(M,u,w);z1=np.where(M,v,x)
            h0=np.empty(n,dtype=np.int64);h1=np.empty(n,dtype=np.int64)
            h0[0],h1[0]=prev;h0[1:]=z0[:-1];h1[1:]=z1[:-1];prev=int(z0[-1]),int(z1[-1])
            # actual external resets, no leak across doc. search sorted.
            j=np.searchsorted(O,a,side='left');r=np.searchsorted(O,b,side='left')
            I=np.array(O[j:r],dtype=np.int64)-a
            h0[I]=0;h1[I]=0
        if len(h0)!=n or len(h1)!=n or np.any(h0<-S)or np.any(h0>h1)or np.any(h1>S):raise ValueError('actual causal contrast feature')
        C+=np.bincount(Y,minlength=256).astype(np.int64)
        for j,T in enumerate(P):
            for s in (0,1):
                lo,hi,valid=group_boxes(q,p,Y,T,L,S,bool(s))
                v,w=mean_grid(bool(s),lo,hi,S);x,z=times_grid(h0,h1,v,w,S)
                # np.bincount(weights=...) is FLOAT. exact integer add.at.
                np.add.at(D[j][s,0],Y[valid],x[valid]);np.add.at(D[j][s,1],Y[valid],z[valid])
    if int(C.sum())!=N:raise ArithmeticError('actual source count identity')
    return tuple(Bounds(G,p,S,tuple(map(int,C)),tuple(tuple(tuple(map(int,x))for x in s)for s in d),source_token)for p,d in zip(P,D))

def dense_price(mask):return 1+len(u(mask))
def sparse_price(mask):
    M=members(mask);return 1+len(u(len(M)))+sum(len(u(x))for x in M)
def channel_price(mask):
    if not 0<mask<FULL:raise ValueError('actual proper binary channel')
    return 1+min(33,1+dense_price(mask),1+sparse_price(mask),1+dense_price(FULL^mask),1+sparse_price(FULL^mask))

def choose_group(G,z,V,allowed,forced=0,penalty=lambda y:0):
    """Maximum additive subset under actual whole/out/split and
    allowed/forced membership constraints. Lex tie only deterministic."""
    A=members(G);U=tuple(i for i in A if (allowed>>i)&1);F0=tuple(i for i in A if (forced>>i)&1)
    if any(i not in U for i in F0):return
    c=lambda X:sum(V[i]-penalty(i)for i in X)
    if z==-1:
        if not F0:yield 0,0,0
    elif z==1:
        if len(U)==len(A):yield len(A),c(A),G
    else:
        B=sorted((i for i in U if i not in F0),key=lambda i:(-(V[i]-penalty(i)),i))
        score=c(F0);m=sum(1<<i for i in F0)
        for n in range(len(B)+1):
            k=len(F0)+n
            if 0<k<len(A):yield k,score,m
            if n<len(B):score+=V[B[n]]-penalty(B[n]);m|=1<<B[n]

def _dense(G,P,V,W):
    # For each highest included byte, optimize independently per group.
    for j in range(256):
        A=(1<<(j+1))-1;H=1<<j;R=[]
        for g,z in zip(G,P):
            q=max(choose_group(g,z,V,A,H&g),key=lambda v:(v[1],-v[2]),default=None)
            if q is None:break
            R.append(q)
            W.charge(g.bit_count(),256,'actual binary dense mask tariff')
        else:
            m=sum(x[2]for x in R)
            if 0<m<FULL:yield sum(x[1]for x in R),m,dense_price(m)

def _sparse(G,P,V,S,W):
    # Additive actual ULEB byte indices plus count-field width. One
    # per-count best score, no mask enumeration.
    D={0:(0,0)}
    for g,z in zip(G,P):
        B=tuple(choose_group(g,z,V,FULL,penalty=lambda y:S*len(u(y))))
        E={}
        for k,(v,m)in D.items():
            for n,w,a in B:
                h=k+n;q=v+w
                if h not in E or(q,-(m|a))>(E[h][0],-E[h][1]):E[h]=(q,m|a)
                W.charge(1,len(D)+len(B)+len(E),'actual binary sparse mask tariff')
        D=E
    for n,(v,m)in D.items():
        if 0<m<FULL:yield v-S*(1+len(u(n))),m,sparse_price(m)

def best_mask(G,P,weights,fee_scale,W):
    """Exact max of additive membership score minus fee_scale times
    physical *Channel.fair* bytes (not full enclosing CP unless caller
    proves additive field). Complete finite pattern P. This supports
    robust LOWER proposals and true detached all-rate UPPER bounds.
    """
    G=check_partition(G);P=check_pattern(G,P);V=tuple(tuple(map(int,z))for z in weights)
    if len(V)!=2 or any(len(z)!=256 for z in V)or type(fee_scale)is not int or fee_scale<0:raise ValueError('actual membership objective')
    best=None
    def offer(m):
        nonlocal best
        if not 0<m<FULL:return
        raw=sum(V[(m>>y)&1][y]for y in range(256));cp=channel_price(m)
        z=(raw-fee_scale*cp,-cp,-m,raw,m)
        if best is None or z>best:best=z
    for flip in (False,True):
        A=V if not flip else V[::-1];T=P if not flip else tuple(-z for z in P)
        d=tuple(b-a for a,b in zip(*A))
        for _,m,_ in _dense(G,T,d,W):offer(m^FULL if flip else m)
        for _,m,_ in _sparse(G,T,d,fee_scale,W):offer(m^FULL if flip else m)
    # Physical literal fixed 32-byte mask route, no code variation.
    d=tuple(b-a for a,b in zip(*V));R=[max(choose_group(g,z,d,FULL),key=lambda v:(v[1],-v[2]))for g,z in zip(G,P)]
    offer(sum(x[2]for x in R))
    if best is None:raise ArithmeticError('nonempty actual cut pattern')
    return dict(paid=best[0],raw=best[3],mask=best[4],channel_bytes=-best[1])

def prioritize(B,bits,W,*,channel_tariff=False,other_fee_floor=0):
    """Certified all-rate upper for fixed detached causal h and any
    unqueried cut in this pattern. Optional additive mandatory Channel
    fee only under actual enclosing codec proof; otherwise raw upper.
    Proposals: optimize robust chord at attained contrast direction;
    root may query actual selected mask if decision-changing.
    """
    S=1<<bits;f=8*S if channel_tariff else 0;N=sum(B.count)
    U=[];offers=[]
    for s in(-1,1):
        U.append(best_mask(B.G,B.P,B.weights('upper',s,None,bits),f,W))
        V=tuple(tuple(x*s for x in B.D[j][0 if s==1 else 1]) for j in(0,1))
        # Exact linear contrast-optimal membership weight. Candidate
        # proper gate from chord optimum, not true all-use optimum.
        M=best_mask(B.G,B.P,V,0,W)
        if M['raw']>0 and N:
            theta=F(M['raw'],B.S*N)
            if theta==1:
                D=3+3*N//8;theta=F(D-2,D) # strict tickets, <8-bit chord rounding loss
            V0=best_mask(B.G,B.P,B.weights('lower',s,theta,bits),f,W)
            offers.append((V0['mask'],s*theta,V0))
    return dict(global_upper=max(x['paid']for x in U)-8*other_fee_floor*S,upper_witnesses=tuple(U),lower_proposals=tuple(offers),scope='fixed causal detached feature, all cut masks in actual pattern; no latent/common-channel exclusion')

