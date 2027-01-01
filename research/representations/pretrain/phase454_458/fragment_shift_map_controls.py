"""Independent small signed geometry controls for fragment_shift_map_upper.

No source data. Enumerate all mathematical tiny geometries listed
below, direct proper start-distribution law (not interval ledger),
and independently enumerate every finite displacement including
all-invalid fallback. Directed-box reference evaluates each signed
anchor coefficient directly at each displacement, not the atlas.
These are regression controls, not empirical performance evidence.
Owner supplies actual named Budget and executes.
"""
from itertools import product
from fractions import Fraction as F
from fragment_shift_map_upper import Output,max_margin

def masses(O,endpoint):
    return {(f,j):w[endpoint]for f,j,w in O.hits}
def starts(L):return tuple((f,j)for f,n in enumerate(L)for j in range(n+1))
def shifts(L):
    n=max(L)+1
    return range(-n,n+1)
def exact_direct(L,y,v,A,domain):
    """Actual exact proper mixture of physical valid shifted starts
    and uniform invalid fallback, evaluate each full output separately.
    """
    X=starts(L);Y=masses(y,0);V=masses(v,0)
    UY=sum(Y.values(),F(0))/len(X);UV=sum(V.values(),F(0))/len(X)
    def run(P,d):
        q=r=F(0);lost=F(1)
        for (f,j),w in P.items():
            k=j+d
            if 0<=k<=L[f]:
                q+=w*Y.get((f,k),0);r+=w*V.get((f,k),0);lost-=w
        return (q+lost*UY)-(r+lost*UV)
    det=tuple(p for p in X if p[0]in domain)
    D={p:F(1,len(det))for p in det}
    return UY-UV,max(run(A,d)for d in shifts(L)),max(run(D,d)for d in shifts(L))

def box_direct(L,y,v,A,S,domain):
    """Exact independent corner upper per shift, no event atlas,
    include each actual signed coefficient and all valid misses.
    """
    X=starts(L);Y=masses(y,1);V=masses(v,0);u=(sum(Y.values(),F(0))-sum(V.values(),F(0)))/len(X)
    def run(P,d):
        z=u
        for f,j,l,h in P:
            k=j+d
            if 0<=k<=L[f]:
                c=Y.get((f,k),0)-V.get((f,k),0)-u
                z+=max(c*l/S,c*h/S)
        return z
    det=tuple(p for p in X if p[0]in domain);D=tuple((*p,1,1)for p in det)
    return max(run(A,d)for d in shifts(L)),max((u+sum((Y.get((f,j+d),0)-V.get((f,j+d),0)-u)/len(D)for f,j,l,h in D if 0<=j+d<=L[f]) if D else u)for d in shifts(L))

def run(B):
    cases=0;calls=0
    def check(L,values,A,S,domain):
        nonlocal cases,calls
        X=starts(L);Y=Output(tuple((*p,a)for p,(a,b)in zip(X,values)if a));V=Output(tuple((*p,b)for p,(a,b)in zip(X,values)if b))
        P={(f,j):F(l,S)for f,j,l,h in A};q,l,d=exact_direct(L,Y,V,P,domain)
        R=max_margin(L,Y,V,{"p":A,"empty":()},S,domain,B,owner_certified=True);calls+=1
        if R.uniform!=(q,q)or dict(R.linked)["p"].upper!=l or dict(R.linked)["empty"].upper!=q or R.detached.upper!=d or R.upper!=max(q,l,d):raise AssertionError("actual signed exact direct control")
        # Widen existing positive support only. Actual exact model
        # lies inside independent endpoint boxes even if widened
        # joint probabilities themselves need not sum <=1.
        W=tuple((f,j,max(0,a-1),min(S,b+1))for f,j,a,b in A)
        Y2=Output(tuple((f,j,(max(F(0),w[0]-F(1,8)),min(F(1),w[1]+F(1,8))))for f,j,w in Y.hits))
        V2=Output(tuple((f,j,(max(F(0),w[0]-F(1,8)),min(F(1),w[1]+F(1,8))))for f,j,w in V.hits))
        l2,d2=box_direct(L,Y2,V2,W,S,domain)
        R2=max_margin(L,Y2,V2,{"p":W},S,domain,B,owner_certified=True);calls+=1
        if dict(R2.linked)["p"].upper!=l2 or R2.detached.upper!=d2 or l2<l or d2<d:raise AssertionError("actual signed directed interval direct control")
        cases+=1
    L=(2,);F0=F(0);H=F(1,2);V=((F0,F0),(H,F0),(F0,H),(H,H))
    for Q in product(V,repeat=3):
        for a in range(3):
            for b in range(3-a):
                c=2-a-b;A=tuple((0,j,w,w)for j,w in enumerate((a,b,c))if w)
                check(L,Q,A,2,(0,))
        check(L,Q,(),2,())
    # Distinct prior fields and independent no-query context domain,
    # exact overlapping target+competitor supports, asymmetric mass.
    L=(1,2);Q=((F(1,3),F(2,3)),(F(0),F(1,5)),(F(1,4),F(0)),(F(2,5),F(2,5)),(F(0),F(0)))
    A=((0,0,2,2),(1,1,1,1),(1,2,3,3))
    for D in ((),(0,),(1,),(0,1)):check(L,Q,A,6,D)
    # Explicit no-target-hit improvement: suppress competitor,
    # not incorrectly prune because target has no hit witness.
    y=Output(());v=Output(((0,1,F(1)),));R=max_margin((2,),y,v,{"p":((0,0,1,1),)},1,(0,),B,owner_certified=True);calls+=1
    if R.uniform!=(F(-1,3),)*2 or dict(R.linked)["p"].upper!=0:raise AssertionError("required no-target-hit shift control")
    return dict(cases=cases,calls=calls,scope="tiny exact mathematical signed geometry controls, no data")

