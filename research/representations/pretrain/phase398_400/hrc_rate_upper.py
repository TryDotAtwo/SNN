"""Actual HRC1 same fixed operation all-rate source upper.

Owner actual prior Adaptive.prepare frozen old RCR + relation packet.
Whole-field HGM grammar, NOT first-cut. At each REL capture launch,
old continuation O (actual old global/context atom+raw reserve law),
relation continuation C=sum matched count/N * inv * suffix. Actual
shared t=b/a gives (O+t*N*C)/(1+t*N), N=0 exact old. Backward max over
t box endpoints independently per actual invocation is a safe upper
over EVERY globally tied rate (even arbitrary context gates on same
expert support). Other physical grammar choices unchanged.

Fresh continuation private END=1/2 retains launch branch; backwards
F_i=1/2 B_dest(i)+1/2 F_{i+1}, raw old byte factor cancels. Outer
Phase170 JPP1 length/STOP and strongest anchor normalization remain
owner responsibility. No changed relation/program/provider exclusion.
No raw source loader or run.
"""
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from hierarchical_grammar_kernel import Adaptive as OldAdaptive,GLOBAL,CONTEXT
from hierarchical_relational_grammar import REL_GLOBAL,REL_CONTEXT

def ratio(E,w,j,PL,PU,prec,*,mode=None,rate_box=(F(0),None),point=False,lower=False,owner_certified=False):
    """Grammar byte-content-relative upper for shared t=b/a interval.
    point=True fixes actual decoded tickets, lower optionally exact
    lower endpoint. rate_box high=None means all unbounded proper
    positive old-reserve rates, with limiting pure relation allowed
    in the upper. Source calls do NOT commit actual observed field.
    """
    m=E.rel.mode if mode is None else mode
    if owner_certified is not True or not E.valid or type(w)is not bytes or j not in(0,1)or len(PL)!=len(w)+1 or len(PU)!=len(w)+1 or m not in E.controls or type(point)is not bool or type(lower)is not bool or lower and not point:raise ValueError("actual same live HRC source control and prefix ledger")
    a,b=rate_box
    a=F(a);b=None if b is None else F(b)
    if a<0 or b is not None and b<a:raise ValueError("actual nonnegative shared relation ticket ratio box")
    if not point and m!=3 and not E.rel.tickets[1]:raise ValueError("actual positive support-cover HRC provider required for all-rate upper")
    E.control=m;E.prepare(w,j);C=E._compiler(j,m);L=E.L;n=len(w);K=len(C.nodes)
    H=Arena(L);Z=D(0);ONE=D(1);HALF=D("0.5")
    def check(x):
        if L.bits is not None and x.bit_length()>L.bits:raise Refused("actual relation rate integer limb")
        return x
    def blend(O,R,N,t):
        if not N:return O
        if t is None:return R
        u,v=t.denominator,t.numerator;z=check(v*N)
        return (D(u)*O+D(z)*R)/D(check(u+z))
    try:
        dense=(n+1)*K<=max(0,L.cells-L.live)-3*K
        H.add(3*K)
        if dense:H.add((n+1)*K);B=[[Z]*(n+1)for _ in range(K)]
        else:B=[{}for _ in range(K)]
        fresh=[Z]*K
        def get(k,i):return B[k][i]if dense else B[k].get(i,Z)
        def put(k,i,x):
            if dense:B[k][i]=x
            elif x:H.add(2);B[k][i]=x
        with localcontext()as c:
            c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999
            def inv(i,q):return ONE if i==q else PL[q]/PU[i]if lower else PU[q]/PL[i]
            d=E.base.rows[j][1];s=sum(d);D0=tuple(D(v)/D(s)for v in d)
            G=E.root.G;dw=tuple(G.tok.words[k]for k in(G.source_delims if j==0 else G.query_delims))
            if any(not x for x in dw):raise ValueError("actual strictly advancing outer byte delimiter")
            t=F(E.rel.tickets[1],E.rel.tickets[0])if m!=3 else F(0)
            for i in range(n,-1,-1):
                X={};A=Arena(L);cache=True
                try:
                    def matches(k):
                        nonlocal cache
                        if k in X:return X[k]
                        if not cache:return OldAdaptive.matches(E,k,w,i,None)
                        V=Arena(L);R=[]
                        try:
                            for q,r in OldAdaptive.matches(E,k,w,i,None):V.add(2);R.append((q,r))
                            A.add(V.n);V.close();X[k]=tuple(R);return X[k]
                        except Refused:
                            V.close();A.close();X.clear();cache=False;return OldAdaptive.matches(E,k,w,i,None)
                        finally:V.close()
                    # Compiler child IDs smaller: backward within same
                    # raw position is ascending node ID. Outer block
                    # delimiter returns to root at strictly later pos.
                    for k,N in enumerate(C.nodes):
                        L.charge();v=Z
                        if N.kind==0:
                            if i==n:v=D0[0]
                            else:
                                for s,p in zip(dw,D0[1:]):
                                    L.charge(1+len(s))
                                    if w.startswith(s,i):
                                        q=i+len(s);v+=p*inv(i,q)*get(C.root,q)
                        elif N.kind==1:
                            s=N.value
                            if w.startswith(s,i):
                                q=i+len(s);v=inv(i,q)*get(N.dest[0],q)
                        elif N.kind==2:
                            d=N.dest[0];f=HALF*get(d,i)
                            if i<n:f+=HALF*fresh[k]
                            fresh[k]=f
                            rel=N.value in(REL_GLOBAL,REL_CONTEXT);key=CONTEXT if N.value==REL_CONTEXT else GLOBAL if N.value==REL_GLOBAL else N.value
                            _,T,r=OldAdaptive.row(E,key,None,i)
                            O=D(r)/D(T)*f
                            for q,h in matches(key):
                                L.charge();O+=D(h)/D(T)*inv(i,q)*get(d,q)
                            v=O
                            if rel:
                                z,J=E.relation_row(i)
                                if z:
                                    R=Z
                                    for q,h in J:
                                        L.charge();R+=D(h)/D(z)*inv(i,q)*get(d,q)
                                    if point:v=blend(O,R,z,t)
                                    else:v=max(blend(O,R,z,a),blend(O,R,z,b))
                        else:
                            p=E.tickets(N,None);z=sum(p)
                            for h,d in zip(p,N.dest):
                                L.charge()
                                if h:v+=D(h)/D(z)*get(d,i)
                        put(k,i,v)
                finally:A.close()
            v=get(C.root,0)
            if not v.is_finite()or v<0:raise ArithmeticError("actual directed nonnegative relation grammar bound")
            return v
    finally:H.close()

