"""Sparse exact proper old-relative categorical head learning.

For actual complete deterministic source group, maximize
 F(a,g)=Σ_i ln(a+g_{y_i}/B_i), a+Σg=1, a,g>=0.
Positive reserve required in deployed tickets. Objective concave.
At any interior optimum with reserve active, simplex multiplier N
by Euler; for fixed a each active g_y solves
 Σ_{i:y}1/(g_y+a B_i)=N. g_y(a) convex decreasing (implicit
 second derivative nonnegative), so a+Σg_y(a)=1 has the required
 nonzero root, with exact boundary cases. Numeric sparse KKT solves
 are proposals ONLY; exact directed point and global tangent below.

Actual source one packed y/B packet and occurrence-subset groups,
no N×alphabet dense exposure matrix or repeated old provider. Full
physical CP reprices all offered proper rows; finite offer != global
paid optimum. Complete source/operation decode verification required.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from array import array
from collections import defaultdict,Counter
from math import floor,ceil,isfinite,log
from role_capture_prefix import endpoint
from predictive_state_operations import ticks,ln2_ticks
from pst_exposure_upper import Stats,mixture_upper
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_free_terms import head_model
from prequential_group_evidence import REFUSALS


def dy(m,e):return F(m<<e)if e>=0 else F(m,1<<(-e))


class Source:
    """Actual same chronological y and directed strongest old target
    boxes. Owner binds exact source/old/term incidence. Normalized
    64-bit mantissas outward; no source text outside this owner.
    """
    def __init__(self,D,rows,*,source_token,old_token,owner_certified=False):
        if not D.valid or not D.sealed or D.events is None or owner_certified is not True or source_token!=D.source_token or old_token!=D.old_token:raise ValueError('actual complete same packed deterministic source')
        self.D=D;self.L=D.L;self.W=D.W;self.bits=D.bits;self.S=D.S;self.A=Arena(D.L);self.y=array('H');self.ml=array('Q');self.el=array('q');self.mh=array('Q');self.eh=array('q');self.N=0;self.valid=True
        if self.y.itemsize!=2 or self.ml.itemsize!=8 or self.el.itemsize!=8:raise Refused('actual packed source ABI')
        try:
            self.A.add(5*D.n)
            for y,b in rows:
                if self.N>=D.n or type(y)is not int or not 0<=y<=256:raise ValueError('actual complete raw byte/STOP source')
                a,h=map(F,b)
                if not 0<a<=h<=1:raise ValueError('actual positive strongest old target')
                self.W.charge(1,kind='actual packed relative-head source');m,e=endpoint(a,False);n,f=endpoint(h,True)
                self.y.append(y);self.ml.append(m);self.el.append(e);self.mh.append(n);self.eh.append(f);self.N+=1
            if self.N!=D.n:raise ValueError('actual complete source extent')
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.y=self.ml=self.el=self.mh=self.eh=[];self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def row(self,i):return int(self.y[i]),(dy(int(self.ml[i]),int(self.el[i])),min(F(1),dy(int(self.mh[i]),int(self.eh[i]))))


@dataclass(frozen=True)
class Point:
    row:object
    raw:tuple
    upper:int
    gradient:tuple # reserve then 257 literal derivative directed ticks
    drop:object # literal raw-loss upper if moved to reserve


class Group:
    def __init__(self,P,I,A):
        self.P=P;self.S=P.S;self.bits=P.bits;self.I=I;self.N=len(I);self.A=A;self.points={};self.upper=None;self.fitted=False
    def _arrays(self):
        import numpy as np
        P=self.P
        if hasattr(P,'numeric_arrays'):return P.numeric_arrays(self.I)
        J=np.asarray(self.I,dtype=np.int64);Y=np.asarray(P.y,dtype=np.int64)[J]
        # Numeric proposal only; exact source points use original boxes.
        lo=np.ldexp(np.asarray(P.ml,dtype=np.float64)[J],np.clip(np.asarray(P.el,dtype=np.int64)[J],-1074,1023))
        hi=np.ldexp(np.asarray(P.mh,dtype=np.float64)[J],np.clip(np.asarray(P.eh,dtype=np.int64)[J],-1074,1023))
        B=np.clip((lo+hi)/2,np.nextafter(0.,1.),1.);return Y,B
    def numeric(self,support=None):
        import numpy as np
        if not self.N:raise ValueError('actual source group nonempty')
        P=self.P;N=self.N;H=Arena(P.L)
        try:
            H.add(12*N+12*257);Y,B=self._arrays();n=np.bincount(Y,minlength=257).astype(float);obs=n>0;A=obs.copy()
            if support is not None:
                allowed=set(support);A=np.asarray([j in allowed for j in range(257)])&obs
            if not np.any(A):return (F(1),())
            # Neutral tangent and literal-boundary KKT cases.
            with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                J=np.bincount(Y,weights=1/B,minlength=257);mean=np.bincount(Y,weights=B,minlength=257)
            if np.max(J[A])<=N:return (F(1),())
            if np.all(A[obs])and float(np.sum(mean[obs]/n[obs]))<=1:
                q=n/N;p=(F(0),tuple((j,F(float(x)))for j,x in enumerate(q)if x));return _normalize(p)
            # All active g_y(a)<=n_y/N. Simultaneous sparse per-y
            # root bisection; no dense target columns. Precision from
            # actual one-byte rounding resolution D>3 N K/16.
            K=int(np.count_nonzero(A))+1;D=1+3*N*K//16;tol=1/max(1,D*K);mx=np.zeros(257);np.maximum.at(mx,Y,B);hi0=n/N
            def solve(a):
                l=np.maximum(0.,hi0-a*mx);h=hi0.copy();l[~A]=0;h[~A]=0
                with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                    active=A&(np.bincount(Y,weights=1/(a*B),minlength=257)>N)
                l[~active]=0;h[~active]=0
                # Safeguarded simultaneous Newton. Central half
                # acceptance ensures a uniform bracket contraction;
                # otherwise exact numeric midpoint fallback.
                g=(l+h)/2
                while float(np.max(h-l))>tol:
                    P.W.charge(N,kind='actual numeric sparse KKT inner proposal')
                    z=g[Y]+a*B
                    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                        w=1/z;v=np.bincount(Y,weights=w,minlength=257);d=np.bincount(Y,weights=w*w,minlength=257)
                    yes=(v>N)&active;l=np.where(yes,g,l);h=np.where(active&~yes,g,h)
                    m=(l+h)/2
                    # Exact source one-byte objective scale resolves
                    # sufficiently small numeric active derivative gap;
                    # directed point still sole upper authority.
                    if np.all(np.abs(v[active]-N)<=8*log(2)):return g
                    with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                        q=g+(v-N)/d
                    lo=l+(h-l)/4;hi=h-(h-l)/4
                    z=np.where(active&(q>lo)&(q<hi)&np.isfinite(q),q,m)
                    if np.all(z==g):break
                    g=z
                    if np.any(~np.isfinite(g)):raise Refused('numeric point underflow/overflow')
                return (l+h)/2
            l,h=0.,1.;best=None
            while h-l>1/max(1,D):
                a=(l+h)/2;g=solve(a);phi=a+float(np.sum(g))-1
                if not isfinite(phi):raise Refused('numeric sparse KKT root unresolved')
                if phi>0:h=a
                else:l=a
                # Normalize actual proposal before checking sparse
                # concavity tangent gap; numeric gap only efficiency.
                q0=a/(1+phi);q=g/(1+phi);z=q0*B+q[Y]
                with np.errstate(divide='ignore',over='ignore',invalid='ignore'):
                    d0=float(np.sum(B/z));d=np.bincount(Y,weights=1/z,minlength=257)
                    val=float(np.sum(np.log(z)-np.log(B)))
                if isfinite(val)and (best is None or val>best[0]):best=val,q0,q.copy()
                gap=max(d0,float(np.max(d[A])))-N
                if isfinite(gap)and gap<=8*log(2):break
            if best is None:raise Refused('numeric KKT point unresolved')
            _,a,g=best;return _normalize((F(float(a)),tuple((j,F(float(x)))for j,x in enumerate(g)if x>0)))
        finally:H.close()
    def point(self,row):
        """Exact complete directed source score and gradient tangent.
        q_y=a+g_y/B. ∂a=B/(aB+g_y), ∂g_y=1/(aB+g_y).
        Euler p·grad=N. Any proper simplex p' satisfies
        F(p')<=F(p)+max grad−N (concavity). No guessed optimum.
        """
        if row in self.points:return self.points[row]
        P=self.P;S=self.S;z=row.total;a=F(row.reserve,z);G={y:F(v,z)for y,v in row.extra};dl=[0]*258;dh=[0]*258;lo=hi=0;Y=Counter();U=defaultdict(int);base=ticks(a,self.bits)
        for i in self.I:
            y,(p,q)=P.row(i);g=G.get(y,F(0));l=a*p+g;h=a*q+g;P.W.charge(1,kind='actual directed sparse relative-head point');Y[y]+=1
            # Monotonic endpoints of gradient functions, exact
            # independent directed true old law.
            dl[0]+=floor(S*p/l);dh[0]+=ceil(S*q/h);dl[1+y]+=floor(S/h);dh[1+y]+=ceil(S/l)
            if g:
                x,b=ticks(a+g/q,self.bits)[0],ticks(a+g/p,self.bits)[1];lo+=x;hi+=b;U[y]+=b
            else:lo+=base[0];hi+=base[1]
        gap=max(0,max(dh)-self.N*S);lnlo=ln2_ticks(self.bits)[0];upper=hi+ceil(F(gap*S,lnlo));drop={y:max(0,b-Y[y]*ticks(a+G[y],self.bits)[0])for y,b in U.items()}
        A=Point(row,(lo,hi),upper,tuple(zip(dl,dh)),drop);self.A.add(4+2*258+2*len(drop));self.points[row]=A;self.upper=upper if self.upper is None else min(self.upper,upper);return A
    def quantize(self,p):
        from latent_stack_language import Emission
        a,V=p;K=1+len(V);D=1+3*self.N*K//16;C={D};z=127
        while z<D:C.add(z);z=128*(z+1)-1
        A={Emission(1)}
        for d in C:
            r=max(1,ceil(d*a));A.add(Emission(r,tuple((y,ceil(d*x))for y,x in V if x)))
        return tuple(sorted(A,key=lambda r:(len(r.wire()),r.wire())))
    def sparse(self,point):
        """Certified deletion to old reserve. For removing any set Y
        of literals, all other observed ratios increase; each removed
        y ratio>=a+g_y, so total loss<=Σ drop[y]. Actual row tariff
        (and full CP reprice later). No heuristic loss threshold.
        """
        from latent_stack_language import Emission
        row=point.row;D=dict(row.extra);r=row.reserve;A=tuple(D);best=row;loss=0
        # Each accepted removal pays its own actual row-code saving
        # against the same conservative loss upper.
        for y in sorted(A,key=lambda j:point.drop.get(j,0)):
            n=D[y];Q=dict(D);del Q[y];x=Emission(r+n,tuple(sorted(Q.items())));saved=8*self.S*(len(best.wire())-len(x.wire()))
            if point.drop.get(y,0)<saved:r+=n;D=Q;best=x;loss+=point.drop.get(y,0)
        return best,loss
    def fit(self,native=None,*,refit_sparse=True):
        from latent_stack_language import Emission
        run=self.point if native is None else lambda r:native.point(self,r)
        run(Emission(1));p=self.numeric()
        Q=[run(r)for r in self.quantize(p)];seen=set()
        for x in tuple(Q):
            r,loss=self.sparse(x)
            if r!=x.row:
                q=run(r);Q.append(q)
                if refit_sparse and r.extra:
                    k=tuple(y for y,n in r.extra)
                    if k not in seen:
                        seen.add(k);p=self.numeric(k);Q.extend(run(s)for s in self.quantize(p))
        self.fitted=True;return tuple(sorted({x.row:x for x in Q}.values(),key=lambda x:(-x.raw[0],len(x.row.wire()),x.row.wire())))


def _normalize(p):
    a,V=p;s=a+sum((x for y,x in V),F(0))
    if s<=0:raise Refused('actual positive numeric proposal simplex')
    return a/s,tuple((y,x/s)for y,x in V if x)


class Panel:
    """Actual immutable source shared between deterministic term
    partitions. Identical occurrence-subsets reuse all point/gradient
    work; actual physical row keys always separately priced.
    """
    def __init__(self,S):
        self.S=S;self.D=S.D;self.A=Arena(S.L);self.groups=[];self.I={};self.owners={}
    def close(self):self.groups.clear();self.I.clear();self.owners.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def ownership(self,Q):
        if Q in self.owners:return self.owners[Q]
        D=self.D;C=Q.colors(D);R=defaultdict(lambda:array('I')if D.n<1<<32 and array('I').itemsize==4 else[])
        for i,t in enumerate(D.events):
            k=D.terms[t].type,C[t];D.W.charge(1,kind='actual deterministic head group incidence');R[k].append(i)
        A={}
        for k,z in R.items():
            w=z.tobytes()if isinstance(z,array)else tuple(z);j=self.I.get(w)
            if j is None:self.A.add(2+2*len(z));j=len(self.groups);self.I[w]=j;self.groups.append(Group(self.S,z,self.A))
            A[k]=j
        self.owners[Q]=A;return A
    def fit(self,Q,*,physical=None,native=None):
        D=self.D;M=Q.materialize(D.M);A=self.ownership(Q);U=0;V={}
        for k,j in A.items():
            G=self.groups[j]
            if not G.fitted:V[k]=G.fit(native)
            else:V[k]=tuple(sorted(G.points.values(),key=lambda r:-r.raw[0]))
            U+=G.upper
        base=len(M.old);S=D.S;fee=8*S*(len(M.wire())-base);best=None;offers={}
        def offer(rows):
            nonlocal best
            Z=head_model(M,{k:r.row for k,r in rows.items()if r.row.extra});cp=Z.wire()
            if physical is not None and len(cp)>physical:return
            if cp in offers:return
            raw=tuple(sum(r.raw[j]for r in rows.values())for j in(0,1));d=8*S*(len(cp)-base);R=dict(model=Z,cp=cp,raw=raw,paid=(raw[0]-d,raw[1]-d),rows=dict(rows));offers[cp]=R
            if best is None or R['paid'][0]>best['paid'][0]:best=R
        # Actual row-neutral, raw-best, standalone physical row-best
        # and all-use one-row replacements. Full CP reprices all.
        from latent_stack_language import Emission
        neutral={k:next(r for r in X if not r.row.extra)for k,X in V.items()}
        offer(neutral);offer({k:max(X,key=lambda r:r.raw[0])for k,X in V.items()});offer({k:max(X,key=lambda r:r.raw[0]-8*S*len(r.row.wire()))for k,X in V.items()})
        for k,X in V.items():
            for r in X:
                if r.row.extra:offer(dict(neutral,**{})|{k:r})
        # Whole physical row sharing/defaults may favor simultaneous
        # edits differently from standalone row tariff.
        if best is not None:
            for k,X in V.items():
                for r in X:offer(best['rows']|{k:r})
        return dict(best=best,upper=U,paid_upper=U-fee,offers=tuple(sorted(offers.values(),key=lambda r:-r['paid'][0])),groups=len(A),physical_fee_lower=fee)


class PackedSource:
    """Borrow actual root-owned separate y uint16 and inverse-old R32
    columns (little endian), no new raw observer traversal. Complete
    source/old hashes and physical byte alignment certified by owner.
    """
    def __init__(self,y,inverse,N,bits,L,W,source_token,old_token,*,owner_certified=False):
        import numpy as np,sys
        if owner_certified is not True or source_token is None or old_token is None or type(N)is not int or N<1 or sys.byteorder!='little' or len(y)!=2*N or len(inverse)!=32*N:raise ValueError('actual complete packed strongest old source columns')
        self.L=L;self.W=W;self.N=N;self.bits=bits;self.S=1<<bits;self.source_token=source_token;self.old_token=old_token;self.y_packet=y;self.inv_packet=inverse
        self.y=np.frombuffer(y,dtype='<u2');self.inv=np.frombuffer(inverse,dtype=[('ml','<u8'),('el','<i8'),('mh','<u8'),('eh','<i8')]);self.valid=True
        if np.any(self.y>256):raise ValueError('actual raw byte/STOP symbols')
    def row(self,i):
        x=self.inv[i];a=dy(int(x['ml']),int(x['el']));b=dy(int(x['mh']),int(x['eh']))
        if not 1<=a<=b:raise ValueError('actual positive inverse old target enclosure')
        return int(self.y[i]),(1/b,1/a)
    def numeric_arrays(self,I):
        import numpy as np
        J=np.asarray(I,dtype=np.int64);Q=self.inv[J];Y=self.y[J].astype(np.int64)
        # Inverse h may overflow binary64; compute B=1/h via
        # exponent negation, numeric proposal only.
        a=np.ldexp(1/Q['mh'].astype(np.float64),-np.clip(Q['eh'],-1023,1074));b=np.ldexp(1/Q['ml'].astype(np.float64),-np.clip(Q['el'],-1023,1074));return Y,np.clip((a+b)/2,np.nextafter(0.,1.),1.)
    def native_buffers(self):
        import ctypes as C
        from sparse_relative_heads_native import U16,R
        if self.y.ctypes.data%2 or self.inv.ctypes.data%8:raise Refused('actual packed native column alignment')
        return self.y.ctypes.data_as(C.POINTER(U16)),self.inv.ctypes.data_as(C.POINTER(R))


class ColorPanel:
    """Same immutable actual target columns across independently
    decoded deterministic color programs. Root supplies exact
    color packet bound to actual neutral CP (flattened type offsets).
    Equality occurrence subsets share one numeric/exact point bank;
    physical candidate law and code never deduplicated by hash alone.
    """
    def __init__(self,S):
        self.S=S;self.A=Arena(S.L);self.groups=[];self.I={};self.owners={}
    def close(self):self.groups.clear();self.I.clear();self.owners.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def ownership(self,M,colors,*,owner_certified=False):
        import numpy as np
        if owner_certified is not True or len(colors)!=4*self.S.N or M.mode or any(h.default.extra or any(r.extra for i,r in h.rows)for h in M.heads):raise ValueError('actual decoded neutral color/source binding')
        C=np.frombuffer(colors,dtype='<u4');dims=tuple(t.dim for t in M.types);K=sum(dims)
        if np.any(C>=K):raise ValueError('actual finite typed color extent')
        # Actual observed group IDs only; no Cartesian state chart.
        from bisect import bisect_right
        O=[];q=0
        for d in dims:O.append(q);q+=d
        A={};H=Arena(self.S.L)
        try:
            H.add(3*self.S.N);self.S.W.charge(self.S.N*self.S.N.bit_length(),kind='actual packed color incidence sorting')
            for c in map(int,np.unique(C)):
                self.S.W.charge(self.S.N,kind='actual source color group extraction')
                z=np.flatnonzero(C==c)
                if self.S.N<1<<32 and array('I').itemsize==4:
                    v=array('I');v.frombytes(z.astype('<u4',copy=False).tobytes());w=v.tobytes()
                else:v=list(map(int,z));w=tuple(v)
                j=self.I.get(w)
                if j is None:self.A.add(2+2*len(v));j=len(self.groups);self.I[w]=j;self.groups.append(Group(self.S,v,self.A))
                t=bisect_right(O,c)-1;A[t,c-O[t]]=j
            return A
        finally:H.close()
    def fit(self,M,colors,*,owner_certified=False,physical=None,native=None,refit_sparse=True):
        A=self.ownership(M,colors,owner_certified=owner_certified);U=0;V={};S=self.S.S
        for k,j in A.items():
            G=self.groups[j]
            if not G.fitted:V[k]=G.fit(native,refit_sparse=refit_sparse)
            else:V[k]=tuple(sorted(G.points.values(),key=lambda r:-r.raw[0]))
            U+=G.upper
        return _price(M,V,U,S,physical)


def _price(M,V,U,S,physical,*,build=None,fee_floor=None):
    base=len(M.old);fee=8*S*(len(M.wire())-base)if fee_floor is None else fee_floor;best=None;offers={}
    make=head_model if build is None else build
    def offer(rows):
        nonlocal best
        Z=make(M,{k:r.row for k,r in rows.items()if r.row.extra});cp=Z.wire()
        if physical is not None and len(cp)>physical or cp in offers:return
        raw=tuple(sum(r.raw[j]for r in rows.values())for j in(0,1));d=8*S*(len(cp)-base);R=dict(model=Z,cp=cp,raw=raw,paid=(raw[0]-d,raw[1]-d),rows=dict(rows));offers[cp]=R
        if best is None or R['paid'][0]>best['paid'][0]:best=R
    neutral={k:next(r for r in X if not r.row.extra)for k,X in V.items()}
    offer(neutral);offer({k:max(X,key=lambda r:r.raw[0])for k,X in V.items()});offer({k:max(X,key=lambda r:r.raw[0]-8*S*len(r.row.wire()))for k,X in V.items()})
    for k,X in V.items():
        for r in X:
            if r.row.extra:offer(neutral|{k:r})
    if best is not None:
        for k,X in V.items():
            for r in X:offer(best['rows']|{k:r})
    return dict(best=best,upper=U,paid_upper=U-fee,offers=tuple(sorted(offers.values(),key=lambda r:-r['paid'][0])),groups=len(V),physical_fee_lower=fee)


def decoded_color_score(P,M,colors,*,owner_certified=False,native=None):
    """Actual independent decoded head rows on same complete owner
    color schedule. Exact all-source point; no hidden target labels.
    Verify color packet semantics against decoded operation/CP first.
    """
    from latent_stack_language import Emission
    from latent_free_terms import head_model
    # Neutral copy of actual same operation/shape/policy for binding
    A=head_model(M,{})
    with ColorPanel(P)as C:
        I=C.ownership(A,colors,owner_certified=owner_certified);lo=hi=0
        for (t,s),j in I.items():
            h=M.heads[t];r=dict(h.rows).get(s,h.default);G=C.groups[j];q=G.point(r)if native is None else native.point(G,r);lo+=q.raw[0];hi+=q.raw[1]
        d=8*P.S*(len(M.wire())-len(M.old));return dict(raw=(lo,hi),paid=(lo-d,hi-d),events=P.N,complete=True,cp=M.wire())
