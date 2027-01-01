"""Proper public confidence odds controller over actual ROP provider.

Generic finite codebook readout (arbitrary actual public feature tuple)
and installed RCP1 adapter for the strongest existing remote-address
odds law. Same actual public clocks, one augmented record per address,
no duplicate latent posterior. Confidence computed from FROZEN ROP law
after observed byte, not the additional correction. No data/query.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import deque,defaultdict,Counter
from causal_native_package import u,blob,Reader as Code,finish,index
from predictive_state_operations import Refused,ticks
from broad_public_odds import rate_wire,rate_read,OddsMoments
from remote_odds_model import RemoteOdds,policy_wire,policy_read
from leaf_role_policy import ref_codec,read_refs,deltas,read_deltas
from role_old_law import old_definition
from confidence_quantizer import Quantizer,ScalarClassifier,exact,box,separator,rw
from broad_remote_acquire import product,ceildiv
from remote_odds_bank import Family

@dataclass(frozen=True)
class Head:
    arity:int
    rows:tuple # actual finite public code coordinates -> positive odds
    def __post_init__(self):
        T={}
        if type(self.arity)is not int or self.arity<0:raise ValueError('actual public head arity')
        for a,r in self.rows:
            a=tuple(a);r=exact(r)
            if len(a)!=self.arity or any(type(z)is not int or z<0 for z in a)or r<=0 or a in T:raise ValueError('actual unique positive public odds row')
            T[a]=r
        object.__setattr__(self,'rows',tuple(sorted((a,r)for a,r in T.items()if r!=1)))
        object.__setattr__(self,'_D',dict(self.rows))
    def rate(self,a):
        if len(a)!=self.arity:raise ValueError('actual public code signature')
        return self._D.get(tuple(a),F(1))
    def neutral(self):return not self.rows
    def wire(self):
        return u(self.arity)+u(len(self.rows))+b''.join(b''.join(map(u,a))+blob(rate_wire(r))for a,r in self.rows)

def head_bank(A):
    K=tuple(sorted({r for H in A for a,r in H.rows},key=rate_wire));I={r:i for i,r in enumerate(K)}
    p=b'\0'+u(len(A))+b''.join(blob(H.wire())for H in A)
    q=b'\1'+u(len(K))+b''.join(blob(rate_wire(r))for r in K)+u(len(A))+b''.join(u(H.arity)+u(len(H.rows))+b''.join(b''.join(map(u,a))+u(I[r])for a,r in H.rows)for H in A)
    return min((p,q),key=lambda z:(len(z),z))
def read_head(R,K=None):
    d,n=R.uint(),R.uint()
    return Head(d,tuple((tuple(R.uint()for _ in range(d)),rate_read(R.blob())if K is None else K[index(R.uint(),len(K))])for _ in range(n)))
def bank_read(w):
    R=Code(w);t=R.raw(1)[0];A=[]
    if t==0:
        for _ in range(R.uint()):
            r=R.blob();Q=Code(r);H=read_head(Q);finish(Q,H.wire());A.append(H)
    elif t==1:
        K=tuple(rate_read(R.blob())for _ in range(R.uint()))
        for _ in range(R.uint()):A.append(read_head(R,K))
    else:raise ValueError('actual public confidence head bank')
    A=tuple(A);finish(R,head_bank(A));return A

def mass(q,r):
    q=exact(q);r=exact(r)
    if not 0<=q<=1 or r<=0:raise ValueError('actual positive group law')
    return r*q/(1+(r-1)*q)
def confidence(q,y):
    q=exact(q);m=(F(y)-q)/max(q,1-q)
    return (1-m)/2
def confidence_box(Q,y):
    a,b=map(exact,Q)
    if not 0<=a<=b<=1 or y not in(0,1):raise ValueError('actual observed group interval')
    l,h=confidence(a,y),confidence(b,y) # nondecreasing p1
    return ((1-h,1-l),(l,h))


def scope_vector_wire(A,k):
    """Known-length reference vector: actual constant, dense, or
    sparse default exceptions. Default fee optimized over ALL
    observed refs (each exception index costs at least one byte)."""
    A=tuple(A)
    if k<1 or any(type(x)is not int or not 0<=x<k for x in A):raise ValueError('actual scoped head references')
    best=b'\1'+ref_codec(A,k)
    if not A:return best
    H=Counter(A)
    if len(H)==1:
        q=b'\0'+u(A[0]);best=min((best,q),key=lambda x:(len(x),x))
    for d,n in sorted(H.items(),key=lambda x:(-x[1],x[0])):
        m=len(A)-n
        # Subtag, default and count fields, m ULEB index deltas,
        # one reference-code tag; actual nonnegative payload.
        if 2+len(u(d))+len(u(m))+m>len(best):continue
        I=tuple(i for i,x in enumerate(A)if x!=d)
        q=b'\2'+u(d)+u(m)+deltas(I)+ref_codec(tuple(A[i]for i in I),k)
        if (len(q),q)<(len(best),best):best=q
    return best
def scope_vector_read(R,n,k):
    t=R.raw(1)[0]
    if t==0:
        d=R.uint();index(d,k);return (d,)*n
    if t==1:return read_refs(R,n,k)
    if t==2:
        d=R.uint();index(d,k);m=R.uint()
        if m>n:raise ValueError('actual scoped exception count')
        I=read_deltas(R,m);X=read_refs(R,m,k);A=[d]*n
        for i,x in zip(I,X):A[index(i,n)]=x
        return tuple(A)
    raise ValueError('actual scoped reference vector')

def confidence_policy_wire(R,A,k):
    """Exact policy on complete public FNG leaf support, not FIT mask.
    Reuse actual old ROP semantic active leaf/recipe ordinals. Constant
    and dense/sparse refs do NOT pay the already encoded old mask.
    General full policy remains an exact fallback.
    """
    A=tuple(A);I=tuple(i for i,v in enumerate(R.ids)if v)
    if len(A)!=len(R.ids)or any(not 0<=x<k or not r and x for x,r in zip(A,R.ids)):
        raise ValueError('actual same old ROP activation scope')
    B=tuple(A[i]for i in I);opts=[policy_wire(R.base,A,k),b'\3'+scope_vector_wire(B,k)]
    if not I:return min(opts,key=lambda x:(len(x),x))
    C=[Counter()for _ in R.recipes]
    for i in I:C[R.ids[i]-1][A[i]]+=1
    # Every canonical ROP recipe used on at least one semantic leaf.
    if any(not h for h in C):raise ValueError('actual old used recipe IDs')
    D=tuple(min(h,key=lambda x:(-h[x],len(u(x)),x))for h in C)
    E=tuple(j for j,i in enumerate(I)if A[i]!=D[R.ids[i]-1])
    if not E:opts.append(b'\4'+scope_vector_wire(D,k))
    else:
        # Extra exact recipe-default + active-ordinal overrides.
        # Modal defaults are an offered actual representation, not
        # global minimum jointly over all possible tied defaults.
        opts.append(b'\5'+blob(scope_vector_wire(D,k))+u(len(E))+deltas(E)+ref_codec(tuple(B[i]for i in E),k))
    return min(opts,key=lambda x:(len(x),x))
def confidence_policy_read(w,R,k):
    if not w:raise ValueError('actual public confidence policy')
    if w[0] in (0,1,2):A=policy_read(w,R.base,k)
    else:
        Q=Code(w);t=Q.raw(1)[0];I=tuple(i for i,v in enumerate(R.ids)if v)
        if t==3:B=scope_vector_read(Q,len(I),k)
        elif t==4:
            D=scope_vector_read(Q,len(R.recipes),k);B=tuple(D[R.ids[i]-1]for i in I)
        elif t==5:
            q=Q.blob();C=Code(q);D=scope_vector_read(C,len(R.recipes),k);finish(C,scope_vector_wire(D,k))
            B=[D[R.ids[i]-1]for i in I];m=Q.uint()
            if m>len(I):raise ValueError('actual old active scope exception count')
            E=read_deltas(Q,m);X=read_refs(Q,m,k)
            for j,x in zip(E,X):B[index(j,len(B))]=x
            B=tuple(B)
        else:raise ValueError('actual inherited ROP scope policy tag')
        A=[0]*len(R.ids)
        for i,x in zip(I,B):A[i]=x
        A=tuple(A);finish(Q,confidence_policy_wire(R,A,k))
    if confidence_policy_wire(R,A,k)!=w:raise ValueError('actual canonical confidence scope policy')
    return A

def n_codes(Q):return Q.cells if isinstance(Q,ScalarClassifier)else len(Q.rep)

class Model:
    """Actual frozen ROP provider, shared finite confidence readout
    heads over (previous hard group, remote hard group/missing,
    remote finite confidence code+1 or 0 missing). Whole checkpoint,
    not free extra labels. New candidate head policy uses actual FNG
    leaf IDs and existing direct/default/inherited physical tariff.
    """
    def __init__(self,R,Q,heads):
        if not isinstance(R,RemoteOdds)or not isinstance(Q,(Quantizer,ScalarClassifier))or Q.K!=2 or not Q.tag:raise ValueError('actual finite binary confidence provider')
        if isinstance(Q,Quantizer)and Q.tag==1:Q=ScalarClassifier(Q.cuts) # no unused pmf tariff
        A=tuple(heads)
        if len(A)!=len(R.R)or any(h is not None and (not isinstance(h,Head)or h.arity!=3 or any(a[0]>1 or a[1]>2 or (a[1]==2)!=(a[2]==0)or a[2]>n_codes(Q)for a,r in h.rows))for h in A):
            raise ValueError('actual shared confidence readout geometry')
        # Existing ROP neutral/missing recipe has no remote provider;
        # no changes of actual activation hidden in this adapter.
        A=tuple(None if r is None or h is None or h.neutral()else h for r,h in zip(R.R,A))
        K=tuple(sorted(set(h for h in A if h is not None),key=Head.wire));D={h:i+1 for i,h in enumerate(K)}
        self.R=R;self.Q=Q;self.heads=K;self.ids=tuple(0 if h is None else D[h]for h in A)
        self.old=R.wire();self.mask=R.mask;self.base=old_definition(R.old)
    def wire(self):
        if not self.heads:return self.old
        return b'RCP1'+blob(self.old)+blob(self.Q.wire())+blob(head_bank(self.heads))+blob(confidence_policy_wire(self.R,self.ids,len(self.heads)+1))
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b'RCP1':raise ValueError('actual active public confidence CP; neutral is original ROP1')
        P=RemoteOdds.read(R.blob());wq=R.blob();Q=ScalarClassifier.read(wq)if wq.startswith(b'QCL1')else Quantizer.read(wq);K=bank_read(R.blob())
        A=confidence_policy_read(R.blob(),P,len(K)+1);M=cls(P,Q,tuple(None if not i else K[i-1]for i in A));finish(R,M.wire());return M
    def reader(self,resources):return Online(self,resources)
    def correction(self,l,args):
        i=self.ids[l];return F(1)if not i or args is None else self.heads[i-1].rate(args)

class State:
    """One actual ROP address clock, exact same hard provider with
    augmented finite confidence code. Identity aliases across ancestor
    keys same (time,group,code) record. No source future/lookahead.
    """
    def __init__(self,R,Q):
        if Q.K!=2 or not Q.tag:raise ValueError('actual finite confidence encoder')
        self.R=R;self.Q=Q;self.reset()
    def reset(self):
        self.depth=0;self.history=b'';self.prev=None
        self.memory={k:deque()for k in self.R.required};self.max_records=sum(self.R.required.values())
    def features(self):
        R=self.R;l=R.base.leaf(self.history)
        if self.depth<R.warmup or R.R[l]is None:return l,None,F(1)
        a=R.R[l];k=R.addresses[l];g=2;c=0
        for t,z,q in reversed(self.memory[k]):
            age=self.depth-t
            if age<a.lo:continue
            if a.hi is None or age<=a.hi:g,c=z,q+1
            break
        return l,(self.prev,g,c),a.rate(self.prev,g)
    def commit(self,y,qbox):
        index(y,256);R=self.R;g=(R.mask>>y)&1
        if self.depth>=R.write_start:
            l=R.base.leaf(self.history)
            # Compute code only if an actual addressed writer accepts.
            A=[]
            while True:
                if l in self.memory:A.append(l)
                if not l:break
                l=R.base.parent[l]
            if A:
                c=self.Q.certified(confidence_box(qbox,g))
                rec=(self.depth,g,c)
                for k in A:
                    D=self.memory[k];D.append(rec);lim=self.depth+1-R.required[k]
                    while len(D)>1 and D[1][0]<=lim:D.popleft()
                    if len(D)>R.required[k]:raise ArithmeticError('actual proved temporal retention width')
        self.depth+=1;self.prev=g;n=R.base.D
        self.history=(self.history+bytes([y]))[-n:]if n else b''

class Online:
    """Exact proper old-law wrapper; joint old/new provider state
    avoids a duplicated ROP history. Source interval scoring below
    uses actual retained group packet and this same causal State.
    """
    def __init__(self,M,resources):
        self.M=M;self.old=M.base.reader(resources)
        if not self.old.exact:self.old.close();raise Refused('actual exact RCP reader needs exact old law')
        self.P=State(M.R,M.Q);self.reset()
    def reset(self):self.old.reset();self.P.reset();self.failed=False
    def check(self):
        if self.failed:raise RuntimeError('actual RCP observer failed; reset/replay')
    def packet(self):
        self.check();B=tuple(a for a,b in self.old.weights())
        l,A,r=self.P.features();s=self.M.correction(l,A)
        q=sum(B[y]for y in range(256)if self.M.mask>>y&1);u=mass(q,r);z=r*s
        return B,u,z
    def law(self):
        B,q,r=self.packet();p=sum(B[y]for y in range(256)if self.M.mask>>y&1);d=1+(r-1)*p
        return tuple(x*(r if self.M.mask>>y&1 else 1)/d for y,x in enumerate(B))
    def greedy(self):
        A=self.law();return min(range(256),key=lambda y:(-A[y],y))
    def observe(self,y):
        self.check();index(y,256)
        try:
            B,q,r=self.packet();p=sum(B[z]for z in range(256)if self.M.mask>>z&1)
            d=1+(r-1)*p;z=B[y]*(r if self.M.mask>>y&1 else 1)/d
            a,b=self.old.observe(y)
            if a!=b or a!=B[y]:raise ArithmeticError('actual exact frozen public law')
            self.P.commit(y,(q,q));return z
        except BaseException:self.failed=True;raise
    def close(self):self.old.close()

def source_rows(R,Q,S,W,records):
    """Actual full ROP-corrected source group mass packet, no extra
    observer/query. S.old_cp==R.wire(), S.group_mass(t,R.mask)
    actual directed q'' (not q before ROP). Yield prebyte causal
    feature, actual source target and q interval; then commit code.
    Ambiguous cell ⇒ explicit refusal; exact old observer fallback.
    N and doc resets verified by caller compiled source provenance.
    """
    if S.old_cp!=R.wire():raise ValueError('actual same frozen ROP corrected packet')
    P=State(R,Q);N=0
    for d,Z in enumerate(S.raw):
        P.reset()
        for i,y in enumerate(Z):
            t=S.O[d]+i;l,A,r=P.features();q=tuple(S.group_mass(t,R.mask));g=(R.mask>>y)&1
            if A is not None:yield t,l,A,g,q
            P.commit(y,q);N+=1
            n=sum(map(len,P.memory.values()))
            if n+len(P.memory)>records:raise Refused('actual public confidence retained records')
            W.charge(1,n+len(P.memory),'actual source public confidence state')
    if N!=S.N:raise ValueError('actual complete corrected source extent')

def moments(rows,scale,W,records):
    """Sparse complete actual public confidence cell moments.
    Fit shared arbitrary readout with training's existing odds bank,
    no extra paired queries or rate grid. Actual unknown feature
    tuples at deployment default neutral. Full code-priced replay."""
    A={}
    for t,l,g,y,q in rows:
        a,b=map(exact,q);v0=min(a*(1-a),b*(1-b));v1=F(1,4)if a<=F(1,2)<=b else max(a*(1-a),b*(1-b))
        def fl(x):return x.numerator//x.denominator
        def ce(x):return ceildiv(x.numerator,x.denominator)
        z=OddsMoments(1,fl((y-b)*scale),ce((y-a)*scale),fl(v0*scale),ce(v1*scale),scale)
        k=(l,g)
        A[k]=z if k not in A else A[k]+z
        if len(A)>records:raise Refused('actual public confidence sparse table moments')
        W.charge(1,len(A),'actual all-use public confidence odds moments')
    return A
def families(A,scale,provider,interface,W,records):
    """Optional complete fixed code dictionary for existing Family
    pooling; dense cross product admitted by actual resource, else
    caller retains sparse dictionary and neutral default table."""
    K=tuple(sorted(set(g for l,g in A)));J=tuple(sorted(set(l for l,g in A)))
    if len(K)*len(J)>records:raise Refused('actual all-context confidence family matrix')
    Z=OddsMoments(0,0,0,0,0,scale);R=[]
    for l in J:
        R.append(Family(l,provider,tuple(A.get((l,g),Z)for g in K),interface))
        W.charge(len(K),len(K)*len(J),'actual public confidence family rows')
    return K,tuple(R)
def score(M,rows,W,bits):
    """Complete actual all-use direct RCP ratio over same frozen ROP
    corrected source packet; decode CP independently before use.
    Mass monotonicity directed for actual positive r. No free code.
    """
    a=b=n=0
    for t,l,g,y,q in rows:
        r=M.correction(l,g);p,h=map(exact,q);u,v=sorted(((r if y else 1)/(1+(r-1)*z)for z in(p,h)))
        a+=ticks(u,bits)[0];b+=ticks(v,bits)[1];n+=1
        W.charge(1,kind='actual complete corrected public confidence score')
    fee=8*(len(M.wire())-len(M.old))*(1<<bits)
    return dict(raw=(a,b),paid=(a-fee,b-fee),fee=fee,calls=n,bits=bits)

@dataclass(frozen=True)
class Atom:
    l:F
    h:F
    stats:tuple # (actual consuming context, directed OddsMoments)
    def __post_init__(self):
        a,b=exact(self.l),exact(self.h)
        if not 0<=a<=b<=1 or len({c for c,x in self.stats})!=len(self.stats)or any(not isinstance(x,OddsMoments)for c,x in self.stats):raise ValueError('actual confidence source atom')
        object.__setattr__(self,'l',a);object.__setattr__(self,'h',b)
def merge_stats(A,B):
    D=dict(A)
    for k,x in B:D[k]=x if k not in D else D[k]+x
    return tuple(D.items())
def observed_atoms(uses,scale,W,records):
    """Uses=(actual physical remote role ID, its neutral confidence
    p1 box, actual consuming context incl other fixed arguments,
    observed target group, actual frozen corrected target q box).
    Multiple uses of one role share its code. This additive segment
    route needs ONE varying confidence argument per emission; coupled
    multiple args use exact general tied-state/factor fallback.
    """
    D={};n=0
    for v,P,c,y,Q in uses:
        l,h=map(exact,P);a,b=map(exact,Q)
        if not 0<=l<=h<=1 or not 0<=a<=b<=1 or y not in(0,1):raise ValueError('actual confidence/source group evidence')
        def fl(x):return x.numerator//x.denominator
        def ce(x):return ceildiv(x.numerator,x.denominator)
        z=OddsMoments(1,fl((y-b)*scale),ce((y-a)*scale),fl(min(a*(1-a),b*(1-b))*scale),
                     ce((F(1,4)if a<=F(1,2)<=b else max(a*(1-a),b*(1-b)))*scale),scale)
        if v not in D:D[v]=[l,h,{}]
        R=D[v];R[0]=max(R[0],l);R[1]=min(R[1],h)
        if R[0]>R[1]:raise ValueError('actual same physical confidence role disagrees')
        B=R[2]
        if c not in B:n+=1
        B[c]=z if c not in B else B[c]+z
        if len(D)+n>records:raise Refused('actual confidence use atoms')
        W.charge(1,len(D)+n,'actual source role-linked confidence counts')
    A=[]
    for l,h,B in sorted(D.values(),key=lambda r:(r[0],r[1])):
        u=Atom(l,h,tuple(B.items()))
        if A and u.l<=A[-1].h:
            v=A[-1];u=Atom(v.l,max(v.h,u.h),merge_stats(v.stats,u.stats));A[-1]=u
        else:A.append(u)
    # Actual sorted interval components. Touching closed support
    # cannot be separately certified by one deterministic cut.
    return tuple(A)

@dataclass(frozen=True)
class Offer:
    data:object # actual complete finite row bank for this cell
    lower:int   # directed source raw gain ticks, all actual cell calls
    bytes:int   # actual inline additive row-field tariff if certified
    def __post_init__(self):
        if type(self.lower)is not int or type(self.bytes)is not int or self.bytes<0:raise ValueError('actual segment score/tariff')

def supervised_frontier(A,fit_cell,W,bits,records,max_payload,max_cells,*,additive=False,rate_cap=None):
    """Data-supervised confidence representation acquisition. Finite
    cell offers from existing odds fitter; exact direct price DP only
    if caller certifies additive tariff across cells and future choices.
    Otherwise same path is explicitly proposals (shared code callback
    necessary; don't exclude nonmonotone sharing alternatives).
    One varying scalar selector per call, no teacher labels at runtime.
    """
    A=tuple(A);n=len(A);out=[];reason=None;completed=0;upper=None
    if bits<2 or max_cells<1 or max_payload<0 or any(not isinstance(x,Atom)for x in A)or any(a.h>=b.l for a,b in zip(A,A[1:])):raise ValueError('actual ordered confidence program atoms')
    if rate_cap is not None:
        # All per-atom/context independent odds, relax shared row
        # code/partition. Valid all-rate upper only caller's actual
        # finite field bound and complete actual offered one-selector
        # family. No global arbitrary control exclusion.
        upper=sum(x.upper(rate_cap,bits)for a in A for c,x in a.stats)
    if not n:return (),dict(complete=True,upper=upper,max_completed=0)
    try:
        # One-cell complete real offer before costly partition search.
        D=()
        for a in A:D=merge_stats(D,a.stats);W.charge(len(a.stats),len(D),'actual pooled confidence source cells')
        q=ScalarClassifier(())
        for x in fit_cell(D,0):
            if not isinstance(x,Offer):raise ValueError('actual cell fit offer')
            if not additive or len(q.wire())+x.bytes<=max_payload:out.append((q,(x.data,),x.lower,len(q.wire())+x.bytes))
        completed=1
        if 2*(n+1)>records:raise Refused('actual confidence segment DP prefixes')
        cut=tuple(separator(a.h,b.l,W)for a,b in zip(A,A[1:]))
        from itertools import chain
        D=[{}for _ in range(n+1)];D[0][0]=(0,(),());live=1
        for k in range(1,min(n,max_cells)+1):
            E=[{}for _ in range(n+1)];new=0
            for j in chain((n,),range(k,n)):
                H={};S=()
                for i in range(j-1,k-2,-1):
                    S=merge_stats(S,A[i].stats);W.charge(len(A[i].stats),live+new+len(S),'actual reverse interval count accumulation')
                    if not D[i]:continue
                    c=None if i==0 else cut[i-1];z=0 if c is None else len(rw(c))
                    for x in fit_cell(S,k-1):
                        if not isinstance(x,Offer):raise ValueError('actual source cell fitter')
                        for f,(l,C,P)in D[i].items():
                            p=f+x.bytes+z
                            if additive and 4+len(u(k))+p>max_payload:continue
                            y=l+x.lower
                            if p not in H or y>H[p][0]:H[p]=(y,C+(()if c is None else(c,)),P+(x.data,))
                            W.charge(1,live+new+len(S)+len(H)*(2*k+1),'actual confidence supervised segment labels')
                # Pareto against actual additive tariff only. Shared
                # dictionaries can make another lower label useful;
                # free code callbacks require general complete search.
                b=None
                for p,(l,C,P)in sorted(H.items()):
                    if not additive or b is None or l>b:E[j][p]=(l,C,P);b=l
                new+=len(E[j])*(2*k+1)
                if live+new>records:raise Refused('actual confidence supervised records')
                if j==n:
                    for p,(l,C,P)in E[j].items():
                        q=ScalarClassifier(C);out.append((q,P,l,4+len(u(k))+p))
                        if sum(len(z[1])+1 for z in out)>records:raise Refused('actual confidence supervised candidates')
                    completed=k
            D=E;live=new
            if not live:break
        complete=True
    except (Refused,MemoryError,RecursionError)as e:
        complete=False;reason=type(e).__name__+': '+str(e)
    return tuple(out),dict(complete=complete and additive,proposal_search_complete=complete,reason=reason,
        max_completed=completed,upper=upper,scope='ordered one-varying-confidence direct finite row offers; shared nonadditive code unresolved')

def profile_rows(profiles,means,corrected,encoders,W,records,*,context=None,stored=None):
    """Generic variable-arity public confidence readout rows from
    actual compatible earlier-role profiles. Per-arg scalar encoders
    or one categorical joint encoder. stored(id) optionally returns
    actual deterministic already stored representative mean box.
    Actual parity aliases cancel within bundle; full joint projection
    preserves cross-argument alias dependence. Exact cells only;
    ambiguous scores need separate certified search/fallback.
    """
    import numpy as np
    from broad_remote_acquire import argument_distribution,hard_signature
    P=tuple(profiles);S=means.scale
    if not P or means.identity!=corrected.identity or S!=corrected.scale:raise ValueError('actual same confidence/source provenance')
    Q=P[0].query
    if any(p.identity!=corrected.identity or not np.array_equal(p.query,Q)for p in P):raise ValueError('actual matched source provider')
    joint=isinstance(encoders,Quantizer)
    if joint:
        if not encoders.tag or encoders.K!=(1<<len(P)):raise ValueError('actual joint confidence carrier')
    else:
        encoders=tuple(encoders)
        if len(encoders)!=len(P)or any(not isinstance(q,(Quantizer,ScalarClassifier))or q.K!=2 or not q.tag for q in encoders):raise ValueError('actual per-argument codebook interface')
    class M:
        scale=S
        def grid(self,i):
            return means.grid(i)if stored is None else (*stored(i),True)
    U=M()
    for j,t in enumerate(Q):
        i=int(t)
        if any(int(p.head[j])<0 for p in P):continue
        n=sum(p.count(j)for p in P)
        if n+len(P)>records:raise Refused('actual variable-arity confidence argument records')
        B=tuple(p.bundle(j,n)for p in P)
        if any(not b or max(b)>=i for b in B):raise ArithmeticError('actual causal stored confidence')
        if joint:
            K=encoders.K
            if n+K>records:raise Refused('actual joint public confidence carrier records')
            A=[(F(0),F(0))]*K
            for z,l,h in argument_distribution(B,U,W,records-K-n):A[z]=(F(l,S),F(h,S))
            codes=(encoders.certified(A),)
        else:
            codes=[]
            for b,q in zip(B,encoders):
                ids=set()
                for v in b:
                    if v in ids:ids.remove(v)
                    else:ids.add(v)
                a,h=S,S
                for v in ids:
                    l,u,_=U.grid(v);a,h=product((a,h),(l,u));a//=S;h=ceildiv(h,S)
                codes.append(q.certified(((F(S+a,2*S),F(S+h,2*S)),(F(S-h,2*S),F(S-a,2*S)))))
            codes=tuple(codes)
        # Complete actual hard tuple can be included in matched
        # controls; current target NOT part of the code signature.
        hard=hard_signature(B,corrected.group)
        l=corrected.context(i)[0]if context is None else context(i)
        q=tuple(F(x,S)for x in corrected.box(i))
        yield i,l,(hard,*codes),corrected.group(i),q
        W.charge(1+n+len(P),kind='actual variable-arity public confidence features')

class CorrectedView:
    """Sparse feature adapter for any VERIFIED current proper source
    group packet (BOP, ROP or later same-mask nested correction).
    Actual public source identity matches Unguarded packed profiles;
    no extra old query. The source owns/protects its packet views.
    """
    def __init__(self,S,raw,leaf,O,mask,bits,warmup=1):
        from broad_remote_acquire import check_offsets
        if type(bits)is not int or not 2<=bits<=62:raise ValueError('actual source confidence grid')
        self.S=S;self.raw=raw;self.leaf=leaf;self.O=check_offsets(raw,O);self.scale=1<<bits
        if S.N!=len(raw)or tuple(S.O)!=self.O or len(leaf)!=len(raw)or warmup<0 or not callable(getattr(S,'group_mass',None)):
            raise ValueError('actual corrected confidence source extent')
        # Exact old source provenance is supplied by S; require the
        # same raw object for its packed public tape when available.
        r=getattr(getattr(S,'tape',None),'raw',None)
        if r is not None and r is not raw:raise ValueError('actual corrected public tape identity')
        self.mask=mask;self.warmup=warmup;self.identity=(id(raw),id(leaf),self.O)
    def group(self,i):
        if not 0<=i<len(self.raw):raise IndexError(i)
        return self.mask>>self.raw[i]&1
    def context(self,i):
        from bisect import bisect_right
        if not 0<=i<len(self.raw):raise IndexError(i)
        d=bisect_right(self.O,i)-1;p=i-self.O[d]
        return int(self.leaf[i]),self.group(i-1)if p else -1,p>=self.warmup
    def box(self,i):
        a,b=map(exact,self.S.group_mass(i,self.mask));S=self.scale
        if not 0<=a<=b<=1:raise ValueError('actual corrected source group box')
        return a.numerator*S//a.denominator,ceildiv(b.numerator*S,b.denominator)
    def grid(self,i):
        from broad_remote_acquire import mean_grid
        return (*mean_grid(self.box(i),self.group(i),self.scale),True)

