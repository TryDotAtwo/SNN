"""Directed TARGET-ONLY local next-symbol ratio ledger of actual
role-adaptive grammar vs SAME old PPM+geometric field law.
Fresh per-symbol mixture can use this ledger; not a field gate.
All latent paths producing prefix retained incl strict literal/atom
cursors. Positive unnormalized relative frontier, exact decimal
power gauge, no uncertain posterior normalization. After actual
complete field only: canonical adaptive update. No source data.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from decimal import Decimal as D,localcontext,ROUND_FLOOR,ROUND_CEILING
from hashlib import sha256
from struct import pack,pack_into
from predictive_state_operations import Refused
from role_capture_ppm import Adaptive,captures

STOP=(3,)

class Tickets:
    """Integer subtree ticket cache over actual global/local count
    maps and stable trie node identities. Cache updates from actual
    touched count deltas AFTER complete field; ephemeral source-copy
    rows separately. Sparse projection if actual logical budget
    admits; direct exact subtree traversal general fallback.
    """
    def __init__(self,M,W):
        self.M=M;self.W=W;self.P={};self.E={};self.named=0;self.ename=0;self.routes=Counter();self.limit=0;self.extra=0
        self.known={id(x):x for x in (M.global_atoms,*M.atoms)}
    def trim(self,limit):
        self.limit=max(0,limit);self.E.clear();self.ename=0
        while self.named>self.limit and self.P:
            k=max(self.P,key=lambda k:len(self.P[k]));self.named-=2*len(self.P[k]);del self.P[k];self.routes['evicted']+=1
    def prepare(self,C,T,kind):
        if not C:return {}
        k=id(C);A=self.P if kind==0 and self.known.get(k)is C else self.E
        if k in A:return A[k]
        if A is self.E and k in self.known and self.known[k]is C:raise ArithmeticError('actual role count map identity')
        # A persistent projection may be dropped as capacity shrinks;
        # no changed law. Separate zero/absent cache means direct.
        visits=sum(1+len(w)for w in C);upper=2*min(visits,len(T.A))
        if self.named+self.ename+upper>self.limit or visits>max(0,self.W.cap-self.W.n):
            self.routes['direct']+=1;return None
        self.W.charge(visits,self.extra+self.named+self.ename+upper,'actual role prefix subtree projection')
        D0={}
        for w,n in C.items():
            p=0;D0[p]=D0.get(p,0)+n
            for y in w:p=T.A[p][y];D0[p]=D0.get(p,0)+n
        A[k]=D0
        if A is self.P:self.named+=2*len(D0)
        else:self.ename+=2*len(D0)
        self.routes['projected']+=1
        return D0
    def field(self,A,limit,extra):
        self.trim(limit);self.extra=extra
        U={}
        for r,L in A.A.items():
            U[r,0,'g']=self.prepare(L.global_atoms,A.trie,0)
            U[r,0,'a']=self.prepare(L.atoms,A.trie,0)if L.acoef else {}
            U[r,1,'d']=self.prepare(L.donors,A.copy_trie,1)if L.dcoef else {}
        return U
    def touched(self,C):
        # Actual count maps potentially updated by the owner update.
        # Only cached persistent maps need a delta journal.
        D={k:{}for k in self.P}
        M=self.M
        for r,ns,w,a,b in C:
            k=id(M.global_atoms)
            if k in D and w not in D[k]:D[k][w]=M.global_atoms.get(w,0)
            if M.policy.atom is not None:
                i=M._id(M.policy.atom,r);A=M.atoms[i];k=id(A)
                if k in D and w not in D[k]:D[k][w]=A.get(w,0)
        return D
    def sync(self,D,limit,extra):
        self.trim(limit);self.extra=extra;T=self.M.trie
        for k,A in D.items():
            if k not in self.P:continue
            C=self.known[k];P=self.P[k];B=[(w,C.get(w,0)-n)for w,n in A.items()if C.get(w,0)!=n]
            if any(n<0 for w,n in B):raise ArithmeticError('actual monotone adaptive capture count')
            visits=sum(1+len(w)for w,n in B)
            if self.named+2*visits>self.limit or visits>max(0,self.W.cap-self.W.n):
                self.named-=2*len(P);del self.P[k];self.routes['evicted']+=1;continue
            self.W.charge(visits,self.extra+self.named+2*visits,'actual incremental role prefix subtree delta')
            old=len(P)
            for w,n in B:
                p=0;P[p]=P.get(p,0)+n
                for y in w:p=T.A[p][y];P[p]=P.get(p,0)+n
            self.named+=2*(len(P)-old);self.routes['updated']+=1
    def count(self,C,T,P,node,strict,extra):
        if not C:return 0
        w=T.terminal[node];term=0 if w is None else C.get(w,0)
        if P is not None:return P.get(node,0)-term if strict else P.get(node,0)
        z=0;S=list(T.A[node].values())if strict else [node]
        while S:
            if self.named+self.ename+extra+len(S)>self.limit:raise Refused('actual direct role trie subtree records')
            self.W.charge(1,self.extra+self.named+self.ename+extra+len(S),'actual exact direct role trie subtree')
            i=S.pop();w=T.terminal[i]
            if w is not None:z+=C.get(w,0)
            S.extend(T.A[i].values())
        return z

class Prefix:
    """Field-local structural gates and exact weighted trie support.
    Gate 0 block start; positive delimiter cursor returns to it.
    Ready types: raw reserve continue, literal cursor, atom
    coefficient (strict subtree mass external), actual STOP.
    """
    def __init__(self,A,T,W,records,extra=0):
        self.A=A;self.T=T;self.W=W;self.cap=records;self.extra=extra;self.gates=[None];self.starts=[];ends=[]
        for op in A.ops:
            self.starts.append(len(self.gates))
            for x in op:self.gates.append((x,len(self.gates)+1))
            ends.append(len(self.gates)-1)
        self.end=len(self.gates);self.gates.append(None)
        for i in ends:self.gates[i]=(self.gates[i][0],self.end)
        self.geom=3*len(self.gates)+len(self.starts)+len(A.DW)+9*len(A.A)
        if self.geom>records:raise Refused('actual role prefix epsilon geometry')
        self.I=T.field(A,records-self.geom,extra+self.geom)
        # Projection may leave no room for real frontier; exact
        # eviction/direct fallback during actual ready allocation.
        self.fixed=self.geom
        self.peak=0;self.mc={};self.mn=0
    def cache_records(self):return self.T.named+self.T.ename+self.mn
    def evict(self,need):
        # Afield index references are removed consistently. On
        # actual capacity pressure use exact direct subtree route.
        while self.fixed+self.cache_records()+need>self.cap:
            if self.mc:self.mc.clear();self.mn=0;self.T.routes['evicted_mass']+=1;continue
            A=self.T.P;B=self.T.E
            choices=[(len(v),0,k,v)for k,v in A.items()]+[(len(v),1,k,v)for k,v in B.items()]
            if not choices:raise Refused('actual directed role prefix frontier records')
            n,t,k,v=max(choices,key=lambda x:x[:3])
            for z,P in tuple(self.I.items()):
                if P is v:self.I[z]=None
            if t:del B[k];self.T.ename-=2*n
            else:del A[k];self.T.named-=2*n
            self.T.routes['evicted_frontier']+=1
    def check(self,n,need,kind):
        self.evict(need);z=self.fixed+self.cache_records()+need;self.peak=max(self.peak,z)
        self.W.charge(n,self.extra+z,kind)
    def mass(self,r,t,node,strict,need):
        k=r,t,node,strict
        if k in self.mc:return self.mc[k]
        z=self._mass(r,t,node,strict,need+self.mn)
        cost=8
        if self.fixed+self.cache_records()+need+cost<=self.cap:
            self.mc[k]=z;self.mn+=cost
        return z
    def _mass(self,r,t,node,strict,need):
        A=self.A;L=A.A[r];T=A.trie if t==0 else A.copy_trie
        I=self.I;W=self.T
        if strict is None:
            w=T.terminal[node]
            if w is None:return F(0)
            if t==0:return L.gcoef*L.global_atoms.get(w,0)+L.acoef*L.atoms.get(w,0)
            return L.dcoef*L.donors.get(w,0)
        if t==0:
            a=W.count(L.global_atoms,T,I[r,0,'g'],node,strict,need)
            b=W.count(L.atoms,T,I[r,0,'a'],node,strict,need)if L.acoef else 0
            return L.gcoef*a+L.acoef*b
        return L.dcoef*W.count(L.donors,T,I[r,1,'d'],node,strict,need)

class Closure:
    def __init__(self,P,old=0):
        self.P=P;self.V={};self.E={};self.old=old;self.named=0
    def add(self,D,k,a):
        if not a:return
        if a<0 or not a.is_finite():raise ArithmeticError('actual nonnegative finite directed prefix weight')
        if k not in D:
            self.named+=1+len(k);self.P.check(1,self.old+self.named,'actual role prefix new frontier cell');D[k]=a
        else:
            self.P.check(1,self.old+self.named,'actual role prefix shared frontier cell');D[k]+=a
    def q(self,x):
        x=F(x);return D(x.numerator)/D(x.denominator)
    def gate(self,g,a):self.add(self.E,(g,),a)
    def raw(self,g,r,a):
        if a:
            h=self.P.A.A[r].hazard
            self.gate(g,a*self.q(h));self.add(self.V,(0,g,r),a*self.q(1-h))
    def lit(self,g,w,i,a):
        if not a:return
        if i==len(w):self.gate(g,a)
        else:self.add(self.V,(1,g,w,i),a)
    def atom(self,g,r,t,node,a):
        if not a:return
        z=self.P.mass(r,t,node,None,self.old+self.named)
        if z:self.gate(g,a*self.q(z))
        z=self.P.mass(r,t,node,True,self.old+self.named)
        if z:self.add(self.V,(2,g,r,t,node),a)
    def close(self):
        P=self.P;A=P.A
        for i in range(len(P.gates)):
            P.check(1,self.old+self.named,'actual acyclic role prefix gate')
            a=self.E.get((i,),D(0))
            if not a:continue
            if i==0:
                for g,p in zip(P.starts,A.T):self.gate(g,a*self.q(p))
            elif i==P.end:
                self.add(self.V,STOP,a*self.q(A.K[0]))
                for w,p in zip(A.DW,A.K[1:]):self.lit(0,w,0,a*self.q(p))
            else:
                x,g=P.gates[i]
                if type(x)is bytes:self.lit(g,x,0,a)
                else:
                    L=A.A[x];self.raw(g,x,a*self.q(L.reserve));self.atom(g,x,0,0,a)
                    if L.dcoef:self.atom(g,x,1,0,a)
        return self.V

def records(V):return sum(1+len(k)for k in V)

def gauge(P,V,g):
    # Exact common power-of-ten rescale of already directed
    # coefficients; reconstruct true bound via separate integer
    # exponent. No uncertain normalization or likelihood division.
    if not V:raise Refused('actual empty directed role prefix frontier')
    k=max(v.adjusted()for v in V.values())
    if k:
        for x in V:V[x]=V[x].scaleb(-k)
        g+=k
    z=D(0);nv=records(V)
    for x,v in V.items():
        if x[0]==2:
            _,d,r,t,i=x;q=P.mass(r,t,i,True,nv);v*=D(q.numerator)/D(q.denominator)
        z+=v
    if not z.is_finite()or z<=0:raise Refused('actual positive directed role prefix mass')
    return (z,g),g

def online_pass(P,w,PL,PU,prec,lower):
    with localcontext()as c:
        c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999
        C=Closure(P);C.gate(0,D(1));V=C.close();del C;_,g=gauge(P,V,0);A=[(D(1),0)] # exact proper initial prefix
        for i,y in enumerate(w):
            old=records(V);C=Closure(P,old);iv=PL[i+1]/PU[i]if lower else PU[i+1]/PL[i]
            for key,a in V.items():
                P.check(1,old+C.named,'actual directed role target ready transition')
                t=key[0]
                if t==0:
                    _,d,r=key;L=P.A.A[r]
                    z=(D(L.byte_escape)+D(L.byte_counts.get(y,0))*iv)/D(L.byte_total)
                    C.raw(d,r,a*z)
                elif t==1:
                    _,d,s,k=key
                    if s[k]==y:C.lit(d,s,k+1,a*iv)
                elif t==2:
                    _,d,r,t0,n=key;T=P.A.trie if t0==0 else P.A.copy_trie;q=T.A[n].get(y)
                    if q is not None:C.atom(d,r,t0,q,a*iv)
            V=C.close();del C;z,g=gauge(P,V,g);A.append(z)
        s=V.get(STOP,D(0))
        if not s.is_finite()or s<=0:raise Refused('actual positive complete role field STOP')
        return tuple(A),(s,g)

def chart_geometry(A,n):
    return (n+1)*(2+sum(len(t)+1 for t in A.ops))+sum(len(t)for t in A.ops)
def chart_pass(P,w,PL,PU,prec,lower):
    """Exact offline positive prefix survival factorization.
    At cut i, BEFORE same-position epsilon transitions, the arriving
    block/stage/raw-reserve masses are disjoint latent path frontiers.
    Add strict pending forced literal/atom branches launched before i.
    Every such branch has total conditional future mass1. No double
    count of completed atoms/anchors or reserve launches at this cut.
    All forced prefix effects use actual trie/cursor matches.
    """
    A=P.A;n=len(w);g=chart_geometry(A,n);P.check(g,g,'actual role prefix chart geometry')
    with localcontext()as c:
        c.prec=prec;c.rounding=ROUND_FLOOR if lower else ROUND_CEILING;c.Emin=-999999999;c.Emax=999999999;zero=D(0);one=D(1)
        def q(x):x=F(x);return D(x.numerator)/D(x.denominator)
        def inv(i,j):return one if i==j else PL[j]/PU[i]if lower else PU[j]/PL[i]
        B=[zero]*(n+1);pending=[zero]*(n+1);B[0]=one;S=[]
        for t in A.ops:S.append((t,[[zero]*(n+1)for _ in range(len(t)+1)],[zero]*len(t)))
        T=tuple(map(q,A.T));K=tuple(map(q,A.K));R={r:(q(L.hazard),q(1-L.hazard),q(L.reserve),L)for r,L in A.A.items()};out=[];stop=zero
        def literal(i,a,w0,V):
            if not a:return
            if not w0:V[i]+=a;return
            j=i
            while j<n and j-i<len(w0)and w[j]==w0[j-i]:
                j+=1;P.check(1,g,'actual positive literal prefix survival')
                v=a*inv(i,j)
                if j-i==len(w0):V[j]+=v
                else:pending[j]+=v
        def atoms(i,a,r,t,V):
            if not a:return
            D0=A.trie if t==0 else A.copy_trie;j=i;k=0
            while True:
                P.check(1,g,'actual positive atom prefix survival')
                p=P.mass(r,t,k,None,g);z=P.mass(r,t,k,True,g)
                if p:V[j]+=a*q(p)*inv(i,j)
                if j>i and z:pending[j]+=a*q(z)*inv(i,j)
                if j==n or not z:break
                k=D0.A[k].get(w[j])
                if k is None:break
                j+=1
        for i in range(n+1):
            v=B[i]+pending[i]
            iv=inv(i-1,i)if i else one
            # Carry only from PREVIOUS observed symbol. Before any
            # epsilon event at current cut, these ready states are
            # disjoint complete-prefix path masses.
            for t,V,C in S:
                for h,r in enumerate(t):
                    if type(r)is not bytes:
                        stop0,cont,res,L=R[r]
                        if i:C[h]*=cont*(D(L.byte_escape)+D(L.byte_counts.get(w[i-1],0))*iv)/D(L.byte_total)
                        v+=C[h]
                for row in V:v+=row[i]
            if not i:v=one # exact proper BOS mass
            if not v.is_finite()or v<=0:raise Refused('actual positive directed chart prefix mass')
            out.append((v,0));end=zero
            for k,(t,V,C)in enumerate(S):
                V[0][i]+=B[i]*T[k]
                for h,r in enumerate(t):
                    a=V[h][i]
                    if type(r)is bytes:literal(i,a,r,V[h+1])
                    else:
                        z,cont,res,L=R[r];C[h]+=a*res;V[h+1][i]+=C[h]*z
                        if a:
                            atoms(i,a,r,0,V[h+1])
                            if L.dcoef:atoms(i,a,r,1,V[h+1])
                end+=V[-1][i]
            if i==n:stop=end*K[0]
            elif end:
                for p,a in zip(K[1:],A.DW):literal(i,end*p,a,B)
        if not stop.is_finite()or stop<=0:raise Refused('actual positive directed chart STOP mass')
        return tuple(out),(stop,0)

def one_pass(P,w,PL,PU,prec,lower):
    # Actual complete chart capacity: avoids per-symbol ready hash
    # frontier when fixed finite grammar/source extent fits. If
    # not, streaming projective cursor with exact common gauge.
    g=chart_geometry(P.A,len(w))
    if P.fixed+g<=P.cap:
        P.T.routes['chart_pass']+=1
        return chart_pass(P,w,PL,PU,prec,lower)
    P.T.routes['cursor_pass']+=1
    return online_pass(P,w,PL,PU,prec,lower)

def scaled(x):
    a,b=x;z=F(a)
    return z*10**b if b>=0 else z/10**(-b)
def ratio(a,b):
    p,e=a;q,f=b;z=F(p)/F(q);d=e-f
    return z*10**d if d>=0 else z/10**(-d)

def endpoint(x,upper):
    # Canonical normalized 64-bit mantissa dyadic endpoint of
    # exact positive rational x, floor or ceil outward.
    x=F(x);n,d=x.numerator,x.denominator
    if n<=0:raise ValueError('actual positive R32 ratio')
    k=n.bit_length()-d.bit_length()
    if (n<d<<k if k>=0 else n<<(-k)<d):k-=1
    e=k-63
    a,b=(n,d<<e)if e>=0 else(n<<(-e),d);m,r=divmod(a,b)
    if upper and r:m+=1
    if m==1<<64:m=1<<63;e+=1
    if not 1<<63<=m<1<<64 or not -(1<<63)<=e<(1<<63):raise Refused('actual R32 role ratio endpoint extent')
    return m,e
def r32(lo,hi):
    if not 0<lo<=hi:raise ArithmeticError('actual positive directed role target ratio')
    return (*endpoint(lo,False),*endpoint(hi,True))

def prefix_fields(P,gcp,W,records,sink=None):
    """Chronological packed RLI1 target ratio rows for ALL raw
    bytes AND actual STOP, from same owner verified PBI1. sink
    optional private streaming writer(bytes); incomplete output
    MUST NOT be used as a full source ledger. No old observer pass.
    Return (packet or None, whole-field ratio parity list, receipt).
    """
    M=Adaptive.read(gcp);T=Tickets(M,W);events=P.N+2*len(P.fields);head=b'RLI1'+pack('<Q',events)
    if sink is None:
        hold=4*events
        if hold>records:raise Refused('actual retained RLI1 record extent; use private streaming sink')
        out=bytearray(head)
    else:hold=0;out=None;sink(head)
    H=sha256(head);Q=[];n=0;commits=0;reason=None;peak=0;target_events=0
    try:
        for j,w,PL,PU,length in P:
            base=M.state_records()+hold+4*len(Q)+8*(len(w)+1)
            if base>records:raise Refused('actual retained local role ratio state')
            A=M.snapshot(j,W=W,records=records-base);base+=A.named;T.trim(records-base)
            F0=Prefix(A,T,W,records-base,base)
            lo,ls=one_pass(F0,w,PL,PU,P.prec,True);hi,hs=one_pass(F0,w,PL,PU,P.prec,False)
            peak=max(peak,base+F0.peak)
            a,b=P.lengths[j];B=bytearray(32*(len(w)+1));k=0
            for i in range(len(w)):
                l=ratio(lo[i+1],hi[i])*F(a+b,b);h=ratio(hi[i+1],lo[i])*F(a+b,b)
                pack_into('<QqQq',B,k,*r32(l,h));k+=32
            l=ratio(ls,hi[-1])*F(a+b,a);h=ratio(hs,lo[-1])*F(a+b,a);pack_into('<QqQq',B,k,*r32(l,h))
            # Whole field actual likelihood parity from same STOP
            # frontier; no extra all-placement source DP.
            fq=scaled(ls)*length,scaled(hs)*length
            if not 0<fq[0]<=fq[1]:raise ArithmeticError('actual whole-field parity interval')
            Q.append(fq)
            H.update(B)
            if sink is not None:sink(bytes(B))
            else:out.extend(B)
            target_events+=len(w)+1;n+=1
            C=tuple(captures(M.G,w,j));delta=T.touched(C);del F0,A,lo,hi,B
            T.trim(records-hold-4*len(Q)-M.state_records());journal=sum(2+len(w)for A in delta.values()for w in A)
            # Cache is optional; preserve actual model state under
            # capacity rather than refuse solely because of cache.
            budget=records-hold-4*len(Q);growth=sum(7+8*len(v)for r,ns,v,a,b in C)+M.donor_forecast(j)[0]
            if M.state_records()+growth+T.named+journal>budget:T.P.clear();T.named=0;delta={};journal=0;T.routes['evicted_update']+=1
            M.update(w,j,C,W,budget-T.named-journal);commits+=1
            if commits<2*len(P.fields):
                try:T.sync(delta,budget-M.state_records(),hold+4*len(Q)+M.state_records())
                except (Refused,MemoryError):T.P.clear();T.E.clear();T.named=T.ename=0;T.routes['optional_cache_refused']+=1
    except (Refused,MemoryError)as e:reason=str(e)
    complete=commits==n==2*len(P.fields)and target_events==events
    receipt=dict(binding=P.binding,grammar_cp_sha256=sha256(gcp).hexdigest(),fields=n,committed_fields=commits,events=target_events,expected_events=events,
        complete=complete,reason=reason,RLI1_sha256=H.hexdigest(),packet_bytes=12+32*target_events,peak_named=peak,ticket_cache_routes=dict(T.routes),
        final_named_adaptive=M.state_records(),scope='actual local role grammar target G/B directed ratios, complete raw bytes and STOP, same causal old PPM; no answer/test')
    return bytes(out)if out is not None and complete else None,tuple(Q),receipt

