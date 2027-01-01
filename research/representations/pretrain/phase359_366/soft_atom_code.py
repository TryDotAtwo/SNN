"""Exact conditional lossless-code segmentation factors of observed captures.

Physical tokens: 00 + canonical blob(nonempty literal), 01 + canonical
ULEB physical atom ID, 02 explicit END. Typed atoms are actual completed
source dictionary bytes, in owner physical order; no target-derived atom.
Every segmentation path weight is 256**(-actual descriptor bytes).
END is common to all paths for a fixed raw capture. Prefix-free complete
code => legitimate positive conditional code law, not semantic labels or
a normalized raw generative model without the actual outer construction.

Integer dyadic gauge: c bytes per raw byte bounds all actual edge costs;
F[i] and B[i] multiply exact masses by 256**(ci),256**(c(n-i)).
Each edge becomes nonnegative integer LEFT SHIFT. Literal length ULEB
buckets permit exact sliding geometric convolution O(n log_128 n),
with exact integer subtraction (not interval cancellation); direct all
literal edges is same-law fallback. All atom matches retained; AC reusable
or actual direct bytes.find / owner complete source incidence. No raw IO.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from causal_native_package import u,blob,Reader

class Int:
    """Named integer operations plus exact operand/temporary limb cap.
    Big-integer physical work and actual process AS/watchdog separate."""
    def __init__(self,L):self.L=L;self.peak_bits=0
    def admit(self,b):
        if self.L.bits is not None and b>self.L.bits:raise Refused("actual exact code-parse integer limb cap")
    def record(self,x):
        if x<0:raise ArithmeticError("negative positive code factor")
        b=x.bit_length();self.admit(b);self.peak_bits=max(self.peak_bits,b);return x
    def sh(self,x,k):
        self.L.charge()
        if type(k)is not int or k<0:raise ValueError("actual nonnegative descriptor gauge shift")
        if not x:return 0
        self.admit(x.bit_length()+k);return self.record(x<<k)
    def add(self,x,y):
        self.L.charge()
        if not x:return y
        if not y:return x
        self.admit(max(x.bit_length(),y.bit_length())+1);return self.record(x+y)
    def sub(self,x,y):
        self.L.charge()
        if y>x:raise ArithmeticError("exact literal window removal exceeds sum")
        return self.record(x-y)
    def mul(self,x,y):
        self.L.charge()
        if not x or not y:return 0
        if x==1:return y
        if y==1:return x
        self.admit(x.bit_length()+y.bit_length());return self.record(x*y)
    def ratio(self,x,y):
        if y<=0:raise ValueError("actual positive observed code partition")
        self.record(x);self.record(y);self.L.charge();return F(x,y)

def literal(w):
    if type(w)is not bytes or not w:raise ValueError("actual nonempty raw literal block")
    return b"\x00"+blob(w)

def atom(j):
    if type(j)is not int or j<0:raise ValueError("actual physical atom index")
    return b"\x01"+u(j)

END=b"\x02"

class AC:
    """Exact typed Aho–Corasick; terminal output links rather than
    copying suffix output lists. No omitted overlapping matches."""
    def __init__(self,bank,ids):
        self.bank=bank;L=bank.L;self.H=Arena(L);self.D=[];self.F=[];self.O=[];self.J=[];self.valid=False
        def fresh():
            self.H.add(4);j=len(self.D);self.D.append({});self.F.append(0);self.O.append([]);self.J.append(-1);return j
        try:
            fresh()
            for j in ids:
                a=bank.atoms[j][1];p=0
                for y in a:
                    L.charge();q=self.D[p].get(y)
                    if q is None:q=fresh();self.H.add(2);self.D[p][y]=q
                    p=q
                self.H.add(1);self.O[p].append(j)
            Q=deque();R=Arena(L)
            try:
                for v in self.D[0].values():R.add(1);Q.append(v)
                while Q:
                    p=Q.popleft();R.drop(1);L.charge()
                    f=self.F[p];self.J[p]=f if self.O[f]else self.J[f]
                    for y,q in self.D[p].items():
                        f=self.F[p]
                        while f and y not in self.D[f]:f=self.F[f];L.charge()
                        self.F[q]=self.D[f].get(y,0);R.add(1);Q.append(q);L.charge()
            finally:R.close()
            self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.D.clear();self.F.clear();self.O.clear();self.J.clear();self.H.close()
    def find(self,w):
        if not self.valid:raise ValueError("actual live typed atom matcher")
        p=0;L=self.bank.L
        for i,y in enumerate(w):
            while p and y not in self.D[p]:p=self.F[p];L.charge()
            p=self.D[p].get(y,0);q=p;L.charge()
            while q>=0:
                for j in self.O[q]:
                    L.charge();yield j,i+1-len(self.bank.atoms[j][1])
                q=self.J[q]

class Bank:
    """Actual ordered physical atom dictionary from already observed
    source. Duplicate typed bytes at different physical IDs remain
    distinct code paths (not silently quotient probabilities)."""
    def __init__(self,atoms,L,source_token,*,owner_certified=False):
        if owner_certified is not True or source_token is None:raise ValueError("actual already-observed source atom bank")
        self.L=L;self.source_token=source_token;self.H=Arena(L);self.tries={};self.valid=False;self.atoms=[];self.by={};self.cost=[]
        try:
            for ns,w in atoms:
                if type(w)is not bytes or not w:raise ValueError("actual nonempty typed source atom")
                hash(ns);i=len(self.atoms);self.H.add(4+len(w));L.charge(1+len(w));self.atoms.append((ns,w));self.cost.append(1+len(u(i)))
                if ns not in self.by:self.H.add(2);self.by[ns]=[]
                self.H.add(1);self.by[ns].append(i)
            self.atoms=tuple(self.atoms);self.cost=tuple(self.cost);self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False
        for T in self.tries.values():T.close()
        self.tries.clear();self.atoms=();self.cost=();self.by.clear();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def read(self,code,ns):
        """Canonical complete descriptor decoder; explicit END, no
        zero-length blocks, same typed physical ID; exact raw result."""
        if not self.valid or type(code)is not bytes:raise ValueError("actual live typed descriptor bank")
        R=Reader(code);W=[];L=self.L;H=Arena(L)
        try:
            while True:
                L.charge();k=R.raw(1)
                if k==END:
                    if R.i!=len(R.z):raise ValueError("trailing complete descriptor bytes")
                    return b"".join(W)
                a=R.i
                if k==b"\x00":
                    w=R.blob()
                    if not w or R.z[a:R.i]!=blob(w):raise ValueError("actual canonical nonempty literal code")
                elif k==b"\x01":
                    j=R.uint()
                    if not 0<=j<len(self.atoms)or self.atoms[j][0]!=ns or R.z[a:R.i]!=u(j):raise ValueError("actual canonical same-type atom code")
                    w=self.atoms[j][1]
                else:raise ValueError("actual descriptor token tag")
                H.add(1+len(w));W.append(w);L.charge(len(w))
        finally:H.close()
    def matches(self,w,ns,*,route="auto"):
        if not self.valid or type(w)is not bytes or route not in("auto","direct","ac"):raise ValueError("actual typed observed capture/matcher route")
        ids=self.by.get(ns,());L=self.L;T=self.tries.get(ns)
        if not ids:return
        if route!="direct"and T is None:
            # Compare actual named naive comparison upper to one-time
            # trie build + linear scan (output visits common). This is
            # a route offer, not physical time optimality claim.
            build=sum(1+len(self.atoms[j][1])for j in ids)
            direct=sum(max(0,len(w)-len(self.atoms[j][1])+1)*len(self.atoms[j][1])for j in ids)
            if route=="ac"or build+2*len(w)<direct:
                try:
                    T=AC(self,ids);self.H.add(1);self.tries[ns]=T
                except (Refused,MemoryError):
                    if T is not None:T.close();T=None
                    if route=="ac":raise
        if route!="direct"and T is not None:
            yield from T.find(w);return
        for j in ids:
            a=self.atoms[j][1];n=len(w)-len(a)+1
            if n<=0:continue
            L.charge(n*len(a));i=w.find(a)
            while i>=0:
                L.charge();yield j,i;i=w.find(a,i+1)

@dataclass(frozen=True)
class Occurrence:
    slot:object # actual raw capture physical identity
    atom:int
    start:int
    end:int
    id:int # actual chart local occurrence ordinal, NOT atom ID
    shift:int

class Chart:
    """Exact observed-slot posterior. Source owner can supply complete
    precomputed (physical atom ID,start offset) incidence; otherwise
    exact matcher. Chart retains raw owner reference, not a new copy.
    Conditional posterior is available only after actual w observed.
    """
    def __init__(self,bank,slot,ns,w,*,occurrences=None,owner_complete=False,match_route="auto",literal_route="auto"):
        if not isinstance(bank,Bank)or not bank.valid or slot is None or type(w)is not bytes or literal_route not in("auto","window","direct")or occurrences is not None and owner_complete is not True:raise ValueError("actual complete observed code capture")
        self.bank=bank;self.slot=slot;self.ns=ns;self.raw=w;self.L=bank.L;self.I=Int(self.L);self.H=Arena(self.L);self.valid=False;self.edges=();self.literal_route=literal_route;n=len(w);self.n=n
        H0=Arena(self.L)
        try:
            A=bank.matches(w,ns,route=match_route)if occurrences is None else occurrences
            Q=[];seen=set();c=3
            for j,i in A:
                if type(j)is not int or not 0<=j<len(bank.atoms)or type(i)is not int:raise ValueError("actual atom occurrence descriptor")
                t,a=bank.atoms[j];e=i+len(a)
                if t!=ns or not 0<=i<e<=n or not w.startswith(a,i)or (j,i)in seen:raise ValueError("actual complete unique matching atom incidence")
                H0.add(5);seen.add((j,i));Q.append((i,e,j));c=max(c,(bank.cost[j]+len(a)-1)//len(a));self.L.charge(1+len(a))
            self.c=c;Q.sort();self.L.charge(len(Q)*max(1,len(Q).bit_length()));self.H.add(2*(n+1)+9*len(Q))
            self.start=[[]for _ in range(n+1)];self.end=[[]for _ in range(n+1)]
            E=[]
            for k,(a,b,j)in enumerate(Q):
                x=Occurrence(slot,j,a,b,k,8*(c*(b-a)-bank.cost[j]));E.append(x);self.start[a].append(x);self.end[b].append(x)
            self.edges=tuple(E);Q.clear();seen.clear();E.clear();H0.close();self.H.add(2*(n+1))
            self.F=self._dp(0,n);self.R=self._dp(0,n,reverse=True);self.Z=self.F[-1]
            if self.Z<=0 or self.R[-1]!=self.Z:raise ArithmeticError("actual positive code partition forward/backward agreement")
            self.valid=True
        except BaseException:self.close();raise
        finally:H0.close()
    def close(self):
        self.valid=False;self.edges=();self.start=self.end=[];self.F=self.R=[];self.raw=b"";self.H.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def check(self):
        if not self.valid or not self.bank.valid:raise ValueError("actual live complete code chart")
    def _buckets(self,n):
        a=1;k=1
        while a<=n:
            b=min(n,128*a-1);yield a,b,k;a*=128;k+=1
    def _literal_shift(self,d):
        return 8*((self.c-1)*d-1-len(u(d)))
    def _dp(self,a,b,*,reverse=False,feature=None,base=None,exclude=None,route=None):
        """Local prefix gauge for interval [a,b], optionally one
        marked integer feature. Inside marks use stored local base
        prefix. Atom edges must stay inside the actual interval."""
        n=b-a;L=self.L;I=self.I;H=Arena(L);buckets=tuple(self._buckets(n));mode=self.literal_route if route is None else route
        if mode=="auto":mode="window"if 6*n*len(buckets)<n*(n+1)else"direct"
        if (feature is None)!=(base is None):raise ValueError("actual marked feature and same base prefix")
        try:
            H.add(n+1+5*len(buckets));F0=[0]*(n+1);F0[0]=1 if feature is None else 0;W=[0]*len(buckets);r=8*(self.c-1)
            for p in range(1,n+1):
                z=0
                if mode=="direct":
                    for d in range(1,p+1):z=I.add(z,I.sh(F0[p-d],self._literal_shift(d)))
                else:
                    for k,(lo,hi,m)in enumerate(buckets):
                        q=I.sh(W[k],r)
                        if p>=lo:q=I.add(q,F0[p-lo])
                        if p>hi:q=I.sub(q,I.sh(F0[p-hi-1],r*(hi+1-lo)))
                        W[k]=q;z=I.add(z,I.sh(q,r*lo-8*(1+m)))
                pos=b-p if reverse else a+p
                for e in (self.start[pos]if reverse else self.end[pos]):
                    if e.start<a or e.end>b or exclude is not None and e.atom in exclude:continue
                    j=b-e.end if reverse else e.start-a;v=F0[j]
                    if feature is not None:
                        h=feature.get(e.id,0)
                        if h:v=I.add(v,I.mul(base[j],h))
                    z=I.add(z,I.sh(v,e.shift))
                F0[p]=z;L.charge()
            return F0
        except Refused:
            # Literal window intermediate may require one wider exact
            # integer than direct positive sum; only this alternative
            # preserves same law. Work/deadline full cap still applies.
            if mode=="window"and self.literal_route=="auto"and route is None:
                F0=W=None;H.close();return self._dp(a,b,reverse=reverse,feature=feature,base=base,exclude=exclude,route="direct")
            raise
        finally:H.close()
    def mass(self):
        """Unnormalized complete prefix-free code-description mass
        for this observed raw word. END weight exactly 1/256."""
        self.check();return self.I.ratio(self.Z,self.I.sh(1,8*(self.c*self.n+1)))
    def _edge(self,e):
        i=e.id if isinstance(e,Occurrence)else e
        if type(i)is not int or not 0<=i<len(self.edges)or isinstance(e,Occurrence)and self.edges[i]!=e:raise ValueError("actual same-slot physical occurrence")
        return self.edges[i]
    def backward(self,i):return self.R[self.n-i]
    def numerator(self,e):
        self.check();e=self._edge(e);return self.I.sh(self.I.mul(self.F[e.start],self.backward(e.end)),e.shift)
    def marginal(self,e):return self.I.ratio(self.numerator(e),self.Z)
    def occurrence_marginals(self):
        self.check()
        for e in self.edges:yield e,self.marginal(e)
    def counts(self):
        """Expected occurrence COUNTS by physical atom ID, not
        probability of any occurrence or canonical parse selection."""
        self.check();D={};H=Arena(self.L)
        try:
            for e in self.edges:
                if e.atom not in D:H.add(2);D[e.atom]=0
                D[e.atom]=self.I.add(D[e.atom],self.numerator(e))
            return {a:self.I.ratio(x,self.Z)for a,x in D.items()}
        finally:H.close()
    def gap(self,a,b):
        self.check()
        if type(a)is not int or type(b)is not int or not 0<=a<=b<=self.n:raise ValueError("actual ordered code gap")
        if a==b:return 1
        if a==0:return self.F[b]
        if b==self.n:return self.backward(a)
        H=Arena(self.L)
        try:H.add(b-a+1);return self._dp(a,b)[-1]
        finally:H.close()
    def joint(self,occurrences,*,distinct=False):
        """Arbitrary same-path product of physical occurrence
        indicators. Repeated actual edge aliases idempotent unless
        caller requires distinct occurrences. Overlaps impossible."""
        self.check();D={};H=Arena(self.L)
        try:
            for q in occurrences:
                e=self._edge(q);self.L.charge()
                if e.id in D:
                    if distinct:return F(0)
                else:H.add(2);D[e.id]=e
            E=tuple(sorted(D.values(),key=lambda e:(e.start,e.end,e.id)))
            if not E:return F(1)
            I=self.I;z=self.F[E[0].start];p=E[0].start
            for e in E:
                if e.start<p:return F(0)
                z=I.mul(z,self.gap(p,e.start));z=I.sh(z,e.shift);p=e.end
            return I.ratio(I.mul(z,self.backward(p)),self.Z)
        finally:H.close()
    def pair_counts(self,a,b,*,distinct=False):
        """Exact E[N_a N_b] via one feature inside/outside, including
        same occurrence diagonal unless distinct (factorial for a=b).
        O(n log_128 n + actual atom matches) integer operations per
        fixed a; no pairwise segmentation or occurrence enumeration."""
        self.check();H=Arena(self.L);I=self.I
        try:
            g={e.id:1 for e in self.edges if e.atom==a};Q=tuple(e for e in self.edges if e.atom==b);H.add(len(g)+len(Q)+2*(self.n+1))
            if not g or not Q:return F(0)
            P=self._dp(0,self.n,feature=g,base=self.F);S=self._dp(0,self.n,reverse=True,feature=g,base=self.R);z=0
            for e in Q:
                x=I.add(I.mul(P[e.start],self.backward(e.end)),I.mul(self.F[e.start],S[self.n-e.end]))
                if not distinct and e.id in g:x=I.add(x,I.mul(self.F[e.start],self.backward(e.end)))
                z=I.add(z,I.sh(x,e.shift))
            return I.ratio(z,self.Z)
        finally:H.close()
    def presence(self,a):
        """Optional exact probability at least one occurrence.
        Ordinary expected counts are a different declared statistic."""
        self.check();H=Arena(self.L)
        try:
            H.add(self.n+1);z=self._dp(0,self.n,exclude=frozenset((a,)))[-1];return self.I.ratio(self.I.sub(self.Z,z),self.Z)
        finally:H.close()
    def receipt(self):
        self.check();return dict(raw_bytes=self.n,atom_occurrences=len(self.edges),gauge_bytes_per_raw=self.c,partition_numerator_bits=self.Z.bit_length(),peak_integer_bits=self.I.peak_bits,named=self.L.receipt(),literal_route=self.literal_route,scope="exact observed conditional code-path posterior, no semantic identity truth")

