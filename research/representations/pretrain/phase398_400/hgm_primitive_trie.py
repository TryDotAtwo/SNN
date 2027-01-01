"""Exact primitive weighted suffix languages for dynamic donor rows.

Finite positive integer word count measures, not approximate hidden
vectors. Divide all leaf ticket counts by their gcd; recursively intern
the exact primitive weighted suffix map. Equal primitive classes share
across raw prefixes, typed rows and historical launches. Distinct row
root scales preserve actual unnormalized counts.

Strict nonempty continuation has a separate primitive class after the
terminal ticket is emitted, so atom ready states need only (consumer,
strict class ID) and a positive coefficient. Persistent path-copy or
bulk changed-prefix update; old live class IDs never mutate. Canonical
compaction/wire only at actual no-live-atom boundary. General raw trie
reference remains exact fallback if optional representation refused.
"""
from dataclasses import dataclass
from math import gcd
from collections import Counter
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from causal_native_package import Reader,u,finish

def _nat(x):return type(x)is int and x>=0
def _limb(x):return max(1,(x.bit_length()+63)//64)
def _guard(L,x):
    if not _nat(x):raise ValueError("actual nonnegative integer ticket")
    if L.bits is not None and x.bit_length()>L.bits:raise Refused("actual primitive ticket limb cap")
    return x

@dataclass(frozen=True)
class Full:
    terminal:int
    total:int
    strict:int
    strict_scale:int # full child scales = strict_scale * strict edge scales

@dataclass(frozen=True)
class Strict:
    edges:tuple # (byte, child Full ID, primitive child scale)
    total:int

ZERO=(0,0)
class Pool:
    def __init__(self,L):
        self.L=L;self.H=Arena(L);self.valid=True;self.full=[];self.strict=[]
        self.fi={};self.si={};self.stats=Counter();self.generation=0;self.leases=0
        try:
            self.H.add(16);self.full.append(Full(0,0,0,0));self.strict.append(Strict((),0))
            self.fi[0,0,0]=0;self.si[()]=0
        except BaseException:self.close();raise
    def check(self):
        if not self.valid:raise ValueError("actual live immutable primitive class arena")
    def close(self):
        if self.leases:raise ValueError("actual live primitive cursor lease")
        self.valid=False;self.full.clear();self.strict.clear();self.fi.clear();self.si.clear();self.H.close()
    def pin(self):
        self.check();q=Lease(self);self.leases+=1;return q
    def _mul(self,a,b):
        L=self.L;L.charge()
        # Pre-guard only guaranteed-too-wide product; then exact
        # result check. Counts are positive integers, no rounding.
        if a and b and L.bits is not None and a.bit_length()+b.bit_length()-1>L.bits:
            raise Refused("actual primitive integer product extent")
        return _guard(L,a*b)
    def _add(self,a,b):self.L.charge();return _guard(self.L,a+b)
    def _handle(self,h):
        if type(h)is not tuple or len(h)!=2 or not _nat(h[0])or h[0]>=len(self.full)or not _nat(h[1])or bool(h[0])!=bool(h[1]):
            raise ValueError("actual full primitive root handle")
        _guard(self.L,h[1]);return h
    def mass(self,h):
        i,k=self._handle(h);return self._mul(k,self.full[i].total)
    def _strict(self,E):
        if not E:return 0,0
        L=self.L;g=0
        for b,c,n in E:L.charge();g=gcd(g,n)
        K=tuple((b,c,n//g)for b,c,n in E);j=self.si.get(K)
        if j is None:
            z=0
            for b,c,n in K:z=self._add(z,self._mul(n,self.full[c].total))
            self.H.add(5+_limb(z)+sum(3+_limb(n)for b,c,n in K))
            j=len(self.strict);self.strict.append(Strict(K,z));self.si[K]=j
        return j,g
    def _intern(self,t,E):
        """Construct actual unnormalized full subtree. Child scales
        multiply their exact primitive word measures. Transactional
        wrapper owns append rollback on any refusal.
        """
        L=self.L;_guard(L,t);E=tuple(E);g=t;p=-1
        for b,c,n in E:
            L.charge()
            if type(b)is not int or not p<b<256 or not _nat(c)or not 0<c<len(self.full)or not _nat(n)or not n:
                raise ValueError("actual sorted distinct positive weighted trie children")
            _guard(L,n);g=gcd(g,n);p=b
        if not g:return ZERO
        a=t//g;K=tuple((b,c,n//g)for b,c,n in E);s,k=self._strict(K);key=a,s,k;j=self.fi.get(key)
        if j is not None:return j,g
        z=self._add(a,self._mul(k,self.strict[s].total))
        self.H.add(8+_limb(a)+_limb(z)+_limb(k))
        j=len(self.full);self.full.append(Full(a,z,s,k));self.fi[key]=j
        return j,g
    def _mark(self):return len(self.full),len(self.strict),self.H.n
    def _rollback(self,mark):
        a,b,n=mark
        while len(self.full)>a:
            X=self.full.pop();self.fi.pop((X.terminal,X.strict,X.strict_scale),None)
        while len(self.strict)>b:
            X=self.strict.pop();self.si.pop(X.edges,None)
        self.H.drop(self.H.n-n)
    def _child(self,h,b):
        i,k=self._handle(h);X=self.full[i];E=self.strict[X.strict].edges;lo=0;hi=len(E)
        while lo<hi:
            self.L.charge();m=(lo+hi)//2
            if E[m][0]<b:lo=m+1
            else:hi=m
        if lo<len(E) and E[lo][0]==b:
            _,j,n=E[lo];return j,self._mul(self._mul(k,X.strict_scale),n)
        return ZERO
    def add_many(self,root,words):
        """One positive batch, touches each actually changed prefix
        once. Build raw delta path trie; merge by topological reverse
        order with current actual root; untouched subtrees reused.
        Old handles remain valid even after successful update.
        """
        self.check();self._handle(root);L=self.L;mark=self._mark();H=Arena(L);D=[];T=[]
        try:
            H.add(3);D.append({});T.append(0)
            for w,n in words:
                if type(w)is not bytes or not _nat(n)or not n:raise ValueError("actual positive raw word count")
                _guard(L,n);i=0
                for b in w:
                    L.charge();j=D[i].get(b)
                    if j is None:
                        H.add(5);j=len(D);D.append({});T.append(0);D[i][b]=j
                    i=j
                T[i]=self._add(T[i],n)
            if len(D)==1 and not T[0]:return root
            H.add(4*len(D));O=[None]*len(D);O[0]=root;R=[None]*len(D)
            for i,C in enumerate(D):
                L.charge()
                for b,j in C.items():O[j]=self._child(O[i],b)
            for i in reversed(range(len(D))):
                L.charge();v,k=O[i];X=self.full[v];E=self.strict[X.strict].edges;C=D[i];V={}
                U=Arena(L)
                try:
                    U.add(3*(len(E)+len(C)));q=self._mul(k,X.strict_scale)
                    for b,c,n in E:
                        L.charge();V[b]=(c,self._mul(q,n))
                    for b,j in C.items():V[b]=R[j]
                    t=self._add(self._mul(k,X.terminal),T[i])
                    L.charge(len(V)*max(1,len(V).bit_length()))
                    R[i]=self._intern(t,tuple((b,c,n)for b,(c,n)in sorted(V.items())))
                finally:U.close()
            self.stats["batches"]+=1;self.stats["changed_prefixes"]+=len(D)
            return R[0]
        except BaseException:
            try:self._rollback(mark)
            except BaseException:self.valid=False
            raise
        finally:H.close()
    def add(self,root,w,count=1):return self.add_many(root,((w,count),))
    def landing(self,h):
        """Actual terminal integer tickets and primitive strict
        residual scale, BEFORE coefficient/hazard multiplication."""
        self.check();i,k=self._handle(h);X=self.full[i]
        return self._mul(k,X.terminal),X.strict,self._mul(k,X.strict_scale)
    def step(self,s,b):
        """Strict class emits byte b and becomes an unnormalized
        full handle. This is a deterministic count transport, NOT
        a renormalized match row."""
        self.check()
        if not _nat(s)or s>=len(self.strict)or type(b)is not int or not 0<=b<256:
            raise ValueError("actual strict primitive byte transition")
        E=self.strict[s].edges;lo=0;hi=len(E)
        while lo<hi:
            self.L.charge();m=(lo+hi)//2
            if E[m][0]<b:lo=m+1
            else:hi=m
        if lo<len(E)and E[lo][0]==b:
            _,i,k=E[lo];return i,k
        return ZERO
    def next(self,s):
        self.check()
        if not _nat(s)or s>=len(self.strict):raise ValueError("actual strict continuation class")
        for b,i,k in self.strict[s].edges:
            self.L.charge();yield b,(i,k),self._mul(k,self.full[i].total)
    def words(self,root):
        """Complete exact expansion of a weighted row, caller-owned
        raw output. Shared suffix class can occur at multiple prefixes;
        each actual raw spelling is emitted exactly once."""
        self.check();self._handle(root);L=self.L;H=Arena(L);stack=[];w=bytearray()
        def push(h):
            H.add(4);i,k=h;X=self.full[i];stack.append([i,k,0,False])
        try:
            if root==ZERO:return
            push(root)
            while stack:
                i,k,p,done=stack[-1];X=self.full[i];E=self.strict[X.strict].edges;L.charge()
                if not done:
                    stack[-1][3]=True
                    if X.terminal:
                        H.add(len(w))
                        try:yield bytes(w),self._mul(k,X.terminal)
                        finally:H.drop(len(w))
                elif p<len(E):
                    b,c,n=E[p];stack[-1][2]+=1;H.add(1);w.append(b);push((c,self._mul(self._mul(k,X.strict_scale),n)))
                else:
                    stack.pop();H.drop(4)
                    if stack:w.pop();H.drop(1)
        finally:H.close()
    def _order(self,roots,H):
        """Deterministic root order, byte-order DFS children before
        parents. Canonical class IDs independent of insertion/history."""
        self.check();L=self.L;V={0:0};R=[];S=[]
        for h in roots:
            i,k=self._handle(h)
            if i in V:continue
            H.add(2);S.append((i,0))
            while S:
                i,p=S[-1];L.charge();X=self.full[i];E=self.strict[X.strict].edges
                if i in V:S.pop();H.drop(2);continue
                if p<len(E):
                    S[-1]=(i,p+1);v=E[p][1]
                    if v not in V:H.add(2);S.append((v,0))
                else:
                    H.add(3);R.append(i);V[i]=len(R);S.pop();H.drop(2)
        return tuple(R),V
    def copy_live(self,roots,*,owner_certified=False):
        """Complete new arena offer. Old remains live on refusal;
        caller remaps every actual row handle after all cursor leases
        end. No destructive reindex of live frontier."""
        if owner_certified is not True or self.leases:raise ValueError("actual completed field class boundary")
        roots=tuple(roots);H=Arena(self.L);N=None
        try:
            H.add(2*len(roots));R,V=self._order(roots,H);N=Pool(self.L)
            for i in R:
                X=self.full[i];E=self.strict[X.strict].edges;j,k=N._intern(X.terminal,tuple((b,V[c],self._mul(X.strict_scale,s))for b,c,s in E))
                if j!=V[i]or k!=1:raise ArithmeticError("actual primitive class canonicalization")
            Q=tuple((V[i],k)for i,k in roots);S=N;N=None;return S,Q
        finally:
            if N is not None:N.close()
            H.close()
    def wire(self,roots,*,owner_certified=False):
        """Standalone exact current-row arena candidate; external row
        keys/schema and old PPM state belong to caller once. Only
        ACTUAL current reachable full classes serialized; strict
        classes/totals derived and no historical launch IDs."""
        if owner_certified is not True or self.leases:raise ValueError("actual completed class boundary")
        roots=tuple(roots);H=Arena(self.L)
        try:
            H.add(2*len(roots));R,V=self._order(roots,H);O=[b"PCT1",u(len(R))]
            for i in R:
                X=self.full[i];E=self.strict[X.strict].edges;z=u(X.terminal)+u(len(E))+b"".join(bytes((b,))+u(V[c])+u(self._mul(X.strict_scale,k))for b,c,k in E)
                H.add(len(z));O.append(z)
            z=u(len(roots))+b"".join(u(V[i])+u(k)for i,k in roots);H.add(len(z));O.append(z)
            H.add(2*sum(map(len,O)));return b"".join(O)
        finally:H.close()
    @classmethod
    def read(cls,L,w,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual checkpoint row order owner")
        R=Reader(w);P=cls(L);H=Arena(L)
        try:
            if R.raw(4)!=b"PCT1":raise ValueError("actual exact primitive count trie state")
            for j in range(1,R.uint()+1):
                t=R.uint();m=R.uint()
                if m>256:raise ValueError("actual trie byte alphabet")
                H.add(3*m);E=[]
                try:
                    for _ in range(m):
                        b=R.raw(1)[0];i=R.uint();k=R.uint()
                        if not 0<i<j:raise ValueError("actual prior full class reference")
                        E.append((b,i,k))
                    i,k=P._intern(t,tuple(E))
                    if i!=j or k!=1:raise ValueError("actual distinct canonical primitive class")
                finally:H.drop(3*m)
            Q=[]
            for _ in range(R.uint()):
                H.add(2);h=(R.uint(),R.uint());P._handle(h);Q.append(h)
            Q=tuple(Q);finish(R,P.wire(Q,owner_certified=True));return P,Q
        except BaseException:P.close();raise
        finally:H.close()
    def receipt(self):
        self.check();return dict(self.stats,full_classes=len(self.full),strict_classes=len(self.strict),
            full_edges=sum(len(self.strict[x.strict].edges)for x in self.full),strict_edges=sum(len(x.edges)for x in self.strict),
            named_class_cells=self.H.n,scope="actual exact primitive proportional finite residual languages")

class Lease:
    def __init__(self,P):self.P=P;self.live=True
    def close(self):
        if self.live:self.live=False;self.P.leases-=1
    def __enter__(self):
        if not self.live:raise ValueError("actual live atom class arena")
        return self
    def __exit__(self,*_):self.close()

