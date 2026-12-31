"""Exact partial decision-function ratio and care-preserving scope
elimination. Inclusion-minimal after completed one-pass deletion in
declared local care; not minimum-cardinality/actual global care."""
from fractions import Fraction as F
from latent_capture_factor import cap,Refused
class Partial:
    def __init__(self,A,L):
        self.A=A;self.L=L;self.N=[];self.I={};self.M={};self.D={};self.R={};self.undef=self.intern((A.n,None))
    def intern(self,k):
        j=self.I.get(k)
        if j is not None:return j
        if self.L.partial_cap is not None and len(self.N)>=self.L.partial_cap:raise Refused("local partial decision node cap")
        j=len(self.N);self.N.append(k);self.I[k]=j;self.L.partial_nodes+=1;self.L.peak_partial_nodes=max(self.L.peak_partial_nodes,len(self.N));return j
    def head(self,i):return self.N[i][0]
    def const(self,x):return self.intern((self.A.n,x))
    def node(self,g,C):
        C=tuple(C)
        if all(v==C[0]for v in C):return C[0]
        return self.intern((g,C))
    def collect(self,J,Z,allowed=None):
        A=self.A;L=self.L;start=J,Z;todo=[(start,None)]
        while todo:
            k,C=todo.pop()
            if k in self.R:L.ratio_hits+=1;continue
            if L.rcap is not None and L.ratio_pairs>=L.rcap:raise Refused("local ratio pair cap")
            j,z=k
            if C is not None:
                g=min(A.head(j),A.head(z));v=self.node(g,tuple(self.undef if x is None else self.R[x]for x in C))
            elif z==A.zero:L.offcare_zero+=1;v=self.undef
            elif A.head(j)==A.head(z)==A.n:
                p,q=A.N[j][1],A.N[z][1]
                if not q:L.offcare_zero+=1;v=self.undef
                elif p>q:L.offcare_clipped+=1;v=self.undef
                else:v=self.const(p/q)
            else:
                g=min(A.head(j),A.head(z));U=A.N[j][1]if A.head(j)==g else(j,)*A.D[g];V=A.N[z][1]if A.head(z)==g else(z,)*A.D[g]
                C=tuple((u,v)if allowed is None or i in allowed[g]else None for i,(u,v)in enumerate(zip(U,V)));todo.append((k,C));todo.extend((x,None)for x in reversed(tuple(dict.fromkeys(C)))if x is not None and x not in self.R);continue
            self.R[k]=v;L.ratio_pairs+=1
        return self.R[start]
    def spend(self):
        L=self.L
        if L.scope_cap is not None and L.scope_pairs>=L.scope_cap:raise Refused("local care compatibility probe cap")
        L.scope_pairs+=1
    def merge(self,a,b):
        """Partial union; -1 is exact incompatible overlap."""
        if a==b:return a
        if a==self.undef:return b
        if b==self.undef:return a
        k=min(a,b),max(a,b)
        if k in self.M:return self.M[k]
        self.spend();g=min(self.head(a),self.head(b));A=self.A
        if g==A.n:v=-1
        else:
            U=self.N[a][1]if self.head(a)==g else(a,)*A.D[g];V=self.N[b][1]if self.head(b)==g else(b,)*A.D[g];C=[]
            for x,y in zip(U,V):
                z=self.merge(x,y)
                if z<0:v=-1;break
                C.append(z)
            else:v=self.node(g,C)
        self.M[k]=v;return v
    def remove(self,r,g):
        k=r,g
        if k in self.D:return self.D[k]
        h=self.head(r)
        if h>g:return r
        self.spend()
        if h==g:
            v=self.undef
            for q in self.N[r][1]:
                v=self.merge(v,q)
                if v<0:break
        else:
            C=[]
            for q in self.N[r][1]:
                v=self.remove(q,g)
                if v<0:break
                C.append(v)
            else:v=self.node(h,C)
        self.D[k]=v;return v
    def reachable(self,r):
        V=set();todo=[r]
        while todo:
            i=todo.pop()
            if i in V:continue
            V.add(i);g,C=self.N[i]
            if g<self.A.n:todo.extend(C)
        return tuple(sorted(V))
    def scope(self,r):return tuple(sorted({self.head(i)for i in self.reachable(r)if self.head(i)<self.A.n}))
    def fill(self,r):
        A=self.A;D={}
        for i in self.reachable(r):
            g,C=self.N[i]
            if g==A.n:v=None if C is None else A.const(C)
            else:
                H=tuple(D[j]for j in C);live=tuple(j for j in H if j is not None)
                v=None if not live else A.node(g,tuple(min(live)if j is None else j for j in H))
            D[i]=v
        return A.one if D[r]is None else D[r]
    def solve(self,r,minimize):
        start=self.scope(r);removed=[];blocked=[];reason=None
        if minimize and self.undef in self.reachable(r):
            # Larger domain first: one deletion reduces potential local
            # table volume by that actual factor cardinality. No claim
            # global cardinality minimum; exact greedy irredundancy.
            for g in sorted(start,key=lambda j:(-self.A.D[j],j)):
                if g not in self.scope(r):continue
                try:q=self.remove(r,g)
                except (Refused,RecursionError)as e:reason=str(e);break
                if q<0:blocked.append(g)
                else:r=q;removed.append(g)
        v=self.fill(r);scope=tuple(sorted({self.A.head(i)for i in self.A.reachable((v,))if self.A.head(i)<self.A.n}))
        return v,dict(partial_scope=start,completed_scope=scope,removed=tuple(removed),blocked=tuple(blocked),reason=reason,
            inclusion_minimal=reason is None and(minimize or self.undef not in self.reachable(r)))
