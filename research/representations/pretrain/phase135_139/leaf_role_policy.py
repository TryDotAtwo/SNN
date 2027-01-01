"""Portable RLL/BRC causal policy indexed by old FNG dictionary.
No literal suffix re-encoding. Actual old base CP identity mandatory.
Decode to the exact ordinary longest-suffix matcher; optional native
leaf ancestor lookup has identical semantics on all byte histories.
"""
from collections import defaultdict
from causal_native_package import u,blob,Reader as Code,finish,index
from role_old_law import old_definition
from frozen_context_native import ExactFrozen
from latent_role_program import Selector,read_flag
import role_operator_library as RLL

def base_bank(B):
    if isinstance(B,ExactFrozen):return B
    d=old_definition(B)if type(B)is bytes else B
    return ExactFrozen(d.base_cp)

def pack(A,w):
    if type(w)is not int or w<0:raise ValueError("actual bitpack width")
    out=bytearray();v=s=0
    for a in A:
        if type(a)is not int or a<0 or a.bit_length()>w:raise ValueError("actual bitpacked integer")
        v|=a<<s;s+=w
        while s>=8:out.append(v&255);v>>=8;s-=8
    if s:out.append(v)
    return bytes(out)
def unpack(R,n,w):
    if min(n,w)<0:raise ValueError("actual bitpacked field geometry")
    A=R.raw((n*w+7)//8);j=v=s=0;out=[];mask=(1<<w)-1
    for _ in range(n):
        while s<w:v|=A[j]<<s;s+=8;j+=1
        out.append(v&mask);v>>=w;s-=w
    if v:raise ValueError("actual zero bitpack padding")
    return tuple(out)
def deltas(A):
    z=0;out=[]
    for a in A:
        if a<z:raise ValueError("actual increasing sparse index")
        out.append(u(a-z));z=a+1
    return b"".join(out)
def read_deltas(R,n):
    z=0;out=[]
    for _ in range(n):
        a=z+R.uint();out.append(a);z=a+1
    return tuple(out)

def selectors_wire(A):return u(len(A))+b"".join(q.wire()for q in A)
def selectors_read(R):return tuple(Selector.read(R)for _ in range(R.uint()))
def binding_dictionary(A):
    """Actual shared selector tuple bank vs direct binding blobs.
    A sorted by exact canonical binding_wire."""
    p=b"\0"+u(len(A))+b"".join(blob(RLL.binding_wire(b))for b in A)
    K=tuple(sorted(set(selectors_wire(b.selectors)for b in A if b is not None)));I={w:i for i,w in enumerate(K)}
    q=b"\1"+u(len(A))+u(len(K))+b"".join(K)+b"".join(b"\0"if b is None else b"\1"+u(b.program)+u(I[selectors_wire(b.selectors)])for b in A)
    return min((p,q),key=lambda x:(len(x),x))
def read_binding_dictionary(R):
    t=R.raw(1)[0];n=R.uint()
    if t==0:
        A=[]
        for _ in range(n):
            Q=Code(R.blob());b=RLL.binding_read(Q);finish(Q,RLL.binding_wire(b));A.append(b)
    elif t==1:
        K=tuple(selectors_read(R)for _ in range(R.uint()));A=[]
        for _ in range(n):
            A.append(RLL.Binding(R.uint(),K[index(R.uint(),len(K))])if read_flag(R)else None)
    else:raise ValueError("actual old-leaf binding dictionary")
    A=tuple(A);W=tuple(map(RLL.binding_wire,A))
    if not A or W!=tuple(sorted(set(W))):raise ValueError("actual sorted unique policy binding bank")
    return A

def ref_codec(A,n):
    p=b"\0"+b"".join(map(u,A));q=b"\1"+pack(A,(n-1).bit_length())
    return min((p,q),key=lambda x:(len(x),x))
def read_refs(R,n,k):
    t=R.raw(1)[0]
    if t==0:A=tuple(R.uint()for _ in range(n))
    elif t==1:A=unpack(R,n,(k-1).bit_length())
    else:raise ValueError("actual binding reference layout")
    if any(not 0<=x<k for x in A):raise ValueError("actual policy binding reference")
    return A

class Tree:
    def __init__(self,B):
        P=tuple(B.parent);n=len(B.contexts)+1
        if len(P)!=n or P[0]!=0 or any(not 0<=P[i]<i for i in range(1,n)):raise ValueError("actual old FNG suffix parent tree")
        C=[[]for _ in P]
        for i in range(1,n):C[P[i]].append(i)
        self.P=P;self.C=tuple(map(tuple,C));self.n=n;pos=[0]*n
        for A in self.C:
            for j,v in enumerate(A):pos[v]=j
        self.pos=tuple(pos)
    @classmethod
    def of(cls,B):
        T=getattr(B,"_leaf_policy_tree",None)
        if T is None:T=cls(B);B._leaf_policy_tree=T
        return T
    def closure(self,S):
        W=set(S)
        for v in S:
            j=self.P[v]
            while j and j not in W:W.add(j);j=self.P[j]
        W.add(0);return W
    def encode(self,S,W=None):
        # O(actual selected paths + actual encoded bitmaps).
        W=self.closure(S)if W is None else W;G=defaultdict(list)
        for v in W:
            if v:G[self.P[v]].append(self.pos[v])
        out=bytearray();order=[];Q=[0]
        while Q:
            x=Q.pop();f=int(x in S);A=self.C[x];N=len(A);D=tuple(sorted(G.get(x,())))
            if f:order.append(x)
            p=bytes((f,))+u(len(D))+deltas(D);opts=[p]
            if len(D)==N:opts.append(bytes((4+f,)))
            if not D:opts.append(bytes((6+f,)))
            # A dense branch can only pay if actual packed bytes
            # no larger than best current representation; same tag
            # lexicographic tie still matters (including empty N=0).
            if 1+(N+7)//8<=min(map(len,opts)):
                K=set(D);opts.append(bytes((2+f,))+pack((int(i in K)for i in range(N)),1))
            z=min(opts,key=lambda w:(len(w),w));out+=z;Q.extend(A[i]for i in reversed(D))
        return bytes(out),tuple(order)
    def decode(self,R):
        A=[];Q=[0]
        while Q:
            x=Q.pop();t=R.raw(1)[0];f=t&1;mode=t//2;C=self.C[x];N=len(C)
            if f:A.append(x)
            if mode==0:D=read_deltas(R,R.uint())
            elif mode==1:D=tuple(i for i,v in enumerate(unpack(R,N,1))if v)
            elif mode==2:D=tuple(range(N))
            elif mode==3:D=()
            else:raise ValueError("actual pruned ancestor branch")
            if any(j>=N for j in D):raise ValueError("actual tree child reference")
            Q.extend(C[i]for i in reversed(D))
        return tuple(A)

class LeafPolicy(RLL.SuffixPolicy):
    """Actual old FNG dictionary IDs; no terminal/BOS override.
    Any non-dictionary literal remains ordinary SuffixPolicy.
    Same semantic public suffix choosing, even if no leaf port.
    """
    def __init__(self,base,default=None,rows=()):
        B=base_bank(base);T=Tree.of(B);A=tuple(sorted((tuple(x)for x in rows),key=lambda x:x[0]))
        if default is not None and not isinstance(default,RLL.Binding)or len({i for i,b in A})!=len(A)or any(type(i)is not int or not 1<=i<T.n or not B.contexts[i-1]or b is not None and not isinstance(b,RLL.Binding)for i,b in A):raise ValueError("actual nonempty old dictionary policy suffix IDs")
        # Exact semantic redundancy removal under actual ancestor tree.
        D={};inherited={0:default}
        for i,b in A:
            j=T.P[i]
            while j not in inherited and j not in D:j=T.P[j]
            x=D[j]if j in D else inherited[j]
            if b!=x:D[i]=b
            else:inherited[i]=x
        A=tuple(D.items())
        super().__init__(default,tuple((B.contexts[i-1],b)for i,b in A),())
        object.__setattr__(self,"leaf_base_cp",B.cp);object.__setattr__(self,"leaf_rows",A);object.__setattr__(self,"tree",T)
        object.__setattr__(self,"leaf_map",D)
    @classmethod
    def from_suffix(cls,base,p):
        if not isinstance(p,RLL.SuffixPolicy)or p.terminal_rules:return None
        B=base_bank(base)
        if any(w not in B.ids for w,b in p.rules):return None
        return cls(B,p.default,tuple((B.ids[w],b)for w,b in p.rules))
    def choose_leaf(self,i):
        index(i,self.tree.n)
        while i:
            if i in self.leaf_map:return self.leaf_map[i]
            i=self.tree.P[i]
        return self.default
    def compiled_leaves(self):
        A=[self.default]
        for i in range(1,self.tree.n):A.append(self.leaf_map.get(i,A[self.tree.P[i]]))
        return tuple(A)
    def wire(self):
        D=dict(self.leaf_rows);A=tuple(sorted(set((self.default,*D.values())),key=RLL.binding_wire));I={b:i for i,b in enumerate(A)}
        # Explicit byte-level representative prices, no presumed log code.
        h=binding_dictionary(A)+u(I[self.default]);S=tuple(D)
        def ref(O):return ref_codec(tuple(I[D[i]]for i in O),len(A))
        a=b"\0"+h+u(len(S))+deltas(S)+ref(S)
        b=b"\1"+h+u(len(S))+pack(S,(self.tree.n-1).bit_length())+ref(S)
        best=min((a,b),key=lambda w:(len(w),w));W=self.tree.closure(set(S))
        # Every active tree node costs >=1 actual byte, and reference
        # codec length is order-invariant. Tag2 loses equal-size ties.
        if 1+len(h)+len(W)+len(ref(S))>=len(best):return best
        tree,O=self.tree.encode(set(S),W);c=b"\2"+h+tree+ref(O)
        return min((best,c),key=lambda w:(len(w),w))
    @classmethod
    def read(cls,w,base):
        B=base_bank(base);T=Tree.of(B);R=Code(w);t=R.raw(1)[0];A=read_binding_dictionary(R);d=A[index(R.uint(),len(A))]
        if t==0:S=read_deltas(R,R.uint())
        elif t==1:S=unpack(R,R.uint(),(T.n-1).bit_length())
        elif t==2:S=T.decode(R)
        else:raise ValueError("actual leaf policy physical layout")
        J=read_refs(R,len(S),len(A));X=cls(B,d,tuple((i,A[j])for i,j in zip(S,J)));finish(R,X.wire());return X

def choose_policy(base,p):
    """Exact fallback: retain original literal SuffixPolicy unless
    old-dictionary code, including actual policy tag, is smaller.
    """
    q=LeafPolicy.from_suffix(base,p)
    if q is None:return p
    return min((p,q),key=lambda x:(len(RLL.policy_wire(x)),RLL.policy_wire(x)))

