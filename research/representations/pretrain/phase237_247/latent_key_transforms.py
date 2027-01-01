"""Source-born structural latent key transforms, beyond literal equality.

Actual query-compatible donor hyperedges determine linked inverse
constraints over raw feature values. Reuse existing learned pure
operations, all actual common substrings via suffix-automaton
intersection, and source trie partition cuts (different role values
can map to the same class). These are finite source-born proposals,
not exhaustive arbitrary transducers. Exact all-use count panel and
full physical CP decide; general finite classifier map remains fallback.
"""
from collections import defaultdict,Counter
from itertools import product
from learned_span_operations import Operation,Expr,Position,Machine,Row,Transition
from span_binding_acquire import Occurrence,position_offers
from latent_join_keys import materialize_many
from latent_rule_provenance import Arena
from causal_native_package import u
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


def common_substrings(words,L,W):
    """All distinct nonempty common substrings. SAM of shortest input;
    suffix state length intervals encode all unique substrings. No
    arbitrary substring length cutoff, actual work/output admission.
    """
    X=tuple(sorted(set(words),key=lambda w:(len(w),w)))
    if not X or not X[0]:return
    w=X[0];A=Arena(L);N=[{}];link=[-1];length=[0];pos=[-1];last=0
    try:
        A.add(5)
        for i,b in enumerate(w):
            W.charge(1,kind='actual latent shared substring automaton');c=len(N);A.add(5);N.append({});length.append(length[last]+1);link.append(0);pos.append(i);p=last
            while p>=0 and b not in N[p]:A.add(2);N[p][b]=c;p=link[p]
            if p>=0:
                q=N[p][b]
                if length[p]+1==length[q]:link[c]=q
                else:
                    t=len(N);A.add(5+2*len(N[q]));N.append(dict(N[q]));length.append(length[p]+1);link.append(link[q]);pos.append(pos[q])
                    while p>=0 and N[p].get(b)==q:N[p][b]=t;p=link[p]
                    link[q]=link[c]=t
            last=c
        J=tuple(sorted(range(1,len(N)),key=lambda p:length[p],reverse=True));v=list(length);A.add(3*len(N))
        for x in X[1:]:
            H=[0]*len(N);p=0;k=0
            for b in x:
                W.charge(1,kind='actual shared substring source scan')
                while p and b not in N[p]:p=link[p];k=min(k,length[p])
                if b in N[p]:p=N[p][b];k+=1
                else:p=0;k=0
                H[p]=max(H[p],k)
            for p in J:
                q=link[p];H[q]=max(H[q],min(H[p],length[q]));v[p]=min(v[p],H[p])
        for p in J:
            for n in range(v[p],length[link[p]],-1):
                W.charge(1+n,kind='actual common latent sub-symbol');yield w[pos[p]-n+1:pos[p]+1]
    finally:A.close()


def select_ops(values,target,anchors,L,W,byte_cap,*,all_ops=False,touching=False,runs=False):
    """All offered selector pairs matching SAME target occurrence in
    first raw value; verify actual op across EVERY compatible desired
    value in this tied group. With all_ops=False retain shortest local
    operation proposals only, no global physical sharing exclusion.
    """
    X=tuple(sorted(set(values),key=lambda w:(len(w),w)));w=X[0];D={};q=0;best=None;A=Arena(L)
    try:
        while True:
            p=w.find(target,q)
            if p<0:break
            o=Occurrence(0,0,w,p,p+len(target));q=p+1
            L0=tuple(position_offers(o,o.start,anchors,W,touching=touching,runs=runs))
            R0=tuple(position_offers(o,o.end,anchors,W,touching=touching,runs=runs))
            for l,r in product(L0,R0):
                W.charge(1,kind='actual tied latent selector pair');v=Operation(1,Expr.slice(Expr.arg(),l,r));z=v.wire()
                if len(z)>byte_cap or z in D or not all_ops and best is not None and len(z)>best:continue
                if not all(v.expr.apply((x,),None,L)==target for x in X):continue
                if not all_ops and (best is None or len(z)<best):
                    A.close();A=Arena(L);D={};best=len(z)
                A.add(2+len(z));D[z]=v
        return tuple(D[z]for z in sorted(D,key=lambda z:(len(z),z)))
    finally:A.close()


def prefix_op(p):
    """Proper total finite transducer for actual prefix trie cut.
    Maps different role-specific strings to same class1; all other
    strings explicit default0, no stored frame identity.
    """
    if not p:return Operation(1,Expr.lit(u(1)))
    n=len(p);sink=n+1;R=[]
    for i,b in enumerate(p):R.append(Row(Transition(sink,b''),((b,Transition(i+1,b'')),),u(0)))
    R.append(Row(Transition(n,b''),(),u(1)));R.append(Row(Transition(sink,b''),(),u(0)))
    return Operation(1,Expr.trans(Expr.arg(),Machine(tuple(R))))


def suffix_op(p):
    """Actual byte suffix automaton (KMP states), shortest row default
    transition by count. No regex oracle, full deployed 256-byte law."""
    if not p:return prefix_op(p)
    n=len(p);fail=[0]*n
    for i in range(1,n):
        k=fail[i-1]
        while k and p[i]!=p[k]:k=fail[k-1]
        fail[i]=k+int(p[i]==p[k])
    R=[]
    for s in range(n+1):
        T=[]
        for b in range(256):
            k=s
            if k==n:k=fail[-1]
            while k and b!=p[k]:k=fail[k-1]
            if b==p[k]:k+=1
            T.append(k)
        C=Counter(T);d=min(C,key=lambda k:(-C[k],k))
        R.append(Row(Transition(d,b''),tuple((b,Transition(k,b''))for b,k in enumerate(T)if k!=d),u(int(s==n))))
    return Operation(1,Expr.trans(Expr.arg(),Machine(tuple(R))))


def cuts(observed,selected,L,W,byte_cap):
    """Every distinct actual trie ancestor partition containing all
    desired values, prefix and reverse suffix. Retain cheapest source
    representative per induced membership signature (proposal only;
    other unseen law/shared-code representations deferred).
    """
    V=tuple(sorted(set(observed)));X=tuple(selected);D={}
    if not X:return ()
    for reverse in (False,True):
        W0=tuple(w[::-1]if reverse else w for w in X);a=min(W0);b=max(W0);k=0
        while k<min(len(a),len(b))and a[k]==b[k]:k+=1
        last=None
        for j in range(k+1):
            p=a[:j];q=p[::-1]if reverse else p
            W.charge(1+len(V),kind='actual raw trie latent cut')
            M=tuple(i for i,w in enumerate(V)if (w.endswith(q)if reverse else w.startswith(q)))
            if M==last:continue
            last=M
            # Actual suffix DFA construction work derived from alphabet
            # × pattern length; parent hard AS separate.
            W.charge((256 if reverse else 1)*(len(q)+1),kind='actual finite latent classifier program')
            o=suffix_op(q)if reverse else prefix_op(q);z=o.wire()
            if len(z)>byte_cap:continue
            v=D.get(M)
            if v is None or (len(z),z)<(len(v.wire()),v.wire()):D[M]=o
    return tuple(sorted(D.values(),key=lambda o:(len(o.wire()),o.wire())))


class Catalog:
    """Input-only linked transform offers across actual raw feature
    groups. Distinct roles may map dissimilar strings to common latent
    class, not just exact substring; source all-use background is kept.
    """
    def __init__(self,panels,W,L,records,byte_cap,anchors=()):
        P=tuple(panels)
        if not P or any(not p.sealed for p in P):raise ValueError('actual complete source transform panels')
        self.panels=P;self.W=W;self.L=L;self.records=records;self.byte_cap=byte_cap;self.anchors=tuple(anchors)
        B=P[0].P.bank
        if any(p.P.G.wire()!=P[0].P.G.wire()or p.P.bank.wire()!=B.wire()for p in P):raise ValueError('actual shared raw feature bank')
        self.bank=B;self.observed=defaultdict(set);self.D={};self.rec=0;self.stats=Counter()
        for p in P:
            for g,w in p.post:self.observed[g].add(w)
    def put(self,A):
        A=tuple(sorted(A));n=2+sum(2+len(o.wire())for g,o in A);self.W.charge(1+n,self.rec,'actual joint latent transform offer')
        if A not in self.D:
            if self.rec+n>self.records:raise WorkRefused('actual latent transform offer records')
            self.rec+=n;self.D[A]=0
        self.D[A]+=1
    def observe(self,*,all_ops=False,substrings=True,trie=True,reuse=True,touching=False,runs=False):
        seen=set();A=Arena(self.L)
        try:
            for p in self.panels:
                for C in p.demands():
                    if C in seen:continue
                    A.add(1+len(C));seen.add(C);self.stats['positive_hyperedges']+=1
                    X=defaultdict(list)
                    for g,w in C:X[g].append(w)
                    G=tuple(sorted(X))
                    if reuse:
                        # Composition of any actual earlier unary learned
                        # operation on raw feature output (not only its
                        # original whole-block application).
                        H=[]
                        for g in G:
                            D=defaultdict(list)
                            for o in self.bank.ops:
                                if o.arity!=1:continue
                                V=tuple(o.expr.apply((w,),self.bank,self.L)for w in X[g])
                                if V and len(set(V))==1:D[V[0]].append(o)
                            H.append(D)
                        for z in set.intersection(*(set(D)for D in H)):
                            for S in product(*(D[z]for D in H)):self.put(zip(G,S))
                    if trie:
                        H=tuple(cuts(self.observed[g],X[g],self.L,self.W,self.byte_cap)for g in G)
                        for S in product(*H):self.put(zip(G,S))
                    if substrings:
                        for z in common_substrings(tuple(w for A0 in X.values()for w in A0),self.L,self.W):
                            self.stats['common_subsymbols']+=1
                            H=tuple(select_ops(X[g],z,self.anchors,self.L,self.W,self.byte_cap,all_ops=all_ops,touching=touching,runs=runs)for g in G)
                            for S in product(*H):self.put(zip(G,S))
        finally:A.close()
        return self
    def offers(self):
        return tuple(sorted(self.D,key=lambda A:(-self.D[A],sum(len(o.wire())for g,o in A),tuple((g,o.wire())for g,o in A))))


class Evaluator:
    """Actual complete source operation outputs on distinct raw feature
    keys, optional bounded memo. Linked replacement changes class
    incidence through exact byte-equality gauge, not by arbitrary
    label oracle. Same underlying source count profile reused.
    """
    def __init__(self,panels,L,W,cache_cells=0):
        self.panels=tuple(panels);self.L=L;self.W=W;self.cap=cache_cells;self.A=Arena(L);self.cache={};self.used=0
        self.bank=self.panels[0].P.bank;self.cells=tuple(sorted({c for p in self.panels for c in p.post}));self.groups=tuple(sorted({g for g,w in self.cells}))
    def close(self):self.cache.clear();self.A.close();self.used=0
    def outputs(self,g,o,temp):
        k=g,o
        if k in self.cache:return self.cache[k]
        if not isinstance(o,Operation)or o.arity!=1:raise ValueError('actual unary learned key operation')
        o.expr.validate(1,tuple(x.arity for x in self.bank.ops));D={}
        n=0
        for a,w in self.cells:
            if a!=g:continue
            self.W.charge(1,kind='actual distinct raw key transform output')
            z=o.expr.apply((w,),self.bank,self.L);m=2+len(z);temp.add(m);n+=m;D[g,w]=z
        if self.used+n<=self.cap:
            # Transfer already admitted payload ownership; no second
            # temporary copy or speculative cache refusal.
            self.A.n+=n;temp.n-=n;self.cache[k]=D;self.used+=n
        return D
    def labels(self,offers,*,base=None):
        A=dict(offers);D={}if base is None else dict(base);D.update(A)
        if set(D)!=set(self.groups):raise ValueError('actual complete shared transform definition bank')
        Z={};T=Arena(self.L)
        try:
            for g,o in sorted(D.items()):
                V=self.outputs(g,o,T);T.add(len(V));Z.update(V)
            # All source class identities determined by actual operation
            # bytes. Canonical gauge only for count state; deployed actual
            # transform may use a different byte value on unseen input.
            T.add(2*len(Z));I={w:i for i,w in enumerate(sorted(set(Z.values())))}
            return {c:I[w]for c,w in Z.items()},D
        finally:T.close()
    def verify(self,labels,offers):
        X,D=self.labels(offers);a={};b={}
        for c in self.cells:
            i=labels.get(c,0);j=X[c]
            if i in a and a[i]!=j or j in b and b[j]!=i:return False
            a[i]=j;b[j]=i
        return True
    def materialize(self,offers,*,base=None):
        labels,D=self.labels(offers,base=base)
        B,R,I=materialize_many(tuple(p.P for p in self.panels),labels,offers=D)
        return labels,B,R

