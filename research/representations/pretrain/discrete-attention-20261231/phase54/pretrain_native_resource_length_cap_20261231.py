"""Exact tight latent call count for a finite raw length budget under
positive-support lazy concat/repeat templates. No output enumeration.
"""
from collections import defaultdict,deque
from time import perf_counter
import pretrain_native_lexical_resolvent_20261231 as R

class Limit(RuntimeError):pass
def bits(x):
    while x:
        a=x&-x;yield a.bit_length()-1;x-=a
def bounded(x,L):
    return x&((1<<(L+1))-1) if L>=0 else 0

class LengthCap:
    """Given a declared raw budget L, every finite structural derivation
    using the union-positive rules is possible iff all gate coordinates
    have strictly positive prior (as asserted here). For more general
    gates this would only bound the support, not prove tightness.
    """
    def __init__(self,C,root,L,*,max_nodes=None,max_edges=None,max_steps=None):
        t=perf_counter();C.G.query(root)
        if type(L)is not int or L<0:raise ValueError('raw budget')
        if any(x is not None and (type(x)is not int or x<0) for x in (max_nodes,max_edges,max_steps)):raise ValueError('compiler caps')
        if any(x<=0 for q in C.memory.prior for x in q):raise ValueError('strict positive gate prior required')
        self.C=C;self.root=root;self.L=L;self.steps=0;self.work=defaultdict(int);self.max_steps=max_steps
        self.nodes=0;self.edges=0;self.complete=False;self.maximum=None;self.impossible=False;self.unbounded=False
        self.cycle=None;self.witness_length=None;self.witness_records=None;self.witness_word=None;self.reason=None
        try:self._solve(max_nodes,max_edges)
        except Limit as e:self.reason=str(e)
        self.seconds=perf_counter()-t
    def tick(self,n,k):
        if self.max_steps is not None and self.steps+n>self.max_steps:raise Limit('named operation cap: '+k)
        self.steps+=n;self.work[k]+=n
    def scale(self,a,m,L):
        if m==1:return bounded(a,L)
        z=0
        for i in bits(a):
            if i*m>L:break
            self.tick(1,'scaled_length');z|=1<<(i*m)
        return z
    def conv(self,a,b,L):
        if not a or not b:return 0
        a,b=bounded(a,L),bounded(b,L)
        if a.bit_count()>b.bit_count():a,b=b,a
        z=0
        for i in bits(a):
            self.tick(1,'boolean_shift_union');z|=bounded(b<<i,L)
        return z
    def _solve(self,max_nodes,max_edges):
        C=self.C;L=self.L;V=[0]*C.n
        rules=tuple(j for j,r in enumerate(C.R) if r.literal_bytes<=L and any(p[j] for p in C.P))
        if any(m<=0 for j in rules for m in C.R[j].multiplicity):raise ValueError('lazy referenced slots only')
        self.rule_count=len(rules);uses=defaultdict(set)
        for j in rules:
            for c in set(C.R[j].children):uses[c].add(j)
        q=deque(rules);pending=set(rules);self.rule_scans=0
        while q:
            j=q.popleft();pending.remove(j);r=C.R[j];self.tick(1,'productivity_rule');self.rule_scans+=1
            b=L-r.literal_bytes;o=1
            for c,m in zip(r.children,r.multiplicity):o=self.conv(o,self.scale(V[c],m,b),b)
            z=V[r.out]|(o<<r.literal_bytes)
            if z!=V[r.out]:
                if max_nodes is not None and self.nodes+(z^V[r.out]).bit_count()>max_nodes:raise Limit('productive length node cap')
                self.nodes+=(z^V[r.out]).bit_count();V[r.out]=z
                for a in sorted(uses[r.out]-pending):pending.add(a);q.append(a)
        self.productive=tuple(V)
        if not V[self.root]:self.impossible=True;self.complete=True;return
        K=tuple((i,l) for i,v in enumerate(V) for l in bits(v));I={k:a for a,k in enumerate(K)}
        E=[{} for _ in K];A=defaultdict(list);D={}
        # Globally viable dependency edges factor over sibling length
        # sumsets. Store no full child-length Cartesian product.
        for j in rules:
            r=C.R[j];b=L-r.literal_bytes;m=len(r.children);self.tick(1,'support_rule')
            S=tuple(self.scale(V[c],z,b) for c,z in zip(r.children,r.multiplicity))
            p=[1]
            for s in S:p.append(self.conv(p[-1],s,b))
            if not p[-1]:continue
            v=[0]*(m+1);v[m]=1
            for k in range(m-1,-1,-1):v[k]=self.conv(S[k],v[k+1],b)
            D[j]=tuple(v)
            for l in bits(p[-1]):
                self.tick(1,'viable_parent');A[I[r.out,r.literal_bytes+l]].append(j)
            for k,(c,z) in enumerate(zip(r.children,r.multiplicity)):
                rest=self.conv(p[k],v[k+1],b)
                for l in bits(V[c]):
                    if z*l>b:break
                    child=I[c,l]
                    for other in bits(bounded(rest,b-z*l)):
                        self.tick(1,'dependency_edge_candidate');parent=I[r.out,r.literal_bytes+z*l+other]
                        if child in E[parent]:continue
                        if max_edges is not None and self.edges>=max_edges:raise Limit('viable dependency edge cap')
                        E[parent][child]=1;self.edges+=1
        start=tuple(I[self.root,l] for l in bits(V[self.root]));live=set(start);todo=list(start)
        while todo:
            a=todo.pop()
            for b in E[a]:
                if b not in live:live.add(b);todo.append(b)
        self.live=len(live)
        # SCC order is parent before child; nonlive isolated records harmless.
        rows=tuple(e if i in live else {} for i,e in enumerate(E));S,where,_=R.graph_shape(rows)
        for v in S:
            if v[0] in live and (len(v)>1 or v[0] in E[v[0]]):
                self.unbounded=True;self.cycle=tuple(K[a] for a in v);self.complete=True;return
        M={};W={}
        for v in reversed(S):
            a=v[0]
            if a not in live:continue
            i,l=K[a];best=None
            for j in A[a]:
                r=C.R[j];b=l-r.literal_bytes;suff=D[j];z={0:(0,())}
                for k,(c,m) in enumerate(zip(r.children,r.multiplicity)):
                    y={}
                    for s,(u,ls) in z.items():
                        for q in bits(bounded(V[c],(b-s)//m)):
                            self.tick(1,'maxplus_candidate')
                            t=s+m*q
                            # Only dependencies of viable tuples are needed.
                            if not (suff[k+1]>>(b-t))&1:continue
                            w=u+M[I[c,q]]
                            if t not in y or w>y[t][0]:y[t]=(w,ls+(q,))
                    z=y
                if b not in z:raise ArithmeticError('missing productive lengths')
                w,ls=z[b];w+=1
                if best is None or w>best[0]:best=(w,j,ls)
            if best is None:raise ArithmeticError('productive node has no maximizing rule')
            M[a]=best[0];W[a]=best[1:]
        a=max(start,key=lambda a:(M[a],-K[a][1]));self.maximum=M[a];self.witness_length=K[a][1]
        # Retain only a maximizer recipe for every distinct used type/length.
        live={a};todo=[a]
        while todo:
            b=todo.pop();j,ls=W[b];r=C.R[j]
            for c,l in zip(r.children,ls):
                q=I[c,l]
                if q not in live:live.add(q);todo.append(q)
        raw={};count={}
        for v in reversed(S):
            b=v[0]
            if b not in live:continue
            j,ls=W[b];r=C.R[j];child=tuple(I[c,l] for c,l in zip(r.children,ls))
            w=b''.join(x if isinstance(x,bytes) else raw[child[x]] for x in r.template)
            n=1+sum(count[x] for x in child)
            if len(w)!=K[b][1] or n!=M[b]:raise ArithmeticError('witness recipe replay')
            raw[b]=w;count[b]=n
        self.witness_word=raw[a];self.witness_records=len(raw);self.complete=True
    def tighten(self,N):
        if type(N)is not int or N<0:raise ValueError('call budget')
        return min(N,self.maximum) if self.complete and self.maximum is not None else N
    def report(self):
        return dict(complete=self.complete,max_calls=self.maximum,unbounded=self.unbounded,impossible=self.impossible,
            raw_budget=self.L,root=self.root,live_cycle_type_lengths=self.cycle,productive_nodes=self.nodes,viable_dependency_edges=self.edges,
            live_nodes=getattr(self,'live',None),positive_structural_rules=getattr(self,'rule_count',None),
            rule_productivity_scans=getattr(self,'rule_scans',None),named_steps=self.steps,by_kind=dict(self.work),reason=self.reason,
            witness_length=self.witness_length,witness_hex=None if self.witness_word is None else self.witness_word.hex(),
            witness_recipe_records=self.witness_records,seconds=self.seconds)
