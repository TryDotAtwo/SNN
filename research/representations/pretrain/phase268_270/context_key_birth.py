"""Linked contextual operation birth from actual *learned* node states.

Start with any proper portable CKP operation bank, even neutral constant.
Use its actual shared state outputs as typed message inputs. A source
residual conflict between desired classes reveals actual incidence
count distinctions over tuples of current learned states. Append a
proper finite contraction and learn shared readout/refinement/update.
Several linked operations can be proposed despite negative intermediate
physical scores. No fixed semantic rule, full stable-color dictionary or
hidden class supervision. Actual complete source count and CP replay
remain authority. Fixed source graph/port support only.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from types import MappingProxyType
from context_key_acquire import BankOffer,color_id
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused


class Chart:
    """Actual complete current program on immutable source graph.
    Stable source classes reused only after verifying current operation
    has identical actual output vector on every node of each class.
    """
    def __init__(self,P,offer,Builder):
        self.P=P;self.G=P.graph;self.C=P.color;self.M=offer.program;self.groups=dict(offer.groups);self.Builder=Builder;self.L=self.G.L;self.W=self.G.W;self.A=Arena(self.L);self.profiles={};self.reps={};self.V=[];self.N=defaultdict(set)
        if not P.sealed or not self.C.stable or set(self.groups)!=set(P.P.groups)or len({len(I)for I in self.groups.values()})!=1 or set(j for I in self.groups.values()for j in I)!=set(range(len(self.M.outputs))):raise ValueError('actual common-width declared contextual key program')
        self.width=len(next(iter(self.groups.values())));self.q=self.M.modulus
        if self.width<1:raise ValueError('actual nonempty contextual state key')
        try:
            for g,w in P.post:self.N[g].add(color_id(w))
            D={};self.A.add(len(self.C.colors))
            with self.M.evaluate(self.G)as E:
                for v,c in enumerate(self.C.colors):
                    self.W.charge(1+len(self.M.outputs),kind='actual all-source learned contextual state');x=E.values(v)
                    if c not in D:self.A.add(2+len(x));D[c]=x;self.reps[c]=v
                    elif D[c]!=x:raise Refused('actual learned operation exceeds current stable source congruence')
                    self.V.append(x)
            self.values=MappingProxyType(D)
        except BaseException:self.close();raise
    def close(self):self.V.clear();self.profiles.clear();self.reps.clear();self.N.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def key(self,g,c):return tuple(self.values[c][j]for j in self.groups[g])
    def profile(self,c):
        R=self.profiles.get(c)
        if R is None:
            v=self.reps[c];R=Counter()
            for e,j in self.G.incidence[v]:
                x=self.G.edges[e];self.W.charge(1+len(x.nodes)*len(self.M.outputs),kind='actual learned-state incidence contrast');k=(x.route,j,x.alias,tuple(self.V[u]for u in x.nodes));R[k]+=1
            self.A.add(1+sum(3+len(k[2])+sum(map(len,k[3]))for k in R));self.profiles[c]=R
        return R
    def builder(self):
        B=self.Builder(self.M.schema,self.q,L=self.L);J={}
        for i,s in enumerate(self.M.steps):
            z=s.remap(J);J[i]=B.emit(z.tag,z.args)
        return B,tuple(J[r]for r in self.M.outputs)
    def labels(self,V):
        """Actual equal-width key vectors have exact injective packed
        byte code within same modulus. Global code-gauge rank source
        only; actual physical gauge independently verified before fit.
        """
        K=tuple(sorted({v for T in V.values()for v in T.values()}));J={v:i for i,v in enumerate(K)}
        return MappingProxyType({g:MappingProxyType({c:J[v]for c,v in T.items()})for g,T in V.items()})
    def offer(self,B,grouprefs,values,kind,feature,global_states=None):
        O=[];I={};G=[]
        for g,R in sorted(grouprefs.items()):
            A=[]
            for r in R:
                if r not in I:I[r]=len(O);O.append(r)
                A.append(I[r])
            G.append((g,tuple(A)))
        M=B.finish(tuple(O));return BankOffer(M,tuple(G),self.labels(values),(feature,),dict(kind=kind,wire_bytes=len(M.wire()),outputs=len(O),key_width=len(next(iter(grouprefs.values()))),global_states=global_states))
    def conflicts(self,desired):
        D={g:dict(T)for g,T in desired.items()}
        if set(D)!=set(self.groups)or any(set(T)!=self.N[g]or any(type(y)is not int or y<0 for y in T.values())for g,T in D.items()):raise ValueError('actual full learned-source desired map per group')
        pairs=[]
        for g,T in D.items():
            C=defaultdict(list)
            for c in T:C[self.key(g,c)].append(c)
            for R in C.values():
                a=R[0];b=next((c for c in R if T[c]!=T[a]),None)
                if b is not None:pairs.append((g,a,b,T[a],T[b]))
        return D,tuple(pairs)
    def state_features(self,pairs):
        """Source first actual conflicts, not all color pairs.
        If no immediate desired split exists, a strongest possible
        complete learned-state progress witness uses actual current
        state equivalence classes and differing incident profiles.
        """
        F0={};reuse=set();q=self.q
        for g,a,b,x,y in pairs:
            for j,(u,v)in enumerate(zip(self.values[a],self.values[b])):
                if u!=v:reuse.add(j)
            A=self.profile(a);B=self.profile(b)
            for k in set(A)|set(B):
                if A[k]%q!=B[k]%q:F0.setdefault(k,set()).update(((g,A[k]%q,x),(g,B[k]%q,y)))
        if not F0 and not reuse and pairs:
            # Actual closure-progress alternative. One pass through
            # state equivalence classes, comparing each to its first
            # representative, avoids source pair enumeration.
            D={}
            for c,v in self.values.items():
                a=D.setdefault(v,c)
                if a==c:continue
                A=self.profile(a);B=self.profile(c)
                for k in set(A)|set(B):
                    if A[k]%q!=B[k]%q:F0.setdefault(k,set())
                if F0:break
        return tuple(sorted(reuse)),F0
    def birth(self,desired,*,conditional=True,refine_only=False):
        D,pairs=self.conflicts(desired)
        if not pairs:return
        reuse,F0=self.state_features(pairs);B,O=self.builder();R={g:tuple(O[j]for j in I)for g,I in self.groups.items()};seen=set();A=Arena(self.L)
        def emit(grouprefs,values,kind,feature,global_states=None):
            V=self.offer(B,grouprefs,values,kind,feature,global_states);k=V.program.wire(),V.groups
            if k in seen:return None
            A.add(1+len(k[0])+len(k[1]));seen.add(k);return V
        try:
            # Reuse already learned state component as an actual key
            # argument; no new arithmetic operation if it separates.
            for j in reuse:
                Q={g:R[g]+(O[j],)for g in R};V={g:{c:self.key(g,c)+(self.values[c][j],)for c in T}for g,T in D.items()}
                X=emit(Q,V,'existing learned state argument refinement',('state',j),len(set(self.values.values())))
                if X is not None:yield X
            S0={}
            def predicate(v):
                if v not in S0:S0[v]=B.product(tuple(B.equal(r,z)for r,z in zip(O,v)))
                return S0[v]
            for k,updates in sorted(F0.items()):
                route,j,alias,V=k;H={};T=[]
                for p,(a,x)in enumerate(zip(alias,V)):
                    if a in H:
                        if H[a]!=x:raise AssertionError('actual aliased learned state tuple')
                        continue
                    H[a]=x;T.append((p,predicate(x)))
                f=B.contract(route,j,tuple(T),alias=alias);value={c:self.profile(c)[k]%self.q for c in self.values}
                # Genuine linked contraction over CURRENT learned node
                # state, not canonical static success-label lookup.
                Q={g:R[g]+(f,)for g in R};V0={g:{c:self.key(g,c)+(value[c],)for c in C}for g,C in D.items()}
                X=emit(Q,V0,'new learned typed contraction argument',k,len({(v,value[c])for c,v in self.values.items()}))
                if X is not None:yield X
                if refine_only:continue
                Q={g:(f,)for g in R};V0={g:{c:(value[c],)for c in C}for g,C in D.items()}
                X=emit(Q,V0,'new learned typed contraction key',k)
                if X is not None:yield X
                if conditional:
                    # A source conflict supplies actual desired class
                    # residue and observed feature value; update one
                    # shared group readout, full effects exact.
                    for g,v,y in sorted(updates):
                        if y>=self.q**self.width:continue
                        a=B.equal(f,v);T0={h:R[h]for h in R};V0={h:{c:self.key(h,c)for c in C}for h,C in D.items()};Y=tuple(y//self.q**p%self.q for p in range(self.width));Z=[]
                        for r,w in zip(R[g],Y):Z.append(B.affine(((r,1),(B.product((a,B.affine(((r,-1),),bias=w))),1))))
                        T0[g]=tuple(Z)
                        for c in V0[g]:
                            if value[c]==v:V0[g][c]=Y
                        X=emit(T0,V0,'new learned typed conditional state update',(k,g,v,y))
                        if X is not None:yield X
        finally:A.close()


def neutral(P,Builder,*,modulus=None):
    """Actual neutral state birth, all groups same constant key. Proper
    decoded common-class law reduces to same independent raw donors.
    """
    q=max(2,max(map(len,P.graph.incidence),default=0)+1)if modulus is None else modulus;B=Builder(P.graph.schema,q,L=P.L);M=B.finish((B.constant(0),));G=tuple((g,(0,))for g in P.P.groups);Y=defaultdict(dict)
    for g,w in P.post:Y[g][color_id(w)]=0
    return BankOffer(M,G,MappingProxyType({g:MappingProxyType(D)for g,D in Y.items()}),(),dict(kind='neutral common-key state',wire_bytes=len(M.wire())))
