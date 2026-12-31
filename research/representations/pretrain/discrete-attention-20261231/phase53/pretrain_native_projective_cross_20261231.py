"""Exact cross-model structural bisimulation on shared raw histories;
different positive rational memory architectures, type and gate counts.
Use same kernelized degree-two reachable span, no corpus."""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_projective_type_20261231 as P
import pretrain_native_projective_compact_20261231 as K
import pretrain_native_causal_recursive_20261231 as G

def state_key(C):return C.memory.P,C.memory.U,C.memory.A,C.encoder
class Universe:
    def __init__(self,models):
        self.models=tuple(models)
        if not self.models:raise ValueError('model bank')
        self.domains=[];D={};self.state_offset=[];self.type_offset=[];self.types=[];d=0;n=0
        # Identical actual state-update law shares one joint coordinate
        # block even if query maps/priors/prototypes differ.
        for m,C in enumerate(self.models):
            k=state_key(C)
            if k not in D:D[k]=d;self.domains.append(C);d+=C.memory.n*C.memory.A
            self.state_offset.append(D[k]);self.type_offset.append(n)
            for i in range(C.n):self.types.append((m,i));n+=1
        self.n=n;self.d=d+1
    def flat(self,m,i):return self.type_offset[m]+i
    def local(self,m,P0):
        i=self.type_offset[m];return P0[i:i+self.models[m].n]
    def fp(self,P0,H):
        V=[]
        for m,i in self.types:
            C=self.models[m];off=self.state_offset[m];d=C.memory.n*C.memory.A
            R0=P.row_groups(C,i,self.local(m,P0));g=tuple(P.gate(C,i,(h[0],)+h[1+off:1+off+d]) for h in H)
            V.append(tuple((S,tuple(sum(a*b for a,b in zip(w,z)) for z in g)) for S,w in sorted(R0.items(),key=lambda kv:P.signature_key(kv[0]))))
        return tuple(V)
    def witness_refine(self,P0,H):
        if not H:return P0,0
        steps=0
        while True:
            V=self.fp(P0,H);Q=P.canonical(tuple((z,x) for z,x in zip(P0,V)));steps+=1
            if Q==P0:return P0,steps
            P0=Q
    def forms(self,j,P0):
        m,i=self.types[j];off=self.state_offset[m];d,V=P.forms(self.models[m],i,self.local(m,P0))
        def shift(A):return {k+off if k else 0:x for k,x in A.items()}
        return shift(d),{S:shift(A) for S,A in V.items()}
    def global_refine(self,P0):
        steps=0;tests=0
        while True:
            V=tuple(self.forms(i,P0) for i in range(self.n));Q=[None]*self.n;n=0
            for I in P.classes(P0):
                rep=[]
                for i in I:
                    z=None
                    for j,k in rep:
                        tests+=1
                        if P.rational_equal(V[i],V[j]):z=k;break
                    if z is None:z=n;n+=1;rep.append((i,z))
                    Q[i]=z
            Q=P.canonical(Q);steps+=1
            if Q==P0:return P0,steps,tests
            P0=Q

class Cross:
    def __init__(self,models,initial=None,**caps):
        t=perf_counter();U=Universe(models);self.U=U
        P0=(0,)*U.n if initial is None else P.canonical(tuple(initial))
        if len(P0)!=U.n:raise ValueError('protected joint types')
        h=(F(1),)+(F(0),)*(U.d-1);P0,s=U.witness_refine(P0,(h,));self.empty_steps=s
        Q,a,b=U.global_refine(P0);self.global_steps=a;self.global_tests=b;self.B=None
        if Q==P0:self.P=P0;self.complete=True;self.mode='global_identity_without_tensor';self.witness_steps=0
        else:
            B=P.Reachable(tuple(U.domains),2,**caps);self.B=B
            P0,s=U.witness_refine(P0,tuple(B.H) or (h,));self.witness_steps=s
            if B.completion:self.P=P0;self.complete=True;self.mode='complete_joint_tensor'
            else:
                P0,a,b=U.global_refine(P0);self.global_steps+=a;self.global_tests+=b;self.P=P0;self.complete=False;self.mode='safe_global_fallback'
        self.seconds=perf_counter()-t
    def equivalent(self,m,i,n,j):
        return self.P[self.U.flat(m,i)]==self.P[self.U.flat(n,j)]
    def report(self):return dict(models=len(self.U.models),unique_state_update_laws=len(self.U.domains),joint_homogeneous_dimension=self.U.d,types=self.U.n,
        groups=tuple(tuple(self.U.types[i] for i in I) for I in P.classes(self.P)),coarsest_over_declared_raw=self.complete,mode=self.mode,
        empty_steps=self.empty_steps,global_steps=self.global_steps,global_pair_tests=self.global_tests,witness_steps=self.witness_steps,
        reachable=None if self.B is None else self.B.report(),seconds=self.seconds)

def replacement(old,new,root_pairs=None,**caps):
    """Exact structural equivalence suffices to preserve whole raw and
    declared call/length/toll distribution, so actual code comparison.
    Failed equivalence proof is NOT raw language inequivalence.
    """
    t=perf_counter();m=tuple(zip(old.roots,new.roots)) if root_pairs is None else tuple(root_pairs)
    if tuple(i for i,j in m)!=old.roots or tuple(dict.fromkeys(j for i,j in m))!=new.roots:raise ValueError('complete root interface mapping')
    Q=Cross((old,new),**caps);yes=all(Q.equivalent(0,i,1,j) for i,j in m)
    w=K.wrapper(new,m);a=len(G.pack(old));b=len(G.pack(new))+len(w)
    return dict(proven_equivalent=yes,selected_new=yes and b<a,old_code_bytes=a,new_code_bytes=b,root_map_bytes=len(w),
        proof=Q.report(),seconds=perf_counter()-t,scope='raw plus signature-determined calls/output/toll; not latent identities or actual wall')
