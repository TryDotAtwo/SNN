"""Training-safe coalescence of proper symbolic component mixtures.
Caller supplies same deterministic control/scope and actual terms.
Pointwise at every admitted parameter assignment, all simultaneous
positive terms may differ in at most one component (component may
depend on assignment). This is sufficient, not necessary, for merge.
"""
from collections import defaultdict
from latent_symbolic_factor import Table,Rep
from stack_condition_core import uv,Refused
def mixture_wire(M):
    """Actual shared-arena mixture price; not sum of independent
    checkpoints duplicating the same DD nodes."""
    M=tuple(M)
    if not M or any(m.A is not M[0].A for m in M):raise ValueError("one parameter domain arena")
    A=M[0].A;roots=[i for m in M for i in ([m.Z]+[j for f in m.T for x,j in f.rows])]
    b,at,n=A.arena_wire(roots);w=bytearray(b'LSM1'+b+uv(len(M)))
    for m in M:
        w+=bytes([m.mode])+uv(at[m.Z])+uv(len(m.T))
        for f in m.T:
            w+=uv(len(f.scope))+b''.join(map(uv,f.scope))+uv(len(f.rows))
            for x,i in f.rows:w+=b''.join(map(uv,x))+uv(at[i])
    return bytes(w),n
def normalized(m):
    return m.T if m.mode in(2,3)else tuple(f.divide(m.A,m.Z)for f in m.T)
def merge(M):
    """For each active assignment check pairwise Hamming distance
    between component-law tuples <=1. A Hamming clique of diameter1
    varies globally in at most one coordinate. Component can differ
    between parameter assignments; coalescing absent terms is free
    semantically. All-use parameter choices remain tied.
    """
    M=tuple(M);old,n=mixture_wire(M);A=M[0].A;sc=tuple(f.scope for f in M[0].T)
    if any(tuple(f.scope for f in m.T)!=sc for m in M):raise ValueError("same component scopes")
    out=dict(original_bytes=len(old),original_reachable_nodes=n,valid=None,witness=None,pair_checks=0,component_checks=0,row_equalities=0,possible_varying_scopes=[])
    try:
        T=tuple(normalized(m)for m in M);C=tuple(A.div(m.Z,m.Z)for m in M);maps=tuple(tuple(dict(f.rows)for f in U)for U in T)
        varying=set()
        for i in range(len(M)):
            for j in range(i):
                out['pair_checks']+=1;care=A.mul(C[i],C[j])
                if care==A.zero:continue
                seen=A.zero
                for b,s in enumerate(sc):
                    out['component_checks']+=1;F=maps[i][b];G=maps[j][b];e=A.one
                    for x in set(F)|set(G):
                        out['row_equalities']+=1;e=A.mul(e,A.eq(F.get(x,A.zero),G.get(x,A.zero)))
                        if A.mul(e,care)==A.zero:break
                    d=A.mul(care,A.eq(e,A.zero))
                    if d!=A.zero:varying.add(s)
                    conflict=A.mul(seen,d)
                    if conflict!=A.zero:
                        out.update(valid=False,witness=A.witness(conflict,A.zero),reason="two components differ at one active parameter assignment")
                        return M,out
                    # disjoint difference indicators => sum Boolean.
                    seen=A.add(seen,d)
        out['valid']=True;out['possible_varying_scopes']=tuple(sorted(varying))
        z=A.sum(m.Z for m in M);care=A.div(z,z);R=[]
        for b,s in enumerate(sc):
            D={}
            for i,m in enumerate(M):
                for x,p in maps[i][b].items():D[x]=A.add(D.get(x,A.zero),A.mul(m.Z,p))
            R.append(Table.make(A,s,{x:A.div(p,z)for x,p in D.items()}))
        Q=Rep(A,2,z,R);V=Rep(A,3,z,tuple(f.care(A,care)for f in R))
        q,nn=mixture_wire((Q,));v,nv=mixture_wire((V,));best,w,nn=min(((Q,q,nn),(V,v,nv)),key=lambda u:len(u[1]))
        out.update(candidate_bytes=len(w),candidate_reachable_nodes=nn,candidate_mode=best.mode,adopted=len(w)<len(old))
        return ((best,)if len(w)<len(old)else M),out
    except Refused as e:
        out.update(valid=None,reason=str(e));return M,out
