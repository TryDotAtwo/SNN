"""Actual factor-scope geometry for anonymous partition max-sum DP.

No raw IO, no partition DP/inference execution. Frame complete actual
donor count charts depend on equality of their physical feature cells.
Primal graph makes each declared nontrivial factor support a clique.
Largest observed clique is a certified width lower for THIS support
graph; smaller algebraic factorization could lower it. Min-fill gives
an actual elimination-width upper (trivial remaining completion on
refusal). Saturated Bell counts are explicit all-partition table
geometry only, not runtime or lower for all algorithms.
"""
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import Refused as WorkRefused

def _bits(n):
    while n:
        z=n&-n;yield z.bit_length()-1;n^=z

def bell(n,cap):
    """Stirling recurrence with exact saturation at cap+1. Return
    min(Bell(n),cap+1), using monotonicity to stop large n early."""
    if type(n)is not int or n<0 or type(cap)is not int or cap<0:
        raise ValueError("actual Bell count/cell cap")
    if cap==0:return 1
    A=[1];c=cap+1
    for i in range(1,n+1):
        B=[0]*(i+1)
        for j in range(1,i+1):
            B[j]=min(c,A[j-1]+(j*A[j]if j<len(A)else 0))
        if sum(B)>cap:return c
        A=B
    return sum(A)

def geometry(P,*,cell_cap=None,minfill=True,owner_certified=False):
    """Complete sealed actual Panel. Counts support union for every
    frame with all roles nonempty (otherwise expert always empty).
    Singleton supports constant as partitions. No assumption of hit
    presence: no-hit frame can penalize nonempty wrong branch.
    No source key bytes/IDs/order returned, aggregate geometry only.

    cell_cap defaults to currently remaining actual named cells at
    entry. Bell count in this capacity is optimistic one record per
    unrestricted partition; a real DP requires additional factors,
    interval values, bags, code and scratch.
    """
    if not owner_certified or not P.sealed:
        raise ValueError("actual complete causal same-map factor chart")
    L=P.L;W=P.W;cap=L.cells-L.live if cell_cap is None else cell_cap
    if type(cap)is not int or cap<0:raise ValueError("actual explicit partition resource cap")
    A=Arena(L);V=tuple(P.post);n=len(V);maxscope=nonempty=constant=occ=total_support=0
    adj=None;done=0;reason=None
    try:
        A.add(n+sum(1+(len(c[1])if isinstance(c,tuple)and len(c)==2 and type(c[1])is bytes else 0)for c in V))
        ids={c:i for i,c in enumerate(V)}
        # One actual fixed-width bitset per physical key. Named payload
        # bound, Python integer/allocator scratch separately hard AS.
        m=(n+7)//8;A.add(n*(1+m));adj=[0]*n
        for f in P.frames:
            L.charge();W.charge(1,kind="actual equality factor support")
            occ+=f.count
            if not all(f.roles):constant+=1;done+=1;continue
            s=0
            for R in f.roles:
                L.charge(len(R));W.charge(len(R),kind="actual equality factor cells")
                for c in R:s|=1<<ids[c]
            k=s.bit_count();maxscope=max(maxscope,k);total_support+=k
            if k<2:constant+=1;done+=1;continue
            nonempty+=1
            for i in _bits(s):L.charge();adj[i]|=s^(1<<i)
            done+=1
    except (Refused,WorkRefused,MemoryError)as e:
        reason=str(e)
        A.close()
        return dict(complete=False,frames=done,expected=len(P.frames),occurrences=occ,reason=reason,
                    physical_cells=n,largest_scope_lower=maxscope,cell_cap=cap,
                    explicit_bag_partitions_lower_saturated=bell(maxscope,cap),
                    induced_width_upper=max(0,n-1))
    try:
        edges=sum(v.bit_count()for v in adj)//2;active=(1<<n)-1;todo=active;components=largest=0
        while todo:
            frontier=todo&-todo;seen=0
            while frontier:
                i=(frontier&-frontier).bit_length()-1;frontier^=1<<i
                if seen>>i&1:continue
                L.charge();seen|=1<<i;frontier|=adj[i]&~seen
            components+=1;largest=max(largest,seen.bit_count());todo&=~seen
        # Actual clique bound from each observed factor. A greedy clique
        # extension is optional and cannot claim maximum-clique proof.
        clique=maxscope
        rem=active;greedy=0
        while rem:
            L.charge(rem.bit_count())
            i=max(_bits(rem),key=lambda j:( (adj[j]&rem).bit_count(),-j))
            greedy+=1;rem&=adj[i]
        clique=max(clique,greedy)
        width=0;eliminated=0;reason=None
        if minfill:
            while active:
                L.charge(active.bit_count());W.charge(active.bit_count(),kind="actual min-fill active vertices")
                if active.bit_count()==1:eliminated+=1;active=0;break
                best=None
                for i in _bits(active):
                    N=adj[i]&active;d=N.bit_count()
                    # If an actual zero-fill minimum exists, larger
                    # degree/ID cannot improve tie. No missed better.
                    if best is not None and best[0]==0 and (d,i)>=(best[1],best[2]):continue
                    if d<2:f=0
                    else:
                        L.charge(d);W.charge(d,kind="actual exact bitset min-fill estimate")
                        f=d*(d-1)//2-sum((adj[j]&N).bit_count()for j in _bits(N))//2
                    if f<0:raise ArithmeticError("actual symmetric primal graph")
                    z=(f,d,i)
                    if best is None or z<best:best=z
                f,d,i=best;N=adj[i]&active;width=max(width,d)
                # Fill all actual remaining neighbors into a clique.
                L.charge(d);W.charge(d,kind="actual min-fill neighbor clique")
                for j in _bits(N):adj[j]|=N^(1<<j)
                active^=1<<i
                for j in _bits(N):adj[j]&=~(1<<i)
                eliminated+=1
        else:reason="min-fill not requested"
    except (Refused,WorkRefused,MemoryError)as e:
        reason=str(e)
    finally:A.close()
    # Completing arbitrary remaining vertices creates at most rem-1
    # width. If graph geometry failed before min-fill, use all n.
    if 'edges' not in locals():edges=None
    if 'clique' not in locals():clique=maxscope
    if 'width' not in locals():width=0;eliminated=0;active=(1<<n)-1
    upper=max(width,max(0,active.bit_count()-1))
    upper=min(upper,max(0,n-1))
    lower=max(0,clique-1)
    if lower>upper:raise AssertionError("actual valid clique/width bracket")
    bag_lo=bell(clique,cap);bag_hi=bell(upper+1 if n else 0,cap)
    return dict(complete=done==len(P.frames),frames=done,expected=len(P.frames),occurrences=occ,
        physical_cells=n,nontrivial_factor_scopes=nonempty,constant_or_empty_scopes=constant,
        largest_actual_scope=maxscope,total_actual_support=total_support,primal_edges=edges,
        components=locals().get("components"),largest_component=locals().get("largest"),
        certified_clique_lower=clique,treewidth_lower=lower,induced_width_upper=upper,
        minfill_complete=active==0,eliminated=eliminated,reason=reason,cell_cap=cap,
        explicit_bag_partitions_lower_saturated=bag_lo,explicit_bag_partitions_upper_saturated=bag_hi,
        naive_one_bag_table_exceeds_cap=bag_lo>cap)

