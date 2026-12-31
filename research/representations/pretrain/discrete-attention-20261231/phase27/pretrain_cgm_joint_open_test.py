from cgm_groups import *
from random import Random
from pathlib import Path
import json,struct
def brute(p):
    states=list(product(*(range(n)for n in p.sizes)))
    best=None;ans=None;bits=None
    for Y in product(states,repeat=p.N):
        s,b=p.evaluate(Y)
        if best is None or s>best:best,ans,bits=s,Y,b
    return best,ans,bits
def group_wire_check():
    import shared_decode as S
    # Exact actual variable records across descriptor-size boundary, singleton and multi.
    nlist=(0,1,63,64,127,255);ks=(1,2,3,255);checks=0
    for n in nlist:
        context=bytes((i%256 for i in range(n)))
        for k in ks:
            desc=2*n+int(k==1)
            hdr=bytes([desc])if desc<128 else bytes([desc&127|128,desc>>7])
            cols=bytes(x for i in range(k)for x in (i,128))
            record=hdr+context+(b''if k==1 else bytes([k]))+cols
            cp=b'CGM1'+bytes([128]*255)+struct.pack('<I',1)+record
            root,m=S.parse(cp);assert len(m)==1 and len(m[context])==k
            assert len(cp)-263==bytes_for_group(context,k)
            assert 8*len(record)==cost(overhead(context),k)
            checks+=1
    return checks
def transforms():
    R=Random(11);n=0
    for _ in range(140):
        sizes=tuple(R.randrange(1,4)for i in range(R.randrange(0,5)))
        G=list(product(*(range(s)for s in sizes)));V={q:F(R.randrange(0,30),7)for q in G}
        C=8*R.randrange(1,5);t=R.randrange(C+9);L=Counter()
        T=transform(V,sizes,modes(C,t),L)
        for q in G:
            z=max((r*factor(allocated(C,t,sum(a!=b for a,b in zip(q,x)))),tuple(-v for v in x))for x,r in V.items())
            assert T[q]==(z[0],tuple(-v for v in z[1]));n+=1
    return n
def allocation():
    R=Random(31);n=0
    for C in (8,16,24,536):
        for _ in range(500):
            r=R.randrange(1,7);T=[0]*r
            for i in range(R.randrange(C+9)):T[R.randrange(r)]+=1
            K=[R.randrange(0,8)for i in T]
            f=sum(allocated(C,t,k)for t,k in zip(T,K))
            assert f<=cost(C,sum(K))
            i,j=0,len(T)-1
            if i!=j:
                z=allocated(C,T[i]+T[j],K[i]+K[j])+sum(allocated(C,t,k)for h,(t,k)in enumerate(zip(T,K))if h not in (i,j))
                assert f<=z<=cost(C,sum(K))
            assert allocated(C,C+8,sum(K))==cost(C,sum(K))
            for t,k in zip(T,K):assert allocated(C,t,k)==min(a+b*k for a,b in modes(C,t))
            n+=1
    return n
def trees():
    R=Random(931);stats=Counter()
    for rep in range(110):
        H=R.randrange(1,4)
        Q=tuple(tuple(range(R.randrange(2,4)))for _ in range(H))
        # Bound exhaustive control assignment count directly, not tuning desired result.
        N=1
        while prod(map(len,Q))**(N+1)<=8192 and N<5 and R.randrange(5):N+=1
        parent=[-1]+[R.randrange(v)for v in range(1,N)]
        C=[0]+[8*R.randrange(1,6)for v in range(1,N)]
        U=[]
        for v in range(N):
            U.append({h:tuple(factor(R.randrange(81))for q in Q[h])for h in range(H)if not R.randrange(4)==0})
        p=Problem(parent,Q,U,C);S=p.default_shares();g,_,_=brute(p)
        A=p.active;single=tuple((h,)for h in A);full=(A,)if A else ()
        z=p.relaxed(single,S,{})[0]
        q=p.relaxed(full,S,{})[0]
        assert z>=q==g
        if len(A)>=2:
            mid=(tuple(A[:2]),)+tuple((h,)for h in A[2:])
            r=p.relaxed(mid,S,{})[0];assert z>=r>=q;stats['nested_bounds']+=1
        f=p.solve(max(1,p.cells(full)),1,partition=full)
        assert f['certified'] and f['lower']==g
        a=p.solve(max(1,p.cells(single)),1,partition=single)
        assert a['lower']<=g<=a['upper']
        if not a['certified']:stats['honest_capped_gaps']+=1
        b=p.solve(max(1,p.cells(single)),2**N,partition=single)
        assert b['certified'] and b['upper']==g
        stats['branch_relaxations']+=b['ledger']['relaxations'];stats['branched_nodes']+=b['ledger'].get('branched',0)
        assert p.evaluate(b['labels'])[0]==g
        cap=max(p.cells(single),p.cells(full))
        c=p.solve(cap,2**N)
        assert c['certified'] and c['lower']==g and c['ledger']['abstract_table_cells']<=cap
        stats['exact_trees']+=1
    return dict(stats)
def triangle():
    edges=((0,1),(1,2),(0,2));U=[{}];counts=[{}]
    for a,b in edges:
        for z in (0,1):
            U.append({a:tuple(F(q==z)for q in (0,1)),b:tuple(F(q!=z)for q in (0,1))})
            counts.append({a:(192,64)if z==0 else (64,192),b:(64,192)if z==0 else (192,64)})
    Q=((64,192),)*3;parent=[-1]+[0]*6;C=[0]+[16]*6
    P=Problem(parent,Q,U,C);S=P.default_shares();part=((0,),(1,),(2,));full=((0,1,2),)
    z=P.relaxed(part,S,{})[0]
    true=P.relaxed(full,S,{})[0]
    assert z==factor(168) and true==factor(176)
    F0=P.solve(P.cells(part),1,partition=part);assert F0['lower']<=true<F0['upper'] and not F0['certified']
    F1=P.solve(P.cells(part),128,partition=part);assert F1['certified'] and F1['lower']==true
    # Same exact optimum via legitimate binary tick likelihoods, not hard labels;
    # leaf counts (n0,n1) reflect q=64 or q=192 in this restricted two-tick domain.
    D=Problem(parent,Q,count_unary(Q,counts),C)
    Z=D.solve(D.cells(part),128,partition=part)
    assert Z['certified'] and Z['wire_bits']==176
    likelihood=F(1)
    for u in D.U:
        for z in u.values():likelihood*=max(z)
    assert Z['lower']==likelihood*factor(176)
    return dict(independent_lower_cost_bits=168,true_cost_bits=176,
                capped_upper_score_is_bound=not F0['certified'],
                full_cost_gap_bits=8,branch_relaxations=F1['ledger']['relaxations'],
                block_cells_single=P.cells(part),block_cells_full=P.cells(full),
                valid_two_tick_likelihood=True,actual_count_branch_relaxations=Z['ledger']['relaxations'])
def run():
    return dict(wire_checks=group_wire_check(),transform_states=transforms(),allocation_cases=allocation(),
                random_trees=trees(),triangle=triangle())
if __name__=='__main__':print(json.dumps(run(),sort_keys=True))
